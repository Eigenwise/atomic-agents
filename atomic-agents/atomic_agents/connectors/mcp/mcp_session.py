"""The one place that opens a connection to an MCP server and says in words what goes wrong."""

from base64 import b64encode
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
import logging
import re
from typing import Any, TypeVar
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlsplit, urlunsplit

import anyio
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

from atomic_agents.connectors.mcp.mcp_connection import MCPConnection

logger = logging.getLogger(__name__)

Result = TypeVar("Result")

SHORTEST_KEY = 8
# Like "database" or "order-history". Hiding those garbles ordinary errors.
ORDINARY_WORDS = re.compile(r"[a-z]{1,15}([-_.][a-z]{1,15})*")
ROUND_IN_A_CIRCLE = "redirects you round in a circle. Check the address."


class MCPConnectionError(RuntimeError):
    """An MCP server isn't there, refused the login, stopped or didn't answer in time."""


async def run_in_mcp_session(connection: MCPConnection, operation: Callable[[ClientSession], Awaitable[Result]]) -> Result:
    """Connect, run one operation in the new session and close it again.

    Raises:
        MCPConnectionError: If the server isn't there, refuses the login, stops or doesn't answer in time.
    """
    connection = _with_checked_keys(connection)
    lost_answers: list[Exception] = []
    logger.debug("Connecting to %s", connection.server)
    # Only SSE waits for the server while it opens.
    opening_limit = connection.timeout if connection.sse else None
    try:
        with anyio.fail_after(opening_limit):
            async with _open_streams(connection) as (read_stream, write_stream):

                async def stop_waiting_for_a_lost_answer(message: object) -> None:
                    if isinstance(message, httpx.TransportError) or type(message) is ValueError:
                        lost_answers.append(message)
                        await read_stream.aclose()

                # Ends before the streams close: a scope that ran out also cancels the awaits that stop a local server.
                with anyio.fail_after(connection.timeout):
                    async with ClientSession(
                        read_stream, write_stream, message_handler=stop_waiting_for_a_lost_answer
                    ) as session:
                        return await operation(session)
    except Exception as error:
        failure = _failure_in_words(connection, [*lost_answers, *_single_errors(error)])
    # Raised out here, the new error doesn't carry the original one, whose request holds the headers.
    raise failure


def _with_checked_keys(connection: MCPConnection) -> MCPConnection:
    """Ask for the headers once, and refuse values that other packages would repeat in their error."""
    headers = _headers(connection)
    if not isinstance(headers, Mapping):
        raise TypeError(f"`headers` has to give back a dict of names and values, not {type(headers).__name__}")
    for name, value in headers.items():
        if not isinstance(value, str) or not value.isascii() or not value.isprintable() or value != value.strip():
            raise ValueError(f"The header '{name}' has no value, or one with a line break, outer spaces or special characters")
    for name, value in (connection.env or {}).items():
        if not isinstance(value, str):
            raise ValueError(f"The environment variable '{name}' has no text as its value")
    return replace(connection, headers=headers or None)


def _headers(connection: MCPConnection) -> Mapping[str, str]:
    return connection.headers() if callable(connection.headers) else connection.headers or {}


@asynccontextmanager
async def _open_streams(connection: MCPConnection) -> AsyncIterator[tuple[Any, Any]]:
    if connection.url is None:
        async with stdio_client(_stdio_parameters(connection)) as (read_stream, write_stream):
            yield read_stream, write_stream
    elif connection.sse:
        address = _transport_endpoint(connection.url, "/sse")
        async with sse_client(address, **_http_options(connection, connection.url)) as (read_stream, write_stream):
            yield read_stream, write_stream
    else:
        # The trailing slash avoids a redirect: https://github.com/modelcontextprotocol/python-sdk/issues/732
        address = _transport_endpoint(connection.url, "/mcp/")
        async with streamablehttp_client(address, **_http_options(connection, connection.url)) as streams:
            read_stream, write_stream, _ = streams
            yield read_stream, write_stream


def _stdio_parameters(connection: MCPConnection) -> StdioServerParameters:
    program, *arguments = connection.command_parts
    environment = None if connection.env is None else dict(connection.env)
    return StdioServerParameters(command=program, args=arguments, env=environment, cwd=connection.working_directory)


def _http_options(connection: MCPConnection, url: str) -> dict[str, Any]:
    if not connection.headers and connection.timeout is None:
        return {}
    return {"headers": dict(_headers(connection)), "httpx_client_factory": partial(_http_client, connection, httpx.URL(url))}


def _http_client(
    connection: MCPConnection,
    home: httpx.URL,
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    # httpx takes every header except Authorization along to another host. Newer MCP packages stop such a redirect themselves.
    async def refuse_another_server(request: httpx.Request) -> None:
        if not _is_same_server(home, request.url):
            raise MCPConnectionError(f"{_capitalized(connection.server)} {_sent_on_to(request.url)}")

    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout if connection.timeout is None else connection.timeout,
        auth=auth,
        follow_redirects=True,
        event_hooks={"request": [refuse_another_server]},
    )


def _is_same_server(home: httpx.URL, other: httpx.URL) -> bool:
    moved_to_https = (home.scheme, other.scheme) == ("http", "https") and home.port is None
    return (home.host, home.port) == (other.host, other.port) and (home.scheme == other.scheme or moved_to_https)


def _single_errors(error: BaseException) -> Iterator[Exception]:
    if isinstance(error, BaseExceptionGroup):
        for inner_error in error.exceptions:
            yield from _single_errors(inner_error)
    elif isinstance(error, Exception):
        yield error


def _failure_in_words(connection: MCPConnection, errors: list[Exception]) -> Exception:
    for error in errors:
        problem = _connection_problem(connection, error)
        if problem is not None:
            return MCPConnectionError(problem)
    first_error = errors[0]
    text = str(first_error)
    text_without_keys = _hide_keys(connection, text)
    return first_error if text == text_without_keys else RuntimeError(text_without_keys)


def _connection_problem(connection: MCPConnection, error: Exception) -> str | None:
    server = _capitalized(connection.server)
    match error:
        case MCPConnectionError():
            return str(error)
        case httpx.HTTPStatusError(response=httpx.Response(next_request=httpx.Request() as next_request)):
            return f"{server} {_unfollowed_redirect(error.response, next_request)}"
        case httpx.TooManyRedirects():
            return f"{server} {ROUND_IN_A_CIRCLE}"
        case httpx.HTTPStatusError():
            return f"{server} {_refusal(connection, error.response.status_code)}"
        # The MCP package words a 404 this way.
        case McpError() if error.error.message == "Session terminated":
            return f"{server} {_refusal(connection, httpx.codes.NOT_FOUND)}"
        case TimeoutError() | httpx.TimeoutException() if connection.timeout is not None:
            return f"{server} didn't answer within {connection.timeout:g} seconds. It may be busy, or have stopped."
        case httpx.TimeoutException():
            return f"{server} didn't answer in time."
        case httpx.ConnectError():
            return f"{server} isn't there ({error})."
        case FileNotFoundError() | NotADirectoryError() | PermissionError() if connection.command is not None:
            return f"{server} can't be started ({error.strerror}). Check the command and the working directory."
        case ValueError() if str(error).startswith("Unexpected content type"):
            return f"{server} answered with something that isn't MCP. Check the address."
        case httpx.ReadError() | httpx.WriteError() | httpx.CloseError() | httpx.RemoteProtocolError():
            return f"{server} stopped before it answered."
        case anyio.BrokenResourceError() | anyio.ClosedResourceError():
            return f"{server} stopped before it answered."
        case httpx.TransportError():
            return f"The connection to {connection.server} failed: {_hide_keys(connection, str(error))}"
        case McpError() if error.error.message == "Connection closed":
            return f"{server} stopped before it answered."
    return None


def _unfollowed_redirect(response: httpx.Response, next_request: httpx.Request) -> str:
    if not _is_same_server(response.request.url, next_request.url):
        return _sent_on_to(next_request.url)
    if next_request.method != response.request.method:
        return f"has moved to another path ({response.status_code}). Check the address."
    return ROUND_IN_A_CIRCLE


def _sent_on_to(address: httpx.URL) -> str:
    return (
        f"sends you on to {address.scheme}://{address.netloc.decode()}. "
        "Your headers were not sent there. Use that address yourself if you trust it."
    )


def _refusal(connection: MCPConnection, status_code: int) -> str:
    match status_code:
        case httpx.codes.UNAUTHORIZED if connection.headers:
            return "doesn't accept this login (401). Check the key and the header it goes in."
        case httpx.codes.UNAUTHORIZED:
            return "wants a login (401). Pass an MCPConnection with your key in `headers`."
        case httpx.codes.FORBIDDEN:
            return "refused access (403). This login isn't allowed to do this."
        case httpx.codes.NOT_FOUND:
            return "has nothing at this address (404). Check the path."
        case httpx.codes.PROXY_AUTHENTICATION_REQUIRED:
            return "wasn't reached: a proxy on the way wants a login (407)."
        case _:
            return f"answered with an error ({status_code} {httpx.codes.get_reason_phrase(status_code)})."


def _hide_keys(connection: MCPConnection, text: str) -> str:
    """Take every value that can be a key out of a text, in case the server repeats it."""
    values = [*_headers(connection).values(), *(connection.env or {}).values()]
    if connection.url is not None:
        values += _values_in_address(connection.url)
    keys: set[str] = set()
    for value in values:
        # `Cookie: session=...; lang=en` holds a key among other things. A colon can be in a key, or in front of one.
        for piece in (value, *re.split(r"[\s;,&]+", value), *re.split(r"[\s;,&:]+", value)):
            keys |= {piece.strip('"'), piece.partition("=")[2].strip('"')}
    keys |= {unquote(key) for key in keys}
    keys |= {quote(key, safe="") for key in keys} | {quote_plus(key) for key in keys}
    for key in sorted(keys, key=len, reverse=True):
        if len(key) >= SHORTEST_KEY:
            text = text.replace(key, "***")
    return text


def _values_in_address(url: str) -> list[str]:
    address = urlsplit(url)
    username, password = address.username or "", address.password or ""
    login_as_httpx_sends_it = b64encode(f"{unquote(username)}:{unquote(password)}".encode()).decode()
    path_parts = [part for part in address.path.split("/") if not ORDINARY_WORDS.fullmatch(part)]
    query_values = [value for _, value in parse_qsl(address.query)]
    return [username, password, login_as_httpx_sends_it, address.query, *query_values, *path_parts]


def _capitalized(sentence: str) -> str:
    return sentence[0].upper() + sentence[1:]


def _transport_endpoint(endpoint: str, suffix: str) -> str:
    """Resolve a base URL while preserving an explicit transport endpoint."""
    parts = urlsplit(endpoint)
    if parts.path.rstrip("/").endswith(suffix.rstrip("/")):
        return endpoint
    path = parts.path.rstrip("/") + suffix
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
