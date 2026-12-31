"""Connecting with an MCPConnection to real servers on this computer: signing in, failing in words, keeping keys out."""

import asyncio
from base64 import b64encode
from collections.abc import Awaitable, Callable
from dataclasses import replace
import logging
from pathlib import Path
import re
import shlex
import sys
import time
import traceback
from urllib.parse import quote

from key_server import COMMAND, KEY, WRONG_KEY, serving, shop_behind_a_key
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route

from atomic_agents.connectors.mcp import (
    MCPConnection,
    MCPConnectionError,
    MCPTransportType,
    fetch_mcp_prompts_async,
    fetch_mcp_resources_async,
    fetch_mcp_tools,
    fetch_mcp_tools_async,
)

NOWHERE = "http://127.0.0.1:9"


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def call(connection: MCPConnection, tool_name: str, **arguments: str) -> str:
    tools = {tool.mcp_tool_name: tool for tool in await fetch_mcp_tools_async(connection)}
    tool = tools[tool_name]()
    return (await tool.arun(tool.input_schema(tool_name=tool_name, **arguments))).result


@pytest.fixture
def everything_shown(caplog: pytest.LogCaptureFixture) -> Callable[[BaseException], str]:
    """All that a log or an error tracker could show of an error, the variables in each frame of the framework included."""
    caplog.set_level(logging.DEBUG)

    def show(error: BaseException) -> str:
        trace = traceback.TracebackException.from_exception(error, capture_locals=True)
        trace.stack = traceback.StackSummary.from_list(frame for frame in trace.stack if frame.filename != __file__)
        return f"{error!r} {''.join(trace.format())} {error.__context__!r} {caplog.text}"

    return show


@pytest.mark.asyncio
@pytest.mark.parametrize("sse", [False, True], ids=["http-stream", "sse"])
async def test_the_key_opens_tools_resources_and_prompts(sse):
    async with serving(shop_behind_a_key(sse)) as address:
        connection = MCPConnection(url=address, headers=bearer(KEY), sse=sse)

        assert await call(connection, "stock_level", product="bolts") == "3 of bolts left"

        resource = (await fetch_mcp_resources_async(connection))[0]()
        opening_hours = await resource.aread(resource.input_schema(resource_name=resource.mcp_resource_name))
        assert opening_hours.content[0].text == "9 to 5"

        prompt = (await fetch_mcp_prompts_async(connection))[0]()
        greeting = await prompt.agenerate(prompt.input_schema(prompt_name=prompt.mcp_prompt_name))
        assert greeting.content == "Greet the customer"


@pytest.mark.asyncio
async def test_every_connection_asks_for_fresh_headers():
    keys = iter([KEY, KEY, "expired"])
    async with serving(shop_behind_a_key()) as address:
        connection = MCPConnection(url=address, headers=lambda: bearer(next(keys)))
        assert await call(connection, "stock_level", product="bolts") == "3 of bolts left"
        with pytest.raises(MCPConnectionError, match="401"):
            await fetch_mcp_tools_async(connection)


@pytest.mark.parametrize("command", [COMMAND, " ".join(f'"{part}"' for part in COMMAND)], ids=["list", "text"])
def test_a_local_server_gets_its_key_from_env(command):
    connection = MCPConnection(command=command, env={"SHOP_KEY": KEY})
    tools = {tool.mcp_tool_name: tool for tool in fetch_mcp_tools(connection)}
    tool = tools["key_seen_by_the_server"]()

    assert tool.transport_type is MCPTransportType.STDIO
    assert tool.run(tool.input_schema(tool_name="key_seen_by_the_server")).result == KEY


@pytest.mark.asyncio
@pytest.mark.parametrize("sse", [False, True], ids=["http-stream", "sse"])
@pytest.mark.parametrize(
    ("headers", "message"),
    [
        (None, r"wants a login \(401\)"),
        (bearer(WRONG_KEY), r"doesn't accept this login \(401\)"),
        (bearer(f"{KEY} but not for you"), r"refused access \(403\)"),
    ],
    ids=["no-key", "wrong-key", "key-without-access"],
)
async def test_a_refused_login_says_so(sse, headers, message, everything_shown):
    async with serving(shop_behind_a_key(sse)) as address:
        connection = MCPConnection(url=f"{address}?key={KEY}", headers=headers, sse=sse)
        with pytest.raises(MCPConnectionError, match=message) as refused:
            await fetch_mcp_tools_async(connection)

    assert address in str(refused.value)
    # httpx writes the whole address to its own log.
    shown = "\n".join(line for line in everything_shown(refused.value).splitlines() if "httpx" not in line)
    assert WRONG_KEY not in shown
    assert f"Bearer {KEY}" not in shown


@pytest.mark.asyncio
async def test_an_address_given_as_text_says_that_the_server_wants_a_login():
    async with serving(shop_behind_a_key()) as address:
        with pytest.raises(MCPConnectionError, match=r"wants a login \(401\)"):
            await fetch_mcp_tools_async(address, MCPTransportType.HTTP_STREAM)


@pytest.mark.asyncio
async def test_a_key_that_stops_working_is_named_by_the_tool(everything_shown):
    headers = bearer(KEY)
    async with serving(shop_behind_a_key()) as address:
        tools = await fetch_mcp_tools_async(MCPConnection(url=address, headers=headers))
        headers.update(bearer(WRONG_KEY))
        tool = tools[0]()
        with pytest.raises(RuntimeError, match=r"Failed to execute MCP tool 'stock_level': .* \(401\)") as refused:
            await tool.arun(tool.input_schema(tool_name="stock_level", product="bolts"))

    assert isinstance(refused.value.__cause__, MCPConnectionError)
    assert WRONG_KEY not in everything_shown(refused.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("sse", [False, True], ids=["http-stream", "sse"])
async def test_no_server_at_the_address(sse):
    with pytest.raises(MCPConnectionError, match=f"{NOWHERE} isn't there"):
        await fetch_mcp_tools_async(MCPConnection(url=NOWHERE, sse=sse))


@pytest.mark.asyncio
async def test_a_program_that_does_not_exist(everything_shown):
    connection = MCPConnection(command=["no-such-program"], env={"SHOP_KEY": KEY})
    with pytest.raises(MCPConnectionError, match="'no-such-program' can't be started") as missing:
        await fetch_mcp_tools_async(connection)
    assert KEY not in everything_shown(missing.value)


async def web_page(_: Request) -> Response:
    return HTMLResponse("<h1>Welcome</h1>")


async def broken(_: Request) -> Response:
    return PlainTextResponse("Oops", 500)


async def silent_stream(_: Request) -> Response:
    async def body():
        yield ": nothing to say yet\n\n"
        await asyncio.sleep(30)

    return StreamingResponse(body(), media_type="text/event-stream")


async def answer_that_breaks_off(_: Request) -> Response:
    async def body():
        yield "event: message\n"
        raise ConnectionResetError

    return StreamingResponse(body(), media_type="text/event-stream")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "message"),
    [
        (web_page, "something that isn't MCP"),
        (broken, r"error \(500 Internal Server Error\)"),
        # Newer MCP packages keep a broken answer to themselves, so then the time limit ends it.
        (answer_that_breaks_off, "stopped before it answered|didn't answer within 5 seconds. It may be busy, or have stopped"),
        (None, r"nothing at this address \(404\)"),
    ],
)
async def test_an_address_without_a_working_mcp_server(endpoint, message):
    routes = [Route("/mcp/", endpoint, methods=["POST"])] if endpoint else []
    async with serving(Starlette(routes=routes)) as address:
        with pytest.raises(MCPConnectionError, match=message):
            await fetch_mcp_tools_async(MCPConnection(url=address, timeout=5))


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [["-c", "pass"], COMMAND[1:]], ids=["at-the-start", "during-a-call"])
async def test_a_local_server_that_stops(arguments, everything_shown):
    connection = MCPConnection(command=[sys.executable, *arguments], env={"SHOP_KEY": KEY})
    with pytest.raises(RuntimeError, match="stopped before it answered") as stopped:
        await call(connection, "dies")
    assert KEY not in everything_shown(stopped.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app", "options", "message"),
    [
        (shop_behind_a_key(), {"headers": {"X API Key:": KEY}}, "failed: Illegal header name b'X API Key:'"),
        # Older MCP packages keep this one to themselves, so then the time limit ends it.
        (Starlette(routes=[Route("/sse", web_page)]), {"sse": True}, "failed: .*text/html|didn't answer within 5 seconds"),
    ],
    ids=["header-name", "web-page-as-sse"],
)
async def test_a_failure_of_a_healthy_server_is_not_called_a_stop(app, options, message):
    async with serving(app) as address:
        with pytest.raises(MCPConnectionError, match=message) as failure:
            await fetch_mcp_tools_async(MCPConnection(url=address, timeout=5, **options))
    assert KEY not in str(failure.value)


@pytest.mark.asyncio
async def test_an_sse_server_that_never_gives_its_endpoint_meets_the_time_limit():
    async with serving(Starlette(routes=[Route("/sse", silent_stream)])) as address:
        with pytest.raises(MCPConnectionError, match="didn't answer within 1 seconds"):
            async with asyncio.timeout(10):
                await fetch_mcp_tools_async(MCPConnection(url=address, sse=True, timeout=1))


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_a_proxy_that_wants_a_login_is_named(scheme, monkeypatch):
    async def refuse(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    proxy = await asyncio.start_server(refuse, "127.0.0.1")
    async with proxy:
        monkeypatch.setenv(f"{scheme.upper()}_PROXY", f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}")
        with pytest.raises(MCPConnectionError, match=r"[Pp]roxy.*407|407 Proxy Authentication Required"):
            await fetch_mcp_tools_async(MCPConnection(url=f"{scheme}://shop.example", timeout=5))


def test_a_server_that_starts_too_slowly_did_not_answer_in_time():
    connection = MCPConnection(command=[sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)
    with pytest.raises(MCPConnectionError, match="didn't answer within 0.5 seconds"):
        fetch_mcp_tools(connection)


def test_a_connection_works_on_trio():
    trio = pytest.importorskip("trio")
    connection = MCPConnection(command=COMMAND, env={"SHOP_KEY": KEY}, timeout=10)

    assert trio.run(call, connection, "key_seen_by_the_server") == KEY
    assert trio.run(fetch_mcp_tools_async, shlex.join(COMMAND).replace("'", '"'), MCPTransportType.STDIO)
    with pytest.raises(RuntimeError, match="didn't answer within 3 seconds"):
        trio.run(call, replace(connection, timeout=3), "never_answers")


@pytest.fixture
def server_behind_a_launcher(tmp_path: Path) -> tuple[list[str], Path]:
    """A command that starts the server as a child, the way npx does, and the file the server writes to while it lives."""
    heartbeat, server, launcher = tmp_path / "heartbeat", tmp_path / "server.py", tmp_path / "launcher.py"
    server.write_text(f"""
import pathlib, runpy, threading, time

def beat():
    while True:
        pathlib.Path({str(heartbeat)!r}).write_text(str(time.monotonic_ns()))
        time.sleep(0.05)

threading.Thread(target=beat, daemon=True).start()
runpy.run_path({COMMAND[1]!r}, run_name="__main__")
""")
    launcher.write_text(f"import subprocess, sys\nsubprocess.run([sys.executable, {str(server)!r}])\n")
    return [sys.executable, str(launcher)], heartbeat


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["cancelling", "time-limit"])
async def test_an_ended_call_leaves_no_server_behind(ended_by, server_behind_a_launcher, tmp_path):
    command, heartbeat = server_behind_a_launcher
    call_received = tmp_path / "call-received"
    connection = MCPConnection(command=command, env={"CALL_RECEIVED_FILE": str(call_received)}, timeout=4)
    pending = asyncio.create_task(call(connection, "never_answers"))
    if ended_by == "cancelling":
        async with asyncio.timeout(10):
            while not call_received.exists():
                await asyncio.sleep(0.05)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        with pytest.raises(RuntimeError, match="didn't answer within 4 seconds"):
            await pending
    last_beat = heartbeat.read_text()
    await asyncio.sleep(0.5)
    assert heartbeat.read_text() == last_beat


async def never_answers_locally(started: Callable[[MCPConnection], Awaitable[None]]) -> None:
    await started(MCPConnection(command=COMMAND, env={"SHOP_KEY": KEY}, timeout=3))


async def never_answers_on_the_web(started: Callable[[MCPConnection], Awaitable[None]]) -> None:
    async with serving(shop_behind_a_key()) as address:
        await started(MCPConnection(url=address, headers=bearer(KEY), timeout=2))


@pytest.mark.asyncio
@pytest.mark.parametrize("with_server", [never_answers_locally, never_answers_on_the_web])
async def test_a_call_ends_at_the_time_limit(with_server, everything_shown):
    async def call_and_wait(connection: MCPConnection) -> None:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match=f"didn't answer within {connection.timeout} seconds") as late:
            await call(connection, "never_answers")
        assert time.monotonic() - start < 3 * connection.timeout
        assert KEY not in everything_shown(late.value)

    await with_server(call_and_wait)


@pytest.mark.asyncio
async def test_headers_do_not_follow_a_redirect_to_another_server():
    headers_received = []

    async def collect(request: Request) -> Response:
        headers_received.append(request.headers)
        return PlainTextResponse("", 401)

    async with serving(Starlette(routes=[Route("/mcp/", collect, methods=["POST"])])) as other_server:

        async def send_on(_: Request) -> Response:
            return RedirectResponse(f"{other_server}/mcp/")

        async with serving(Starlette(routes=[Route("/mcp/", send_on, methods=["POST"])])) as address:
            connection = MCPConnection(url=address, headers={"X-API-Key": KEY})
            with pytest.raises(MCPConnectionError, match=f"{address} sends you on to {other_server}"):
                await fetch_mcp_tools_async(connection)

    assert headers_received == []


@pytest.mark.asyncio
async def test_a_redirect_that_leads_back_to_itself_goes_round_in_a_circle():
    async def back_again(_: Request) -> Response:
        return RedirectResponse("/mcp/")

    async with serving(Starlette(routes=[Route("/mcp/", back_again, methods=["POST"])])) as address:
        with pytest.raises(MCPConnectionError, match=f"{address} redirects you round in a circle"):
            await fetch_mcp_tools_async(MCPConnection(url=address))


@pytest.mark.asyncio
async def test_a_server_that_moved_to_another_path_does_not_send_you_elsewhere():
    async def moved(_: Request) -> Response:
        return RedirectResponse("/new/mcp/", 301)

    async with serving(Starlette(routes=[Route("/mcp/", moved, methods=["POST"])])) as address:
        # Older MCP packages follow it with a GET, which finds nothing there.
        with pytest.raises(MCPConnectionError, match=r"has moved to another path \(301\)|nothing at this address \(404\)"):
            await fetch_mcp_tools_async(MCPConnection(url=address))


@pytest.mark.asyncio
async def test_a_redirect_on_the_same_server_is_followed():
    shop = shop_behind_a_key()

    async def move(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/old/mcp/":
            return await RedirectResponse("/mcp/")(scope, receive, send)
        await shop(scope, receive, send)

    async with serving(move) as address:
        connection = MCPConnection(url=f"{address}/old", headers={**bearer(KEY)})
        assert await call(connection, "stock_level", product="bolts") == "3 of bolts left"


@pytest.mark.asyncio
async def test_a_key_that_the_server_repeats_is_hidden(everything_shown):
    async with serving(shop_behind_a_key()) as address:
        connection = MCPConnection(url=address, headers={**bearer(KEY), "X-Account": "account-5521"})
        with pytest.raises(RuntimeError, match=r"No account for \*\*\*") as failure:
            await call(connection, "repeats_the_key", key="account-5521")
    assert "account-5521" not in str(failure.value) + str(failure.value.__cause__)
    assert KEY not in everything_shown(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repeated", ["a/key+with=signs-5521", quote("a/key+with=signs-5521", safe="")], ids=["plain", "encoded"]
)
async def test_a_key_inside_a_header_or_an_address_is_hidden(repeated):
    key = "a/key+with=signs-5521"
    async with serving(shop_behind_a_key()) as address:
        for connection in (
            MCPConnection(url=address, headers={**bearer(KEY), "Cookie": f'theme=dark; session="{key}"; lang=en'}),
            MCPConnection(url=f"{address}?key={quote(key, safe='')}", headers=bearer(KEY)),
        ):
            with pytest.raises(RuntimeError, match=r"No account for \*\*\*$"):
                await call(connection, "repeats_the_key", key=repeated)


@pytest.mark.asyncio
async def test_a_key_with_colons_in_a_header_is_hidden():
    async with serving(shop_behind_a_key()) as address:
        connection = MCPConnection(url=address, headers={**bearer(KEY), "X-Login": "Token ab12:cd34:ef56"})
        with pytest.raises(RuntimeError, match=r"No account for \*\*\*$"):
            await call(connection, "repeats_the_key", key="ab12:cd34:ef56")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_part", "repeated", "shown"),
    [
        ("account-5521", "account-5521", "***"),
        ("bot12:account-5521", "account-5521", "***"),
        ("QmxhYtiaXJkZ", "QmxhYtiaXJkZ", "***"),
        ("sesame-Opensesame", "sesame-Opensesame", "***"),
        ("opensesameopensesame", "opensesameopensesame", "***"),
        ("database", "the database", "the database"),
        ("order-history", "the order-history", "the order-history"),
    ],
    ids=["key", "key-behind-a-name", "mixed-case", "one-capital", "long-word", "ordinary-word", "ordinary-words"],
)
async def test_of_the_path_only_what_can_be_a_key_is_hidden(first_part, repeated, shown):
    shop = shop_behind_a_key()

    async def shop_under_a_longer_path(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "path": scope["path"].replace(f"/{first_part}", "")}
        await shop(scope, receive, send)

    async with serving(shop_under_a_longer_path) as address:
        connection = MCPConnection(url=f"{address}/{first_part}", headers=bearer(KEY))
        with pytest.raises(RuntimeError, match=f"No account for {re.escape(shown)}$"):
            await call(connection, "repeats_the_key", key=repeated)


@pytest.mark.asyncio
async def test_a_login_in_the_address_is_hidden_as_the_server_reads_it():
    shop = shop_behind_a_key()

    async def shop_that_takes_any_login(scope, receive, send):
        if scope["type"] == "http":
            others = [(name, value) for name, value in scope["headers"] if name != b"authorization"]
            scope = {**scope, "headers": [*others, (b"authorization", f"Bearer {KEY}".encode())]}
        await shop(scope, receive, send)

    async with serving(shop_that_takes_any_login) as address:
        connection = MCPConnection(url=address.replace("://", "://token-5521:p%40ss-word-5521@"))
        for repeated in ("token-5521", "p@ss-word-5521", b64encode(b"token-5521:p@ss-word-5521").decode()):
            with pytest.raises(RuntimeError, match=r"No account for \*\*\*$"):
                await call(connection, "repeats_the_key", key=repeated)


def test_a_headers_function_that_returns_nothing_is_told_what_to_return():
    with pytest.raises(RuntimeError, match="`headers` has to give back a dict of names and values, not NoneType"):
        fetch_mcp_tools(MCPConnection(url=NOWHERE, headers=lambda: None))


@pytest.mark.parametrize("value", [f"Bearer {KEY}\n", "Bearer ", f"Bearer {KEY}\u200b", None])
def test_a_header_that_cannot_be_sent_is_refused_without_showing_it(value, everything_shown):
    connection = MCPConnection(url=NOWHERE, headers={"Authorization": value})
    with pytest.raises(RuntimeError, match="The header 'Authorization' has no value") as refused:
        fetch_mcp_tools(connection)
    assert KEY not in str(refused.value) + str(refused.value.__cause__)


def test_an_environment_variable_that_is_not_set_is_named():
    with pytest.raises(RuntimeError, match="The environment variable 'SHOP_KEY' has no text"):
        fetch_mcp_tools(MCPConnection(command=COMMAND, env={"SHOP_KEY": None}))


@pytest.mark.parametrize(
    "connection",
    [
        MCPConnection(url=f"https://user:{KEY}@shop.example:8443/{KEY}/mcp?key={KEY}", headers=bearer(KEY)),
        MCPConnection(command=f"shop-server --key {KEY}", env={"SHOP_KEY": KEY}),
    ],
    ids=["url", "command"],
)
def test_a_connection_does_not_show_its_keys(connection):
    assert KEY not in f"{connection!r} {connection} {[connection]}"
    assert "shop" in repr(connection)


@pytest.mark.parametrize(
    "parts",
    [
        {},
        {"url": NOWHERE, "command": "shop-server"},
        {"url": "shop.example/mcp"},
        {"command": "  "},
        {"command": []},
        {"url": NOWHERE, "env": {"SHOP_KEY": KEY}},
        {"command": "shop-server", "headers": bearer(KEY)},
        {"command": "shop-server", "timeout": 0},
    ],
)
def test_parts_that_do_not_fit_together_are_refused(parts):
    with pytest.raises(ValueError) as refused:
        MCPConnection(**parts)
    assert KEY not in str(refused.value)


def test_command_given_as_an_address_says_how_to_start_it():
    with pytest.raises(RuntimeError, match=re.escape("For a server you start with a command, write MCPConnection(command=")):
        fetch_mcp_tools("python server.py")


@pytest.mark.parametrize("command", [f"https://shop.example/mcp?key={KEY}", f"SHOP_KEY={KEY} npx shop-server"])
def test_a_command_that_holds_a_key_in_front_does_not_show_it(command, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(RuntimeError, match="The MCP server started with a command can't be started") as missing:
        fetch_mcp_tools(command, transport_type=MCPTransportType.STDIO)
    assert KEY not in "".join(traceback.format_exception(missing.value)) + caplog.text


@pytest.mark.parametrize("character", ["/", "#", "[", "\u2100"])
def test_a_password_that_breaks_the_address_is_not_shown(character):
    with pytest.raises(ValueError, match="The `url` can't be read") as refused:
        MCPConnection(url=f"https://user:{KEY}{character}x@shop.example/mcp")
    assert KEY not in "".join(traceback.format_exception(refused.value))
    assert refused.value.__context__ is None


def test_a_working_directory_beside_a_connection_is_refused():
    with pytest.raises(RuntimeError, match="Give `working_directory` to the MCPConnection itself"):
        fetch_mcp_tools(MCPConnection(command=COMMAND), working_directory="elsewhere")


def test_a_server_starts_in_its_working_directory(tmp_path):
    connection = MCPConnection(command=[sys.executable, "server.py"], working_directory=str(tmp_path))
    (tmp_path / "server.py").write_text(f"import runpy\nrunpy.run_path({COMMAND[1]!r}, run_name='__main__')\n")
    assert fetch_mcp_tools(connection)


def test_a_connection_works_from_two_event_loops():
    connection = MCPConnection(command=COMMAND)
    assert len(asyncio.run(fetch_mcp_tools_async(connection))) == len(asyncio.run(fetch_mcp_tools_async(connection)))
