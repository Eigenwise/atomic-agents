"""How to reach an MCP server."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import re
import shlex
import sys
from urllib.parse import urlsplit


class MCPTransportType(Enum):
    """Enum for MCP transport types."""

    SSE = "sse"
    HTTP_STREAM = "http_stream"
    STDIO = "stdio"


@dataclass(frozen=True, kw_only=True, repr=False)
class MCPConnection:
    """How to reach one MCP server. Pass it to the fetch functions in place of an address.

    The generated tools, resources and prompts keep it and connect with it on every call.

    Args:
        url: Address of a server on the web. The same path is added to it as to an address given as text.
        command: Command that starts a server on this computer, as one string or as a list of parts.
        headers: HTTP headers for `url`, such as `{"Authorization": f"Bearer {key}"}`. For a token that expires,
            pass a function that returns the headers: it is called for every new connection.
        env: Environment variables for `command`, next to the few that every server gets, such as `PATH`.
        working_directory: Folder in which `command` starts.
        timeout: Seconds that connecting and one call may take together. `None` keeps the MCP package's own limits.
        sse: Use the older SSE transport for `url`.
    """

    url: str | None = None
    command: str | Sequence[str] | None = None
    headers: Mapping[str, str] | Callable[[], Mapping[str, str]] | None = None
    env: Mapping[str, str] | None = None
    working_directory: str | None = None
    timeout: float | None = 60.0
    sse: bool = False

    def __post_init__(self) -> None:
        if (self.url is None) == (self.command is None):
            raise ValueError("Give an MCPConnection either a `url` or a `command`")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("`timeout` has to be more than 0 seconds, or None")
        if self.url is not None:
            if self.env is not None or self.working_directory is not None:
                raise ValueError("`env` and `working_directory` go with a `command`, not with a `url`")
            problem = _address_problem(self.url)
            if problem is not None:
                raise ValueError(problem)
        else:
            if self.headers is not None or self.sse:
                raise ValueError("`headers` and `sse` go with a `url`, not with a `command`")
            if not self.command_parts:
                raise ValueError("STDIO command string cannot be empty.")

    def __repr__(self) -> str:
        return f"<MCPConnection to {self.server}>"

    @property
    def transport_type(self) -> MCPTransportType:
        if self.command is not None:
            return MCPTransportType.STDIO
        return MCPTransportType.SSE if self.sse else MCPTransportType.HTTP_STREAM

    @property
    def command_parts(self) -> list[str]:
        return _split_stdio_command(self.command) if isinstance(self.command, str) else list(self.command or [])

    @property
    def server(self) -> str:
        """The server in words, without the parts of an address or a command that can hold a key."""
        if self.url is None:
            program = self.command_parts[0]
            # An address, or a variable written in front of the program.
            can_hold_a_key = "://" in program or "=" in program
            return f"the MCP server started with {'a command' if can_hold_a_key else repr(program)}"
        address = urlsplit(self.url)
        return f"the MCP server at {address.scheme}://{address.netloc.rpartition('@')[2]}"


def _address_problem(url: str) -> str | None:
    try:
        address = urlsplit(url)
        address.port
    except ValueError:
        # Given back, not raised here: a new error would carry the original one, which can show the password.
        return (
            "The `url` can't be read. Its port has to be a number, and in a password special characters "
            "have to be encoded: urllib.parse.quote(password, safe='')"
        )
    if address.scheme not in ("http", "https") or not address.hostname:
        return (
            "The `url` of an MCP server starts with http:// or https://. "
            "For a server you start with a command, write MCPConnection(command=...)"
        )
    return None


def connection_to(
    endpoint: str | MCPConnection | None, transport_type: MCPTransportType, working_directory: str | None
) -> MCPConnection:
    """Turn the separate parameters of the fetch functions into a connection."""
    if isinstance(endpoint, MCPConnection):
        if working_directory is not None:
            raise ValueError("Give `working_directory` to the MCPConnection itself")
        return endpoint
    if transport_type == MCPTransportType.STDIO:
        return MCPConnection(command=endpoint, working_directory=working_directory, timeout=None)
    if transport_type in (MCPTransportType.HTTP_STREAM, MCPTransportType.SSE):
        return MCPConnection(url=endpoint, sse=transport_type == MCPTransportType.SSE, timeout=None)
    available_types = [transport.value for transport in MCPTransportType]
    raise ValueError(f"Unknown transport type: {transport_type}. Available transport types: {available_types}")


# Text in quotes, escaped characters, and any other backslash.
_STDIO_BACKSLASHES = re.compile(r"""("(?:\\.|[^"\\])*"|'[^']*'|\\[\\\s"'])|\\""", re.DOTALL)


def _split_stdio_command(command: str) -> list[str]:
    """Split a STDIO command string into the program and its arguments, keeping unquoted Windows paths intact."""
    if sys.platform == "win32":
        # shlex would drop these backslashes, turning C:\tools\server.exe into C:toolsserver.exe.
        command = _STDIO_BACKSLASHES.sub(lambda match: match[1] or r"\\", command)
    return shlex.split(command)
