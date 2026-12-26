import asyncio
import shlex
from types import SimpleNamespace

import pytest

from atomic_agents.connectors.mcp import (
    MCPDefinitionService,
    MCPFactory,
    MCPPromptDefinition,
    MCPResourceDefinition,
    MCPToolDefinition,
    MCPTransportType,
    mcp_definition_service,
    mcp_factory,
)

WINDOWS_COMMAND = r"C:\Python312\python.exe C:\Users\me\server.py --root C:\data"
WINDOWS_PARTS = [r"C:\Python312\python.exe", r"C:\Users\me\server.py", "--root", r"C:\data"]
NO_INPUT = {"type": "object", "properties": {}, "required": []}


def _run_tool(factory):
    tool = factory._create_tool_classes([MCPToolDefinition("add", "Add", NO_INPUT)])[0]
    tool().run(tool.input_schema(tool_name="add"))


def _read_resource(factory):
    definition = MCPResourceDefinition(name="notes", description="Notes", uri="notes://all", input_schema=NO_INPUT)
    resource = factory._create_resource_classes([definition])[0]
    resource().read(resource.input_schema(resource_name="notes"))


def _generate_prompt(factory):
    prompt = factory._create_prompt_classes([MCPPromptDefinition("greet", "Greet", NO_INPUT)])[0]
    prompt().generate(prompt.input_schema(prompt_name="greet"))


def _set_platform(monkeypatch, platform):
    monkeypatch.setattr(mcp_definition_service, "sys", SimpleNamespace(platform=platform), raising=False)


@pytest.fixture
def started_commands(monkeypatch):
    commands = []

    def record_and_stop(params):
        commands.append([params.command, *params.args])
        raise ConnectionError("stopped before starting the server")

    monkeypatch.setattr(mcp_definition_service, "stdio_client", record_and_stop)
    monkeypatch.setattr(mcp_factory, "stdio_client", record_and_stop)
    return commands


@pytest.mark.parametrize("fetch", ["fetch_tool_definitions", "fetch_resource_definitions", "fetch_prompt_definitions"])
def test_discovery_starts_a_windows_command_unchanged(monkeypatch, started_commands, fetch):
    _set_platform(monkeypatch, "win32")
    service = MCPDefinitionService(WINDOWS_COMMAND, MCPTransportType.STDIO)

    with pytest.raises(ConnectionError):
        asyncio.run(getattr(service, fetch)())

    assert started_commands == [WINDOWS_PARTS]


@pytest.mark.parametrize("use", [_run_tool, _read_resource, _generate_prompt])
def test_generated_classes_start_a_windows_command_unchanged(monkeypatch, started_commands, use):
    _set_platform(monkeypatch, "win32")

    with pytest.raises(RuntimeError, match="stopped before starting the server"):
        use(MCPFactory(WINDOWS_COMMAND, MCPTransportType.STDIO))

    assert started_commands == [WINDOWS_PARTS]


@pytest.mark.parametrize(
    "command, parts",
    [
        (r'python "C:\My Tools\server.py" C:\data', ["python", r"C:\My Tools\server.py", r"C:\data"]),
        (
            r"""python "C:\Users\O'Brien\server.py" C:\data "C:\Users\O'Brien\notes" """,
            ["python", r"C:\Users\O'Brien\server.py", r"C:\data", r"C:\Users\O'Brien\notes"],
        ),
        ("python C:\\data\\", ["python", "C:\\data\\"]),
        (r'C:\server.exe --config "{\"debug\": true}"', [r"C:\server.exe", "--config", '{"debug": true}']),
    ],
    ids=["mixed-quoting", "apostrophes-in-quotes", "trailing-backslash", "json-argument"],
)
def test_windows_paths_next_to_quoted_arguments(monkeypatch, command, parts):
    _set_platform(monkeypatch, "win32")

    assert mcp_definition_service._split_stdio_command(command) == parts


@pytest.mark.parametrize(
    "command",
    [
        "uv run example-mcp-server --mode stdio",
        r"""python "C:\Users\O'Brien\server.py" --stdio""",
        r"'C:\Python 312\python.exe' 'C:\server.py'",
        r"C:\\Python312\\python.exe C:\\server.py",
        r"C:/Program\ Files/server.exe --stdio",
        r'python server.py --pattern "\\d+\s"',
    ],
    ids=["plain", "double-quotes", "single-quotes", "doubled-backslashes", "escaped-space", "quoted-pattern"],
)
def test_commands_that_already_worked_on_windows_are_split_the_same(monkeypatch, command):
    _set_platform(monkeypatch, "win32")

    assert mcp_definition_service._split_stdio_command(command) == shlex.split(command)


def test_backslash_stays_an_escape_on_posix(monkeypatch):
    _set_platform(monkeypatch, "linux")

    assert mcp_definition_service._split_stdio_command(r"python my\ server.py a\b") == ["python", "my server.py", "ab"]
