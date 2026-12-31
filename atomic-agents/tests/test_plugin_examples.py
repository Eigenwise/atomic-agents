"""Run the Python in the plugin's skills the way an assistant pastes it into a project."""

import ast
import asyncio
import inspect
import re
import socket
import sys

from document_examples import (
    OfflineAsyncOpenAI,
    OfflineOpenAI,
    REPOSITORY,
    blocks_left_out,
    python_blocks,
    run_as_one_file,
)
import dotenv
from instructor import Provider
import openai
from plugin_example_names import borrowed_names, modules_of_the_reader
import pytest

PLUGIN = REPOSITORY / "claude-plugin" / "atomic-agents"
DOCUMENTS = [document for document in sorted(PLUGIN.rglob("*.md")) if python_blocks(document)]
PROVIDER_SDKS_THE_PROJECT_DOES_NOT_INSTALL = ("anthropic", "google", "groq")


def name_in_plugin(document) -> str:
    return document.relative_to(PLUGIN).as_posix()


def refuse_the_network(host, *_, **__):
    raise AssertionError(f"An example tried to reach {host}")


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(socket, "getaddrinfo", refuse_the_network)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *_, **__: None)
    for provider in ("OPENAI", "ANTHROPIC", "GROQ", "GEMINI", "OPENROUTER", "MINIMAX"):
        monkeypatch.setenv(f"{provider}_API_KEY", "not-used")
    monkeypatch.setattr(openai, "OpenAI", OfflineOpenAI)
    monkeypatch.setattr(openai, "AsyncOpenAI", OfflineAsyncOpenAI)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.jpg").write_bytes(b"\xff\xd8\xff\xe0")


@pytest.mark.parametrize("document", DOCUMENTS, ids=name_in_plugin)
@pytest.mark.filterwarnings("error:Error in .* handler")
def test_the_examples_run(document, offline, monkeypatch):
    for name, module in modules_of_the_reader().items():
        monkeypatch.setitem(sys.modules, name, module)
    namespace = borrowed_names()
    offline_client = namespace["client"]
    missing_sdks = []

    for block in python_blocks(document):
        try:
            run_as_one_file([block], document, namespace)
        except ModuleNotFoundError as error:
            if error.name.partition(".")[0] not in PROVIDER_SDKS_THE_PROJECT_DOES_NOT_INSTALL:
                raise
            missing_sdks.append(error.name)
        # A block that wires up another provider proves the wiring. The offline model only speaks OpenAI,
        # so the blocks after it go back to that client.
        if namespace["client"].provider is not Provider.OPENAI:
            namespace["client"] = offline_client
    run_the_tests_it_defines(document, namespace, monkeypatch)

    if missing_sdks:
        pytest.skip(f"blocks that need {', '.join(missing_sdks)} did not run, the rest of the page did")


def run_the_tests_it_defines(document, namespace, monkeypatch):
    fixtures = namespace | {"monkeypatch": monkeypatch}
    for name, function in list(namespace.items()):
        if name.startswith("test_") and inspect.isfunction(function) and function.__code__.co_filename == str(document):
            result = function(**{parameter: fixtures[parameter] for parameter in inspect.signature(function).parameters})
            if inspect.iscoroutine(result):
                asyncio.run(result)


@pytest.mark.parametrize(
    ("document", "line", "reason"),
    [(document, *left_out) for document in sorted(PLUGIN.rglob("*.md")) for left_out in blocks_left_out(document)],
)
def test_block_that_stays_out(document, line, reason):
    pytest.skip(f"{name_in_plugin(document)}:{line} is not run: {reason}")


def test_every_repository_path_the_plugin_names_exists():
    named = {
        (name_in_plugin(document), path.rstrip("./"))
        for document in PLUGIN.rglob("*.md")
        for path in re.findall(r"atomic-(?:examples|forge)/[\w./-]+", document.read_text(encoding="utf-8"))
    }

    assert not sorted((document, path) for document, path in named if not (REPOSITORY / path).exists())


def modes_in_the_code(document) -> set[tuple[str, str]]:
    """Each Instructor factory called with a mode, as in ("from_genai", "JSON")."""
    calls = [
        node
        for block in python_blocks(document)
        for node in ast.walk(ast.parse(block))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("from_")
    ]
    return {(call.func.attr, option.value.attr) for call in calls for option in call.keywords if option.arg == "mode"}


def modes_in_the_guide() -> set[tuple[str, str]]:
    guide = REPOSITORY / "docs" / "guides" / "models-and-modes.md"
    rows = re.findall(r"^\|[^|]+\|([^|]+)\| `(from_\w+)\(", guide.read_text(encoding="utf-8"), re.MULTILINE)
    in_the_table = {(factory, mode) for modes, factory in rows for mode in re.findall(r"`(\w+)`", modes)}
    return in_the_table | modes_in_the_code(guide)


@pytest.mark.parametrize("document", DOCUMENTS, ids=name_in_plugin)
def test_each_client_uses_a_mode_the_guide_gives(document):
    assert modes_in_the_code(document) <= modes_in_the_guide(), "Bring this page in line with docs/guides/models-and-modes.md"
