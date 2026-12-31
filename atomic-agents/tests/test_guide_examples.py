"""Run the Python in the guides the way a reader does."""

import asyncio
import itertools
import json
import subprocess
import sys
import time

from document_examples import (
    OfflineAsyncOpenAI,
    OfflineOpenAI,
    REPOSITORY,
    answer_in_the_requested_schema,
    completion_response,
    python_blocks,
    run_as_one_file,
    tool_call_response,
)
import dotenv
import httpx
from instructor.core.exceptions import InstructorRetryException
import openai
import pytest
from rich.console import Console

DOCS = REPOSITORY / "docs"
GUIDES = DOCS / "guides"
WHOLE_PAGE = None


@pytest.mark.parametrize(
    ("page", "section"),
    [
        ("guides/quickstart.md", WHOLE_PAGE),
        ("guides/models-and-modes.md", WHOLE_PAGE),
        ("guides/orchestration.md", WHOLE_PAGE),
        ("guides/error-handling.md", WHOLE_PAGE),
        ("guides/hooks.md", WHOLE_PAGE),
        ("guides/memory.md", "A Run That Stands Alone"),
        ("guides/performance.md", "Token Optimization"),
        ("guides/performance.md", "Connection Pooling"),
        ("guides/security.md", "Input Validation"),
        ("api/agents.md", "Schema Hierarchy"),
        ("api/context.md", "Agent History"),
    ],
)
@pytest.mark.filterwarnings("error:Error in .* handler")
def test_the_examples_run(page, section, monkeypatch):
    chat = itertools.cycle(["Hello", "/exit"])
    monkeypatch.setattr(Console, "input", lambda self, prompt: "openai" if "provider" in prompt else next(chat))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **options: None)
    monkeypatch.setenv("OPENAI_API_KEY", "not-used")
    monkeypatch.setattr(openai, "OpenAI", OfflineOpenAI)
    monkeypatch.setattr(openai, "AsyncOpenAI", OfflineAsyncOpenAI)
    blocks = python_blocks(DOCS / page, section)
    assert blocks

    run_as_one_file(blocks, DOCS / page)


def test_the_agent_tests_in_the_testing_guide_pass(tmp_path):
    for block in python_blocks(GUIDES / "testing.md", "Testing Agents") + python_blocks(
        GUIDES / "testing.md", "Async Testing"
    ):
        test_file = block.strip().splitlines()[0].removeprefix("# tests/")
        (tmp_path / test_file).write_text(block.lstrip("\n"), encoding="utf-8")

    pytest_run = subprocess.run([sys.executable, "-m", "pytest", "-q", tmp_path], capture_output=True, text=True, cwd=tmp_path)

    assert pytest_run.returncode == 0, pytest_run.stdout


@pytest.mark.asyncio
async def test_two_people_at_once_keep_their_own_conversation_in_the_web_api(monkeypatch):
    pytest.importorskip("fastapi")
    guide = GUIDES / "deployment.md"
    conversations_sent = []
    both_are_waiting = asyncio.Barrier(2)

    async def repeat_the_last_message(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        conversations_sent.append(json.dumps(body["messages"]))
        async with asyncio.timeout(5):
            await both_are_waiting.wait()
        last_message = json.loads(body["messages"][-1]["content"])["chat_message"]
        return tool_call_response("BasicChatOutputSchema", {"chat_message": f"You said: {last_message}"})

    monkeypatch.setattr(OfflineAsyncOpenAI, "answer", staticmethod(repeat_the_last_message))
    monkeypatch.setattr(openai, "AsyncOpenAI", OfflineAsyncOpenAI)
    app = run_as_one_file(python_blocks(guide, "FastAPI Integration"), guide)["app"]

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://api") as web,
    ):

        async def say(message: str, session_id: str) -> None:
            response = await web.post("/chat", json={"message": message, "session_id": session_id})
            assert response.json() == {"response": f"You said: {message}", "session_id": session_id}

        await asyncio.gather(say("Ann's first question", "ann"), say("Bob's first question", "bob"))
        await asyncio.gather(say("Ann's second question", "ann"), say("Bob's second question", "bob"))

    ann_and_bob = [("Ann" in conversation, "Bob" in conversation) for conversation in conversations_sent]
    assert sorted(ann_and_bob) == [(False, True), (False, True), (True, False), (True, False)]
    assert (
        sum("first question" in conversation and "second question" in conversation for conversation in conversations_sent) == 2
    )


def test_a_batch_keeps_each_message_in_its_own_conversation(monkeypatch):
    guide = GUIDES / "performance.md"
    conversations_sent = []

    def record_the_conversation(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        conversations_sent.append([message["content"] for message in messages if message["role"] == "user"])
        return answer_in_the_requested_schema(request)

    monkeypatch.setattr(OfflineAsyncOpenAI, "answer", staticmethod(record_the_conversation))
    monkeypatch.setattr(openai, "AsyncOpenAI", OfflineAsyncOpenAI)
    blocks = python_blocks(guide, "Streaming for Better UX") + python_blocks(guide, "Concurrent Request Handling")
    messages = run_as_one_file(blocks, guide)["messages"]

    questions_per_request = [len(conversation) for conversation in conversations_sent[-len(messages) :]]
    assert questions_per_request == [1] * len(messages)


def refuse_with(status):
    return lambda request: httpx.Response(status, json={"error": {"message": "The fake server says no"}})


def refuse_the_connection(request):
    raise httpx.ConnectError("The fake server is off", request=request)


def answer_without_the_fields(request):
    return completion_response({"role": "assistant", "content": "{}"}, "stop", stream=False)


def cut_the_answer_off(request):
    return completion_response({"role": "assistant", "content": '{"chat_message": "Hal'}, "length", stream=False)


def serve_openai_with(server, monkeypatch) -> list[httpx.Request]:
    """Point the OpenAI client at the given fake server, skip its waits and return the requests it gets."""
    requests = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return server(request)

    monkeypatch.setattr(OfflineOpenAI, "answer", staticmethod(record))
    monkeypatch.setattr(openai, "OpenAI", OfflineOpenAI)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return requests


@pytest.mark.parametrize(
    ("server", "printed", "requests_sent"),
    [
        pytest.param(refuse_with(429), "Rate limited. Try again later.", 3, id="rate limit"),
        pytest.param(refuse_with(500), "The provider is down or out of reach.", 3, id="server error"),
        pytest.param(refuse_the_connection, "The provider is down or out of reach.", 3, id="no connection"),
        pytest.param(refuse_with(401), "The provider refused the API key.", 1, id="wrong key"),
        pytest.param(answer_without_the_fields, "No answer that fits the schema after 4 tries.", 4, id="wrong shape"),
        pytest.param(cut_the_answer_off, "The answer hit the token limit.", 1, id="cut off"),
    ],
)
def test_the_error_guide_catches_a_failed_call(server, printed, requests_sent, monkeypatch, capsys):
    guide = GUIDES / "error-handling.md"
    requests = serve_openai_with(server, monkeypatch)

    run_as_one_file(python_blocks(guide, "Catch a failed call"), guide)

    assert capsys.readouterr().out == f"{printed}\n"
    assert len(requests) == requests_sent


@pytest.mark.parametrize(("setting", "requests_sent"), [(0, 6), (1, 3)], ids=["numbers", "tenacity"])
def test_the_retry_settings_in_the_error_guide_send_the_requests_it_says(setting, requests_sent, monkeypatch):
    guide = GUIDES / "error-handling.md"
    requests = serve_openai_with(refuse_with(429), monkeypatch)
    setting_block = python_blocks(guide, "Set the number of tries")[setting]
    page = run_as_one_file(python_blocks(guide, "Catch a failed call") + [setting_block], guide)
    requests.clear()

    with pytest.raises(InstructorRetryException) as failure:
        page["agent"].run(page["question"])

    assert isinstance(failure.value.__cause__, openai.RateLimitError)
    assert len(requests) == requests_sent
