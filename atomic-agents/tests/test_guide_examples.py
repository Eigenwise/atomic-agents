"""Run the Python in the guides the way a reader does."""

import asyncio
import json

from document_examples import (
    OfflineAsyncOpenAI,
    REPOSITORY,
    answer_in_the_requested_schema,
    python_blocks,
    run_as_one_file,
    tool_call_response,
)
import httpx
import openai
import pytest

GUIDES = REPOSITORY / "docs" / "guides"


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
