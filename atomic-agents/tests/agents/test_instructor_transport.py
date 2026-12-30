"""Drive a real Instructor client through a mocked HTTP transport.

The rest of the suite mocks the Instructor client itself, so it never sees how Instructor wraps the
response model or which keyword arguments it forwards into streaming. Both broke on Instructor 1.17
without any mocked test noticing.
"""

import json

import httpx
import instructor
import openai
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BasicChatInputSchema, BasicChatOutputSchema

ASSISTANT_ARGUMENTS = json.dumps({"chat_message": "hi there"})


def tool_call_chunk(arguments_piece: str) -> str:
    delta = {
        "tool_calls": [
            {
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {"name": "BasicChatOutputSchema", "arguments": arguments_piece},
            }
        ]
    }
    chunk = {"id": "chunk", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
    return "data: " + json.dumps(chunk) + "\n\n"


def respond_with_tool_call(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        frames = tool_call_chunk(ASSISTANT_ARGUMENTS[:10]) + tool_call_chunk(ASSISTANT_ARGUMENTS[10:]) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=frames.encode())
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "BasicChatOutputSchema", "arguments": ASSISTANT_ARGUMENTS},
            }
        ],
    }
    completion = {"id": "completion", "object": "chat.completion", "created": 0, "model": "m"}
    completion["choices"] = [{"index": 0, "message": message, "finish_reason": "tool_calls"}]
    completion["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    return httpx.Response(200, json=completion)


def agent_over_mock_transport(**model_api_parameters) -> AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]:
    raw_client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond_with_tool_call)))
    config = AgentConfig(client=instructor.from_openai(raw_client), model="m", model_api_parameters=model_api_parameters)
    return AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](config=config)


def async_agent_over_mock_transport(**model_api_parameters: bool) -> AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]:
    raw_client = openai.AsyncOpenAI(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond_with_tool_call))
    )
    config = AgentConfig(client=instructor.from_openai(raw_client), model="m", model_api_parameters=model_api_parameters)
    return AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](config=config)


def test_run_parses_the_tool_call_through_instructor():
    response = agent_over_mock_transport().run(BasicChatInputSchema(chat_message="hey"))

    assert response.chat_message == "hi there"


@pytest.mark.asyncio
async def test_run_async_parses_the_tool_call_through_instructor():
    response = await async_agent_over_mock_transport().run_async(BasicChatInputSchema(chat_message="hey"))

    assert response.chat_message == "hi there"


def test_run_stream_yields_partials_then_the_complete_response():
    partials = list(agent_over_mock_transport().run_stream(BasicChatInputSchema(chat_message="hey")))

    assert partials[-1].chat_message == "hi there"


def test_run_stream_honors_a_caller_strict_setting():
    partials = list(agent_over_mock_transport(strict=True).run_stream(BasicChatInputSchema(chat_message="hey")))

    assert partials[-1].chat_message == "hi there"


def test_closing_instructor_stream_keeps_only_completed_turns():
    agent = agent_over_mock_transport()
    agent.run(BasicChatInputSchema(chat_message="earlier question"))
    completed = agent.history.get_history()
    stream = agent.run_stream(BasicChatInputSchema(chat_message="new question"))

    next(stream)
    stream.close()

    assert agent.history.get_history() == completed


@pytest.mark.asyncio
async def test_run_async_stream_yields_the_complete_response() -> None:
    agent = async_agent_over_mock_transport()

    partials = [response async for response in agent.run_async_stream(BasicChatInputSchema(chat_message="hey"))]

    assert partials[-1].chat_message == "hi there"


@pytest.mark.asyncio
async def test_run_async_stream_honors_a_caller_strict_setting() -> None:
    agent = async_agent_over_mock_transport(strict=True)

    partials = [response async for response in agent.run_async_stream(BasicChatInputSchema(chat_message="hey"))]

    assert partials[-1].chat_message == "hi there"


@pytest.mark.asyncio
async def test_closing_async_instructor_stream_keeps_only_completed_turns():
    agent = async_agent_over_mock_transport()
    await agent.run_async(BasicChatInputSchema(chat_message="earlier question"))
    completed = agent.history.get_history()
    stream = agent.run_async_stream(BasicChatInputSchema(chat_message="new question"))

    await anext(stream)
    await stream.aclose()

    assert agent.history.get_history() == completed


class LabelsOutput(BaseIOSchema):
    """Labels by name."""

    labels: dict[str, str]


def test_json_schema_accepts_a_free_dictionary_when_strict_is_off():
    sent_formats = []

    def respond_with_labels(request: httpx.Request) -> httpx.Response:
        sent_formats.append(json.loads(request.content)["response_format"]["json_schema"])
        message = {"role": "assistant", "content": '{"labels": {"tone": "calm"}}'}
        completion = {"id": "completion", "object": "chat.completion", "created": 0, "model": "m"}
        completion["choices"] = [{"index": 0, "message": message, "finish_reason": "stop"}]
        return httpx.Response(200, json=completion)

    raw_client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond_with_labels)))
    client = instructor.from_openai(raw_client, mode=instructor.Mode.JSON_SCHEMA)
    config = AgentConfig(client=client, model="m", model_api_parameters={"strict": False})

    response = AtomicAgent[BasicChatInputSchema, LabelsOutput](config).run(BasicChatInputSchema(chat_message="hey"))

    assert response.labels == {"tone": "calm"}
    assert not sent_formats[0].get("strict")
