"""What an agent on the default model sends to OpenAI, caught at the HTTP transport."""

from collections.abc import Awaitable, Callable
import json

import httpx
import instructor
from instructor import Mode, Provider
import openai
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema


type ChatAgent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]

QUESTION = BasicChatInputSchema(chat_message="hey")


class ConfigWithItsOwnDefaultModel(AgentConfig):
    model: str = "another-model"


class SentRequests:
    """An OpenAI endpoint that keeps every request body and answers none of them."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, object]] = []

    def client(self, mode: Mode = Mode.TOOLS) -> instructor.Instructor:
        http_client = httpx.Client(transport=httpx.MockTransport(self._keep))
        return instructor.from_openai(openai.OpenAI(api_key="test", http_client=http_client, max_retries=0), mode=mode)

    def async_client(self) -> instructor.AsyncInstructor:
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(self._keep))
        return instructor.from_openai(openai.AsyncOpenAI(api_key="test", http_client=http_client, max_retries=0))

    def _keep(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "kept"}})

    def body_from(self, agent: ChatAgent) -> dict[str, object]:
        with pytest.raises(Exception, match="kept"):
            agent.run(QUESTION)
        return self.bodies[-1]


@pytest.fixture
def openai_endpoint() -> SentRequests:
    return SentRequests()


def config_without_a_model(client: object, **options: object) -> AgentConfig:
    with pytest.warns(FutureWarning, match="got no model"):
        return AgentConfig(client=client, **options)


def build_agent(config: AgentConfig) -> ChatAgent:
    return AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](config)


def test_the_default_model_is_sent_with_reasoning_off(openai_endpoint: SentRequests) -> None:
    body = openai_endpoint.body_from(build_agent(config_without_a_model(openai_endpoint.client())))

    assert (body["model"], body["reasoning_effort"]) == ("gpt-5.6-terra", "none")


def test_streaming_is_sent_with_reasoning_off(openai_endpoint: SentRequests) -> None:
    agent = build_agent(config_without_a_model(openai_endpoint.client()))

    with pytest.raises(Exception, match="kept"):
        list(agent.run_stream(QUESTION))

    assert openai_endpoint.bodies[-1]["reasoning_effort"] == "none"


async def ask_async(agent: ChatAgent) -> None:
    await agent.run_async(QUESTION)


async def ask_async_streaming(agent: ChatAgent) -> None:
    async for _ in agent.run_async_stream(QUESTION):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("ask", [ask_async, ask_async_streaming])
async def test_async_calls_are_sent_with_reasoning_off(
    openai_endpoint: SentRequests, ask: Callable[[ChatAgent], Awaitable[None]]
) -> None:
    agent = build_agent(config_without_a_model(openai_endpoint.async_client()))

    with pytest.raises(Exception, match="kept"):
        await ask(agent)

    assert openai_endpoint.bodies[-1]["reasoning_effort"] == "none"


def test_other_parameters_go_along_with_reasoning_off(openai_endpoint: SentRequests) -> None:
    config = config_without_a_model(openai_endpoint.client(), model_api_parameters={"temperature": 0.5})

    body = openai_endpoint.body_from(build_agent(config))

    assert (body["temperature"], body["reasoning_effort"]) == (0.5, "none")
    assert config.model_api_parameters == {"temperature": 0.5}


def test_a_reasoning_effort_you_set_is_kept(openai_endpoint: SentRequests) -> None:
    config = config_without_a_model(openai_endpoint.client(), model_api_parameters={"reasoning_effort": "low"})

    assert openai_endpoint.body_from(build_agent(config))["reasoning_effort"] == "low"


@pytest.mark.parametrize("model", ["gpt-5.6-terra", "another-model"])
def test_a_model_you_name_gets_no_extra_parameter(openai_endpoint: SentRequests, model: str) -> None:
    body = openai_endpoint.body_from(build_agent(AgentConfig(client=openai_endpoint.client(), model=model)))

    assert "reasoning_effort" not in body


def test_a_subclass_with_its_own_default_model_gets_no_extra_parameter(openai_endpoint: SentRequests) -> None:
    body = openai_endpoint.body_from(build_agent(ConfigWithItsOwnDefaultModel(client=openai_endpoint.client())))

    assert "reasoning_effort" not in body


def test_a_model_set_on_the_agent_later_gets_no_extra_parameter(openai_endpoint: SentRequests) -> None:
    agent = build_agent(config_without_a_model(openai_endpoint.client()))
    agent.model = "another-model"

    assert "reasoning_effort" not in openai_endpoint.body_from(agent)


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.JSON_SCHEMA, Mode.RESPONSES_TOOLS])
def test_modes_that_can_reason_are_left_alone(openai_endpoint: SentRequests, mode: Mode) -> None:
    body = openai_endpoint.body_from(build_agent(config_without_a_model(openai_endpoint.client(mode))))

    assert body["model"] == "gpt-5.6-terra"
    assert "reasoning_effort" not in body


def test_another_provider_is_left_alone(openai_endpoint: SentRequests) -> None:
    client = openai_endpoint.client()
    client.provider = Provider.ANTHROPIC

    assert "reasoning_effort" not in openai_endpoint.body_from(build_agent(config_without_a_model(client)))
