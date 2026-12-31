from typing import Annotated, Literal, TypedDict, assert_type

import httpx
import instructor
from instructor.decisions import Choice
from openai import AsyncOpenAI, OpenAI
from pydantic import Field
import pytest

from atomic_agents import AgentConfig, AtomicDecision, BaseIOSchema, DecisionConfig


class ModelSettings(TypedDict):
    model: str


class Question(BaseIOSchema):
    """A question to route."""

    chat_message: str


class Route(BaseIOSchema):
    """Where the question goes."""

    team: Annotated[Literal["billing", "technical"], Choice()] = Field(..., description="Which team should answer?")


def test_decision_results_keep_the_decision_schema() -> None:
    reply = {"answers": {"team": {"type": "choice", "choice": "billing", "confidence": 1, "probabilities": {"billing": 1}}}}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    client = instructor.from_provider(
        "typesafe/jev-1.14.0",
        mode=instructor.Mode.DECISIONS,
        api_key="synthetic-test-key",
        http_client=httpx.Client(transport=transport),
    )
    router = AtomicDecision[Question, Route](DecisionConfig(client=client))
    question = Question(chat_message="I was charged twice.")

    assert_type(router.run(question), Route)
    assert_type(router.run_with_probabilities(question).output, Route)


def test_optional_agent_settings_have_defaults() -> None:
    settings: ModelSettings = {"model": "test-model"}
    with OpenAI(api_key="synthetic-test-key") as provider_client:
        client = instructor.from_openai(provider_client)
        direct_configuration = AgentConfig(client=client, model="test-model")
        unpacked_configuration = AgentConfig(client=client, **settings)

    assert (direct_configuration.model_api_parameters, direct_configuration.max_context_tokens) == (None, None)
    assert (unpacked_configuration.model_api_parameters, unpacked_configuration.max_context_tokens) == (None, None)


def test_agent_settings_accept_an_async_client() -> None:
    client = instructor.from_openai(AsyncOpenAI(api_key="synthetic-test-key"))
    configuration = AgentConfig(client=client, model="test-model")
    client_read_back: instructor.Instructor = configuration.client
    assert client_read_back is client


def test_default_model_pins_string_gpt_5_6_terra() -> None:
    with OpenAI(api_key="synthetic-test-key") as provider_client:
        client = instructor.from_openai(provider_client)
        with pytest.warns(FutureWarning, match="got no model"):
            configuration = AgentConfig(client=client)
    assert configuration.model == "gpt-5.6-terra"
