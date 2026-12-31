"""A dict as input is recorded the way its schema shows it, so a secret field stays hidden."""

import asyncio
from collections import UserDict
import json

import instructor
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import Field, SecretStr, ValidationError, model_validator

from atomic_agents import AgentConfig, AtomicAgent, AtomicDecision, BaseIOSchema, DecisionConfig
from atomic_agents.observability import AtomicAgentsInstrumentor, TracingConfig
from instructor_transport import ScriptedResponse, async_instructor_client, instructor_client
from test_decision_spans import Route, build_router, reply

AGENT_METHODS = ["run", "run_stream", "run_async", "run_async_stream"]
DECISION_METHODS = ["run", "run_async"]
PASSWORD = "private-password-marker"


class SignIn(BaseIOSchema):
    """Who signs in."""

    user_name: str
    password: SecretStr
    note: str = Field("", exclude=True)


class Answer(BaseIOSchema):
    """The answer."""

    answer: str


class Order(BaseIOSchema):
    """An order, that still takes the old name of its number."""

    number: int = 0

    @model_validator(mode="before")
    @classmethod
    def take_the_old_name(cls, data: dict[str, int]) -> dict[str, int]:
        if "order_id" in data:
            data["number"] = data.pop("order_id")
        return data


@pytest.fixture
def exporter():
    provider, exporter = TracerProvider(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = AtomicAgentsInstrumentor()
    instrumentor.instrument(tracer_provider=provider, config=TracingConfig(llm_spans=False))
    yield exporter
    instrumentor.uninstrument()
    provider.shutdown()


def run_agent(method: str, user_input: dict[str, str]) -> None:
    client_for = async_instructor_client if "async" in method else instructor_client
    client = client_for(instructor.Mode.TOOLS, [ScriptedResponse()])
    agent = AtomicAgent[SignIn, Answer](AgentConfig(client=client, model="test-model"))

    async def collect_stream() -> None:
        async for _ in agent.run_async_stream(user_input):
            pass

    match method:
        case "run":
            agent.run(user_input)
        case "run_stream":
            list(agent.run_stream(user_input))
        case "run_async":
            asyncio.run(agent.run_async(user_input))
        case "run_async_stream":
            asyncio.run(collect_stream())


def run_decision(method: str, user_input: dict[str, str]) -> None:
    client = build_router("typesafe", reply("typesafe"), asynchronous=method == "run_async").client
    outcome = getattr(AtomicDecision[SignIn, Route](DecisionConfig(client=client)), method)(user_input)
    if method == "run_async":
        asyncio.run(outcome)


CALLS = [(run_agent, method) for method in AGENT_METHODS] + [(run_decision, method) for method in DECISION_METHODS]


@pytest.mark.parametrize(("call", "method"), CALLS)
def test_a_dict_is_recorded_as_its_schema_shows_it(exporter, call, method) -> None:
    call(method, {"user_name": "ada", "password": PASSWORD, "note": "private-note-marker"})

    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["atomic_agents.input"]) == {"user_name": "ada", "password": "**********"}
    assert "private-" not in span.to_json()


def test_another_mapping_is_recorded_as_its_schema_shows_it_too(exporter) -> None:
    run_agent("run", UserDict({"user_name": "ada", "password": PASSWORD}))

    (span,) = exporter.get_finished_spans()
    assert PASSWORD not in span.to_json()


def test_recording_a_dict_leaves_it_as_the_caller_gave_it(exporter) -> None:
    client = instructor_client(instructor.Mode.TOOLS, [ScriptedResponse()])
    order = {"order_id": 7}
    seen_by_the_run = []
    agent = AtomicAgent[Order, Answer](AgentConfig(client=client, model="test-model"))
    start_turn = agent._start_turn
    agent._start_turn = lambda user_input: seen_by_the_run.append(dict(user_input)) or start_turn(user_input)

    agent.run(order)

    assert seen_by_the_run == [{"order_id": 7}]
    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["atomic_agents.input"]) == {"number": 7}


def test_an_empty_dict_is_recorded_without_the_defaults_the_model_never_got(exporter) -> None:
    client = instructor_client(instructor.Mode.TOOLS, [ScriptedResponse()])

    with pytest.warns(FutureWarning, match="counts as no input"):
        AtomicAgent[Order, Answer](AgentConfig(client=client, model="test-model")).run({})

    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["atomic_agents.input"]) == {}


@pytest.mark.parametrize("method", AGENT_METHODS)
def test_a_dict_that_does_not_fit_an_agent_is_left_out_of_its_span(exporter, method) -> None:
    with pytest.warns(FutureWarning, match="user_name: missing"):
        run_agent(method, {"password": PASSWORD})

    (span,) = exporter.get_finished_spans()
    assert "atomic_agents.input" not in span.attributes
    assert PASSWORD not in span.to_json()


@pytest.mark.parametrize("method", DECISION_METHODS)
def test_a_dict_that_does_not_fit_a_decision_marks_the_span_failed_without_an_input(exporter, method) -> None:
    with pytest.raises(ValidationError):
        run_decision(method, {"password": PASSWORD})

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert "atomic_agents.input" not in span.attributes
