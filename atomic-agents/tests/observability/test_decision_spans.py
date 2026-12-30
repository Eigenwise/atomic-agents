"""Decision spans, over offline Instructor decision clients."""

import asyncio
import json
from typing import Annotated, Any, Literal

import httpx
import instructor
import openai
import pytest
from instructor.decisions import Choice, Noul
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import Field

from atomic_agents import AgentConfig, AtomicAgent, AtomicDecision, BaseIOSchema, BaseTool, DecisionConfig
from atomic_agents.context import BaseDynamicContextProvider
from atomic_agents.observability import AtomicAgentsInstrumentor, TracingConfig
from instructor_transport import ScriptedResponse, instructor_client

VENDORS = ["typesafe", "openai"]
METHODS = ["run", "run_with_probabilities", "run_async", "run_with_probabilities_async"]
USAGE = {"input_tokens": 31, "output_tokens": 7}
PRIVATE_INPUT = "private-input-marker"


class Question(BaseIOSchema):
    """A customer message."""

    chat_message: str = Field(..., description="What the customer wrote.")


class Route(BaseIOSchema):
    """Where the message goes."""

    team: Annotated[Literal["billing", "technical"], Choice("A team")] = Field(..., description="Which team?")
    is_urgent: Annotated[float, Noul("The customer cannot work.")]


class Router(AtomicDecision[Question, Route]):
    pass


def reply(vendor: str, usage: object = USAGE) -> dict[str, Any]:
    team: dict[str, Any] = {"type": "choice", "choice": "billing", "confidence": 0.8125}
    if vendor == "typesafe":
        team["probabilities"] = {"billing": 0.90625, "technical": 0.09375}
        answers: object = {"team": team, "is_urgent": {"type": "noul", "noul": 0.34375}}
    else:
        team["probabilities"] = [{"value": "billing", "probability": 0.90625}, {"value": "technical", "probability": 0.09375}]
        answers = [{"name": "team", **team}, {"name": "is_urgent", "type": "predicate", "probability": 0.34375}]
    body = {"model": "test", "answers": answers}
    return body if usage is None else {**body, "usage": usage}


def openai_refusal() -> dict[str, Any]:
    return {
        "model": "test",
        "answers": [{"name": "team", "type": "refusal"}, {"name": "is_urgent", "type": "predicate", "probability": 0.5}],
    }


def build_router(
    vendor: str, body: dict[str, Any], *, asynchronous: bool = False, name: str | None = "support_router"
) -> Router:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    http_client = (httpx.AsyncClient if asynchronous else httpx.Client)(transport=transport)
    if vendor == "typesafe":
        client = instructor.from_provider(
            "typesafe/jev-1.14.0",
            async_client=asynchronous,
            mode=instructor.Mode.DECISIONS,
            api_key="test",
            http_client=http_client,
        )
    else:
        openai_client = openai.AsyncOpenAI if asynchronous else openai.OpenAI
        client = instructor.from_openai(openai_client(api_key="test", http_client=http_client), mode=instructor.Mode.DECISIONS)
    return Router(DecisionConfig(client=client, name=name))


def decide(method: str, vendor: str, body: dict[str, Any] | None = None, message: str = "I was charged twice.", **options):
    asynchronous = method.endswith("_async")
    router = build_router(vendor, reply(vendor) if body is None else body, asynchronous=asynchronous, **options)
    outcome = getattr(router, method)(Question(chat_message=message))
    return asyncio.run(outcome) if asynchronous else outcome


@pytest.fixture
def tracing():
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    exporter.provider = provider
    instrumentor = AtomicAgentsInstrumentor()
    instrumentor.instrument(tracer_provider=provider, config=TracingConfig(openinference_attributes=False))
    yield exporter
    instrumentor.uninstrument()
    provider.shutdown()


def configure(exporter: InMemorySpanExporter, config: TracingConfig) -> None:
    AtomicAgentsInstrumentor().instrument(tracer_provider=exporter.provider, config=config)


def only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    (span,) = exporter.get_finished_spans()
    return span


def everything_in(span: ReadableSpan) -> str:
    events = [dict(event.attributes) for event in span.events]
    return json.dumps([span.name, dict(span.attributes), events, span.status.description], default=str)


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("method", METHODS)
def test_one_decision_gives_one_span(tracing, vendor, method):
    decide(method, vendor)

    span = only_span(tracing)
    model = "jev-1.14.0" if vendor == "typesafe" else "gpt-6-luna"
    assert span.name == "decide support_router"
    assert span.status.status_code is StatusCode.OK
    assert span.attributes["gen_ai.operation.name"] == "decide"
    assert span.attributes["gen_ai.request.model"] == model
    assert span.attributes["atomic_agents.model"] == model
    assert span.attributes["gen_ai.provider.name"] == vendor
    assert span.attributes["atomic_agents.input_schema"] == "Question"
    assert span.attributes["atomic_agents.output_schema"] == "Route"
    assert json.loads(span.attributes["atomic_agents.input"]) == {"chat_message": "I was charged twice."}
    assert json.loads(span.attributes["atomic_agents.output"]) == {"team": "billing", "is_urgent": 0.34375}
    assert json.loads(span.attributes["atomic_agents.decision.answers"]) == {
        "team": {"probabilities": {"billing": 0.90625, "technical": 0.09375}, "confidence": 0.8125},
        "is_urgent": {"probabilities": {"true": 0.34375, "false": 0.65625}, "confidence": None},
    }
    assert span.attributes["gen_ai.usage.input_tokens"] == 31
    assert span.attributes["gen_ai.usage.output_tokens"] == 7
    assert not any(key.startswith(("llm.", "openinference.")) for key in span.attributes)


def test_span_is_named_after_the_class_without_a_name(tracing):
    decide("run", "typesafe", name=None)

    assert only_span(tracing).name == "decide Router"


@pytest.mark.parametrize("vendor", VENDORS)
def test_openinference_attributes_describe_an_llm_call(tracing, vendor):
    configure(tracing, TracingConfig(openinference_attributes=True))

    decide("run", vendor)

    attributes = only_span(tracing).attributes
    assert attributes["openinference.span.kind"] == "LLM"
    assert attributes["llm.model_name"] == attributes["gen_ai.request.model"]
    assert attributes["llm.token_count.prompt"] == 31
    assert attributes["llm.token_count.completion"] == 7
    assert attributes["llm.token_count.total"] == 38
    assert attributes["input.value"] == attributes["atomic_agents.input"]
    assert attributes["output.value"] == attributes["atomic_agents.output"]


@pytest.mark.parametrize(
    "usage, expected",
    [
        (None, {}),
        ({}, {}),
        ("unknown", {}),
        ({"input_tokens": None, "output_tokens": "many"}, {}),
        (
            {"input_tokens": 31, "input_tokens_details": {"cached_tokens": 3}},
            {
                "gen_ai.usage.input_tokens": 31,
                "gen_ai.usage.cache_read.input_tokens": 3,
                "llm.token_count.prompt": 31,
            },
        ),
    ],
)
def test_only_reported_token_counts_are_written(tracing, usage, expected):
    configure(tracing, TracingConfig(openinference_attributes=True))

    result = decide("run", "openai", reply("openai", usage))

    assert result.team == "billing"
    attributes = only_span(tracing).attributes
    assert {key: value for key, value in attributes.items() if "usage" in key or "token_count" in key} == expected


def test_unreadable_extras_are_left_out_and_the_call_still_succeeds(tracing):
    router = build_router("typesafe", reply("typesafe"))
    expected = Route(team="billing", is_urgent=0.34375)
    del router.client._provider
    router.client.create_with_completion = lambda **kwargs: (expected, {"answers": {"team": {"type": "choice"}}})

    result = router.run(Question(chat_message="I was charged twice."))

    assert result is expected
    span = only_span(tracing)
    assert span.status.status_code is StatusCode.OK
    assert "gen_ai.provider.name" not in span.attributes
    assert "atomic_agents.decision.answers" not in span.attributes


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("vendor", VENDORS)
def test_hide_outputs_leaves_out_the_pick_and_the_probabilities(tracing, method, vendor):
    configure(tracing, TracingConfig(hide_outputs=True, openinference_attributes=True))

    decide(method, vendor)

    span = only_span(tracing)
    exported = everything_in(span)
    for secret in ("billing", "0.90625", "0.09375", "0.8125", "0.34375", "0.65625"):
        assert secret not in exported
    assert span.attributes["atomic_agents.output"] == "__REDACTED__"
    assert span.attributes["atomic_agents.decision.answers"] == "__REDACTED__"
    assert "I was charged twice." in exported


@pytest.mark.parametrize("method", METHODS)
def test_hide_inputs_leaves_out_the_input(tracing, method):
    configure(tracing, TracingConfig(hide_inputs=True, openinference_attributes=True))

    decide(method, "openai", message=PRIVATE_INPUT)

    span = only_span(tracing)
    assert PRIVATE_INPUT not in everything_in(span)
    assert span.attributes["atomic_agents.input"] == "__REDACTED__"
    assert "billing" in span.attributes["atomic_agents.output"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("hidden", ["hide_inputs", "hide_outputs"])
def test_failures_respect_payload_visibility(tracing, asynchronous, hidden):
    configure(tracing, TracingConfig(openinference_attributes=True, **{hidden: True}))
    router = build_router("typesafe", reply("typesafe"), asynchronous=asynchronous)
    failure = ValueError(f"{PRIVATE_INPUT} was answered billing at 0.90625")

    def fail(**kwargs: object) -> None:
        raise failure

    router.client.create_with_completion = fail
    question = Question(chat_message=PRIVATE_INPUT)

    with pytest.raises(ValueError) as raised:
        asyncio.run(router.run_async(question)) if asynchronous else router.run(question)

    assert raised.value is failure
    span = only_span(tracing)
    assert span.status.status_code is StatusCode.ERROR
    exported = everything_in(span)
    assert "__REDACTED__" in span.status.description
    assert "0.90625" not in exported
    if hidden == "hide_inputs":
        assert PRIVATE_INPUT not in exported
    else:
        assert "billing" not in exported


@pytest.mark.parametrize("method", METHODS)
def test_refused_question_marks_the_span_failed_and_raises(tracing, method):
    with pytest.raises(ValueError, match="refused"):
        decide(method, "openai", openai_refusal())

    span = only_span(tracing)
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
    assert "refused" in span.status.description
    assert "atomic_agents.output" not in span.attributes


def test_cancelled_decision_is_marked(tracing):
    router = build_router("typesafe", reply("typesafe"), asynchronous=True)

    async def cancel(**kwargs: object) -> None:
        raise asyncio.CancelledError

    router.client.create_with_completion = cancel

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(router.run_async(Question(chat_message="I was charged twice.")))

    assert only_span(tracing).attributes["atomic_agents.cancelled"] is True


def test_decision_inside_a_tool_sits_under_it(tracing):
    class RoutingTool(BaseTool[Question, Route]):
        def run(self, params: Question) -> Route:
            return build_router("typesafe", reply("typesafe")).run(params)

    RoutingTool().run(Question(chat_message="I was charged twice."))

    decision, tool = tracing.get_finished_spans()
    assert decision.name == "decide support_router"
    assert decision.parent.span_id == tool.context.span_id


def test_decision_inside_an_agent_run_sits_under_it(tracing):
    class Answer(BaseIOSchema):
        """An answer."""

        answer: str = Field(...)

    class RoutingContext(BaseDynamicContextProvider):
        def get_info(self) -> str:
            return build_router("typesafe", reply("typesafe")).run(Question(chat_message="I was charged twice.")).team

    client = instructor_client(instructor.Mode.TOOLS, [ScriptedResponse()])
    agent = AtomicAgent[Question, Answer](AgentConfig(client=client, model="test"))
    agent.register_context_provider("routing", RoutingContext(title="Routing"))

    agent.run(Question(chat_message="I was charged twice."))

    spans = tracing.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    decisions = [span for span in spans if span.name == "decide support_router"]
    assert decisions
    for span in decisions:
        while span.parent is not None:
            span = by_id[span.parent.span_id]
        assert span.name == "invoke_agent AtomicAgent"


def test_suppressed_instrumentation_gives_no_span(tracing):
    token = context_api.attach(context_api.set_value("suppress_instrumentation", True))
    try:
        decide("run", "typesafe")
        decide("run_async", "typesafe")
    finally:
        context_api.detach(token)

    assert not tracing.get_finished_spans()


def test_uninstrument_restores_the_methods_and_stops_the_spans(tracing):
    AtomicAgentsInstrumentor().uninstrument()
    originals = (AtomicDecision._decide, AtomicDecision._decide_async)
    AtomicAgentsInstrumentor().instrument(tracer_provider=tracing.provider)
    assert AtomicDecision._decide is not originals[0]

    AtomicAgentsInstrumentor().uninstrument()
    for method in METHODS:
        decide(method, "typesafe")

    assert (AtomicDecision._decide, AtomicDecision._decide_async) == originals
    assert not hasattr(AtomicDecision._decide, "__wrapped__")
    assert not tracing.get_finished_spans()


@pytest.mark.parametrize("method", ["run", "run_async"])
def test_instrumenting_twice_gives_one_span(tracing, method):
    AtomicAgentsInstrumentor().instrument(tracer_provider=tracing.provider)

    decide(method, "typesafe")

    assert only_span(tracing).name == "decide support_router"
