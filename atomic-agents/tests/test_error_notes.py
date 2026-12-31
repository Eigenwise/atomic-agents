"""The note under an error of the provider or of Instructor, saying which of your calls it came from."""

import asyncio
import json
import subprocess
import sys
import textwrap

import httpx
import instructor
import openai
import pytest
from instructor.core.exceptions import InstructorRetryException
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import Field, ValidationError, field_validator

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.context import BaseDynamicContextProvider, SystemPromptGenerator
from atomic_agents.observability import AtomicAgentsInstrumentor, TracingConfig
from document_examples import tool_call_response

METHODS = ["run", "run_stream", "run_async", "run_async_stream"]
QUESTION = BasicChatInputSchema(chat_message="Hello")
PRIVATE = "private-marker"
EASIER = "Make those fields easier to fill (a clearer description, or optional)."


def refused(status):
    return lambda request: httpx.Response(status, json={"error": {"message": "The fake server says no"}})


def arguments_of(schema_name, arguments):
    return lambda request: tool_call_response(schema_name, arguments, json.loads(request.content).get("stream", False))


def completion(content):
    choice = {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
    return {"id": "completion", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}


def agent_answered_by(server, method="run", output_schema=BasicChatOutputSchema, **options):
    is_async = "async" in method
    http_client = (httpx.AsyncClient if is_async else httpx.Client)(transport=httpx.MockTransport(server))
    provider_client = (openai.AsyncOpenAI if is_async else openai.OpenAI)(
        api_key="not-used", max_retries=0, http_client=http_client
    )
    config = AgentConfig(client=instructor.from_openai(provider_client), model="test-model", **options)
    return AtomicAgent[BasicChatInputSchema, output_schema](config)


def call(agent, method, user_input=QUESTION):
    async def collect():
        return [part async for part in agent.run_async_stream(user_input)]

    match method:
        case "run":
            return agent.run(user_input)
        case "run_stream":
            return list(agent.run_stream(user_input))
        case "run_async":
            return asyncio.run(agent.run_async(user_input))
        case _:
            return asyncio.run(collect())


def error_of(agent, method="run", expected=InstructorRetryException):
    with pytest.raises(expected) as raised:
        call(agent, method)
    return raised.value


def notes_of(error):
    return getattr(error, "__notes__", [])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("status", [400, 401, 404, 429])
def test_a_refused_request_names_the_agent_and_the_model(method, status):
    error = error_of(agent_answered_by(refused(status), method, name="writer"), method)

    assert notes_of(error) == ["The provider refused the request of agent 'writer', for model 'test-model'."]
    assert type(error.__cause__).__module__.startswith("openai")
    assert "The fake server says no" in str(error)
    assert "refused the request" not in str(error)


def test_an_agent_without_a_name_is_called_this_agent():
    error = error_of(agent_answered_by(refused(404)))

    assert notes_of(error) == ["The provider refused the request of this agent, for model 'test-model'."]


@pytest.mark.parametrize("method", ["run", "run_async"])
def test_an_answer_that_never_fits_names_the_fields_and_why(method):
    agent = agent_answered_by(arguments_of("BasicChatOutputSchema", {"wrong": 1}), method)

    assert notes_of(error_of(agent, method)) == [
        "test-model answered 4 times and never fit BasicChatOutputSchema. The last answer: chat_message: Field required. "
        + EASIER
    ]


def test_one_try_is_counted_as_one():
    agent = agent_answered_by(arguments_of("BasicChatOutputSchema", {}), model_api_parameters={"max_retries": 0})

    assert notes_of(error_of(agent))[0].startswith("test-model answered 1 time and didn't fit BasicChatOutputSchema.")


@pytest.mark.parametrize("method", ["run_stream", "run_async_stream"])
def test_a_stream_that_does_not_fit_has_the_note_too(method):
    agent = agent_answered_by(arguments_of("BasicChatOutputSchema", {"chat_message": 5}), method)
    with pytest.raises((InstructorRetryException, ValidationError)) as raised:
        call(agent, method)

    (note,) = notes_of(raised.value)
    assert "BasicChatOutputSchema. The last answer: chat_message: Input should be a valid string. " in note


def test_a_request_that_timed_out_was_not_refused():
    assert notes_of(error_of(agent_answered_by(refused(408)))) == []


class Line(BaseIOSchema):
    """One line of an order."""

    amount: int


class Order(BaseIOSchema):
    """An order."""

    lines: list[Line]
    prices: dict[str, int] = Field(default_factory=dict)
    code: str = ""

    @field_validator("code")
    @classmethod
    def known_code(cls, code: str) -> str:
        if code:
            raise ValueError(f"{code} is not a code we know")
        return code


@pytest.mark.parametrize(
    ("output_schema", "tool", "wrong_answer"),
    [(Line | Order, "Line", {"wrong": 1}), (list[Line], "IterableLine", {"tasks": [{"wrong": 1}]})],
    ids=["union", "list"],
)
def test_an_answer_of_several_schemas_keeps_its_own_error(output_schema, tool, wrong_answer):
    unknown_model = error_of(agent_answered_by(refused(404), output_schema=output_schema))
    misfit = error_of(agent_answered_by(arguments_of(tool, wrong_answer), output_schema=output_schema))

    assert notes_of(unknown_model) == ["The provider refused the request of this agent, for model 'test-model'."]
    assert notes_of(misfit) == []


@pytest.mark.parametrize("method", METHODS)
def test_a_note_never_holds_what_the_model_or_the_user_wrote(method):
    answer = {"lines": [{"amount": PRIVATE}], "prices": {PRIVATE: PRIVATE}, "code": PRIVATE}
    agent = agent_answered_by(arguments_of("Order", answer), method, output_schema=Order)
    with pytest.raises((InstructorRetryException, ValidationError)) as raised:
        call(agent, method, BasicChatInputSchema(chat_message=PRIVATE))

    (note,) = notes_of(raised.value)
    assert PRIVATE not in note
    assert "lines.amount: Input should be a valid integer" in note


def test_a_check_of_your_own_is_named_without_its_words():
    agent = agent_answered_by(arguments_of("Order", {"lines": [], "code": PRIVATE}), output_schema=Order)

    assert "The last answer: code: it didn't pass a check. " in notes_of(error_of(agent))[0]


def test_an_answer_that_is_no_json_has_no_field_to_make_easier():
    def plain_text(request):
        return httpx.Response(200, json=completion("Sorry"))

    client = instructor.from_openai(
        openai.OpenAI(api_key="not-used", http_client=httpx.Client(transport=httpx.MockTransport(plain_text))),
        mode=instructor.Mode.JSON_SCHEMA,
    )
    agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](AgentConfig(client=client, model="test-model"))

    (note,) = notes_of(error_of(agent))
    assert note.startswith("test-model answered 4 times and never fit BasicChatOutputSchema. The last answer: Invalid JSON: ")
    assert note.endswith(" The error above shows what came back.")


def unreachable(request):
    raise httpx.ConnectError("The fake server is off", request=request)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("server", [refused(500), unreachable], ids=["server error", "no connection"])
def test_other_errors_get_no_note(method, server):
    assert notes_of(error_of(agent_answered_by(server, method), method)) == []


@pytest.mark.parametrize("method", ["run_stream", "run_async_stream"])
def test_an_error_in_your_own_code_around_a_stream_gets_no_note(method):
    agent = agent_answered_by(arguments_of("BasicChatOutputSchema", {"chat_message": "Hi"}), method)

    def check():
        BasicChatOutputSchema.model_validate({})

    async def consume():
        async for _ in agent.run_async_stream(QUESTION):
            check()

    with pytest.raises(ValidationError) as raised:
        if method == "run_stream":
            for _ in agent.run_stream(QUESTION):
                check()
        else:
            asyncio.run(consume())

    assert notes_of(raised.value) == []


class Unready(BaseDynamicContextProvider):
    def get_info(self) -> str:
        BasicChatOutputSchema.model_validate({})
        return ""


@pytest.mark.parametrize("method", METHODS)
def test_an_error_while_the_prompt_is_built_gets_no_note(method):
    generator = SystemPromptGenerator(context_providers={"unready": Unready("Unready")})
    agent = agent_answered_by(refused(500), method, system_prompt_generator=generator)

    assert notes_of(error_of(agent, method, ValidationError)) == []


def test_a_cancelled_run_gets_no_note():
    async def never(request):
        await asyncio.sleep(60)

    async def cancel_it():
        task = asyncio.create_task(agent_answered_by(never, "run_async").run_async(QUESTION))
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError) as raised:
        asyncio.run(cancel_it())

    assert notes_of(raised.value) == []


@pytest.mark.parametrize(
    ("answer", "note"),
    [
        (
            "httpx.Response(404, json={'error': {'message': 'No such model'}})",
            "The provider refused the request of this agent, for model 'test-model'.",
        ),
        (
            f"httpx.Response(200, json={completion('{}')!r})",
            "test-model answered 4 times and never fit BasicChatOutputSchema. The last answer: chat_message: Field required. "
            + EASIER,
        ),
    ],
    ids=["refused", "wrong shape"],
)
def test_the_note_is_the_last_thing_an_uncaught_error_prints(answer, note, tmp_path):
    program = tmp_path / "uncaught.py"
    program.write_text(
        textwrap.dedent(
            f"""
            import httpx, instructor, openai
            from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema as In, BasicChatOutputSchema as Out

            transport = httpx.MockTransport(lambda request: {answer})
            sdk = openai.OpenAI(api_key="not-used", http_client=httpx.Client(transport=transport))
            client = instructor.from_openai(sdk, mode=instructor.Mode.JSON_SCHEMA)
            AtomicAgent[In, Out](AgentConfig(client=client, model="test-model")).run(In(chat_message="Hello"))
            """
        ),
        encoding="utf-8",
    )

    printed = subprocess.run([sys.executable, program], capture_output=True, text=True).stderr

    assert printed.rstrip().splitlines()[-1] == note


@pytest.fixture
def exporter():
    provider, exporter = TracerProvider(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = AtomicAgentsInstrumentor()
    instrumentor.instrument(tracer_provider=provider, config=TracingConfig(hide_inputs=True, hide_outputs=True))
    yield exporter
    instrumentor.uninstrument()
    provider.shutdown()


@pytest.mark.parametrize("method", METHODS)
def test_a_note_brings_nothing_into_a_trace_with_hidden_payloads(method, exporter):
    answer = {"lines": [{"amount": PRIVATE}], "code": PRIVATE}
    agent = agent_answered_by(arguments_of("Order", answer), method, output_schema=Order)
    with pytest.raises((InstructorRetryException, ValidationError)) as raised:
        call(agent, method, BasicChatInputSchema(chat_message=PRIVATE))

    recorded = "".join(span.to_json() for span in exporter.get_finished_spans())
    assert notes_of(raised.value)
    assert PRIVATE not in recorded
    assert "never fit" not in recorded and "didn't fit" not in recorded
