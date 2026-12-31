"""What the four run methods do with the input and the client they get."""

import asyncio
from collections.abc import AsyncGenerator
import subprocess
import sys
from unittest.mock import Mock

import instructor
import pytest
from pydantic import Field, ValidationError

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema

SYNC_METHODS = ["run", "run_stream"]
ASYNC_METHODS = ["run_async", "run_async_stream"]
ALL_METHODS = SYNC_METHODS + ASYNC_METHODS


class Question(BaseIOSchema):
    """A question from a customer."""

    text: str = Field(..., description="The question itself.")


class Answer(BaseIOSchema):
    """An answer for the customer."""

    text: str = Field(..., description="The answer itself.")


class Invoice(BaseIOSchema):
    """An invoice."""

    number: int = Field(..., description="The invoice number.")


def client_for(method: str) -> Mock:
    async def answer(**_) -> Answer:
        return Answer(text="On its way.")

    async def answer_in_parts(**_) -> AsyncGenerator[Answer, None]:
        yield Answer(text="On its way.")

    client = Mock(spec=instructor.AsyncInstructor if method in ASYNC_METHODS else instructor.Instructor)
    completions = client.chat.completions
    if method in ASYNC_METHODS:
        completions.create, completions.create_partial = answer, answer_in_parts
    else:
        completions.create.return_value = Answer(text="On its way.")
        completions.create_partial.side_effect = lambda **_: iter([Answer(text="On its way.")])
    return client


def agent_for(method: str) -> AtomicAgent[Question, Answer]:
    return AtomicAgent[Question, Answer](AgentConfig(client=client_for(method), model="test-model"))


def call(agent: AtomicAgent, method: str, *user_input: object) -> None:
    async def await_answer() -> None:
        await agent.run_async(*user_input)

    async def collect_stream() -> None:
        async for _ in agent.run_async_stream(*user_input):
            pass

    match method:
        case "run":
            agent.run(*user_input)
        case "run_stream":
            list(agent.run_stream(*user_input))
        case "run_async":
            asyncio.run(await_answer())
        case "run_async_stream":
            asyncio.run(collect_stream())


@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_dict_that_fits_reaches_the_model_whole(method: str) -> None:
    agent = agent_for(method)

    call(agent, method, {"text": "Where is my parcel?"})

    question = agent.history.get_history()[0]
    assert question == {"role": "user", "content": '{"text":"Where is my parcel?"}'}
    assert agent.current_user_input == Question(text="Where is my parcel?")


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("misfit", [{"txt": "Where is my parcel?"}, {"text": 5}])
def test_a_dict_that_does_not_fit_names_the_field_and_what_the_agent_takes(method: str, misfit: dict) -> None:
    agent = agent_for(method)

    with pytest.raises(ValidationError, match="Question\ntext\n") as refusal:
        call(agent, method, misfit)

    assert refusal.value.__notes__ == ["Pass a Question, or a dict with its fields: text."]
    assert agent.history.get_history() == []


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("not_a_schema", ["Where is my parcel?", 5, ["Where is my parcel?"]])
def test_anything_else_says_what_to_pass(method: str, not_a_schema: object) -> None:
    agent = agent_for(method)
    expected = f"Got {type(not_a_schema).__name__}. Pass a Question, or a dict with its fields: text."

    with pytest.raises(TypeError, match=expected):
        call(agent, method, not_a_schema)

    assert agent.history.get_history() == []


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("empty", ["", {}, [], False])
def test_something_empty_still_counts_as_no_input_and_warns_at_the_line_of_the_caller(method: str, empty: object) -> None:
    agent = agent_for(method)

    with pytest.warns(FutureWarning, match=f"An empty {type(empty).__name__} counts as no input") as caught:
        call(agent, method, empty)

    assert [message["role"] for message in agent.history.get_history()] == ["assistant"]
    assert [warning.filename for warning in caught if warning.category is FutureWarning] == [__file__]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_a_schema_that_counts_as_false_is_sent(method: str) -> None:
    class EmptyBasket(Question):
        """A basket with nothing in it."""

        def __len__(self) -> int:
            return 0

    agent = agent_for(method)

    call(agent, method, EmptyBasket(text="Where is my parcel?"))

    assert agent.history.get_history()[0] == {"role": "user", "content": '{"text":"Where is my parcel?"}'}


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("wrong_input", [{"txt": "Where is it now?"}, "Where is it now?"])
def test_a_refused_input_leaves_the_agent_as_it_was(method: str, wrong_input: object) -> None:
    agent = agent_for(method)
    call(agent, method, Question(text="Where is my parcel?"))
    turn, messages = agent.history.get_current_turn_id(), agent.history.get_history()

    with pytest.raises((TypeError, ValidationError)):
        call(agent, method, wrong_input)

    assert agent.history.get_current_turn_id() == turn
    assert agent.history.get_history() == messages
    assert agent.current_user_input == Question(text="Where is my parcel?")


@pytest.mark.parametrize("method", ALL_METHODS)
def test_another_schema_still_runs_and_warns_at_the_line_of_the_caller(method: str) -> None:
    agent = agent_for(method)
    ways_out = "Got Invoice. Pass a Question, or a dict with its fields: text. Or name Invoice as the input schema"

    with pytest.warns(FutureWarning, match=ways_out) as caught:
        call(agent, method, Invoice(number=7))

    assert agent.history.get_history()[0]["content"] == '{"number":7}'
    assert [warning.filename for warning in caught if warning.category is FutureWarning] == [__file__]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_its_own_schema_a_subclass_and_no_input_pass_without_a_word(method: str, recwarn: pytest.WarningsRecorder) -> None:
    class UrgentQuestion(Question):
        """A question that can't wait."""

    agent = agent_for(method)
    call(agent, method, Question(text="Where is my parcel?"))
    call(agent, method, UrgentQuestion(text="Where is it now?"))
    call(agent, method)

    assert [message["role"] for message in agent.history.get_history()] == ["user", "assistant"] * 2 + ["assistant"]
    assert not [warning for warning in recwarn if warning.category is FutureWarning]


@pytest.mark.parametrize(
    ("method", "way_out"),
    [
        ("run", r"This agent has an async client. Use run_async\(\), or give it a sync client."),
        ("run_stream", r"This agent has an async client. Use run_async_stream\(\)"),
        ("run_async", r"This agent has a sync client. Use run\(\)"),
        ("run_async_stream", r"This agent has a sync client. Use run_stream\(\)"),
    ],
)
def test_the_wrong_kind_of_client_names_the_method_to_use(method: str, way_out: str) -> None:
    agent = agent_for("run" if method in ASYNC_METHODS else "run_async")

    with pytest.raises(TypeError, match=way_out) as raised:
        call(agent, method, Question(text="Where is my parcel?"))
    assert isinstance(raised.value, AssertionError), "2.17.0 raised an AssertionError"


def test_the_client_is_checked_in_optimized_python_too(tmp_path) -> None:
    program = tmp_path / "wrong_client.py"
    program.write_text(
        "import instructor, openai\n"
        "from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema as In, BasicChatOutputSchema as Out\n"
        "client = instructor.from_openai(openai.AsyncOpenAI(api_key='not-used'))\n"
        "AtomicAgent[In, Out](AgentConfig(client=client, model='m')).run({'chat_message': 'hello'})\n",
        encoding="utf-8",
    )

    optimized_run = subprocess.run([sys.executable, "-O", program], capture_output=True, text=True)

    assert "WrongClientError: This agent has an async client." in optimized_run.stderr
