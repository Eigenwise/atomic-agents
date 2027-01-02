import asyncio
import warnings
from collections.abc import Callable
from pathlib import Path

import instructor
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.context import ChatHistory
from document_examples import OfflineAsyncOpenAI, OfflineOpenAI

QUESTION = BasicChatInputSchema(chat_message="Hello")
NAMED = "AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema]"


def config(client_class=OfflineOpenAI):
    return AgentConfig(client=instructor.from_openai(client_class()), model="m")


def future_warnings_of(act: Callable[[], object]) -> list[tuple[str, str, int]]:
    """Each FutureWarning as its message, the name of the file it points at and the line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        act()
    return [
        (str(warning.message), Path(warning.filename).name, warning.lineno)
        for warning in caught
        if issubclass(warning.category, FutureWarning)
    ]


def messages_of(act: Callable[[], object]) -> list[str]:
    return [message for message, _, _ in future_warnings_of(act)]


async def consume(stream):
    return [part async for part in stream]


def run(agent):
    agent.run(QUESTION)


def run_stream(agent):
    list(agent.run_stream(QUESTION))


def run_async(agent):
    asyncio.run(agent.run_async(QUESTION))


def run_async_stream(agent):
    asyncio.run(consume(agent.run_async_stream(QUESTION)))


@pytest.mark.parametrize(
    ("call", "client_class"),
    [
        (run, OfflineOpenAI),
        (run_stream, OfflineOpenAI),
        (run_async, OfflineAsyncOpenAI),
        (run_async_stream, OfflineAsyncOpenAI),
    ],
)
def test_a_bare_agent_says_at_its_first_run_which_line_to_write(call, client_class):
    agent = AtomicAgent(config(client_class))

    ((message, file, _),) = future_warnings_of(lambda: call(agent))

    assert message == (
        "This agent doesn't name its schemas, so it takes BasicChatInputSchema and answers in BasicChatOutputSchema. "
        f"For that write {NAMED}(config), or put your own schemas in the square brackets. This becomes an error in 3.0."
    )
    assert file == "test_unnamed_schemas.py"


def test_a_warning_turned_into_an_error_leaves_no_message_behind():
    agent = AtomicAgent(config())

    with warnings.catch_warnings(), pytest.raises(FutureWarning):
        warnings.simplefilter("error", FutureWarning)
        agent.run(QUESTION)

    assert agent.history.get_message_count() == 0


def test_an_awaited_run_warns_on_the_line_that_awaits_it():
    agent = AtomicAgent(config(OfflineAsyncOpenAI))

    async def program():
        await agent.run_async(QUESTION)

    ((_, file, line),) = future_warnings_of(lambda: asyncio.run(program()))

    assert (file, line) == ("test_unnamed_schemas.py", program.__code__.co_firstlineno + 1)


def test_a_class_without_schemas_reads_which_line_of_its_own_to_change():
    class Mine(AtomicAgent):
        pass

    agent = Mine(config())
    ((message, file, _),) = future_warnings_of(lambda: run(agent))

    assert message == (
        "Mine doesn't name its schemas, so it takes BasicChatInputSchema and answers in BasicChatOutputSchema. "
        f"For that write class Mine({NAMED}), or put your own schemas in the square brackets. This becomes an error in 3.0."
    )
    assert file == "test_unnamed_schemas.py"


def test_the_class_to_change_is_the_one_that_left_the_schemas_out():
    class Base(AtomicAgent):
        pass

    class Child(Base):
        pass

    (message,) = messages_of(lambda: run(Child(config())))

    assert message.startswith("Child doesn't name its schemas")
    assert f"write class Base({NAMED})," in message


class Question(BaseIOSchema):
    """A question."""

    chat_message: str


def test_a_class_that_sets_one_schema_is_told_that_one():
    class AsksQuestions(AtomicAgent):
        output_schema = Question

    (message,) = messages_of(lambda: run(AsksQuestions(config())))

    assert "so it takes BasicChatInputSchema and answers in Question. " in message
    assert "write class AsksQuestions(AtomicAgent[BasicChatInputSchema, Question])," in message


@pytest.mark.parametrize("options", [{}, {"history": ChatHistory()}], ids=["its own history", "a history for the run"])
def test_a_class_can_choose_its_schema_by_what_was_just_asked(options):
    class AnswersByInput(AtomicAgent):
        @property
        def output_schema(self):
            return Question if self.current_user_input.chat_message == "Hello" else BasicChatOutputSchema

    (message,) = messages_of(lambda: AnswersByInput(config()).run(QUESTION, **options))

    assert "answers in Question. " in message


def test_a_class_can_still_choose_its_schema_after_the_agent_is_built():
    class PicksLater(AtomicAgent):
        def __init__(self, agent_config):
            super().__init__(agent_config)
            self.picked = Question

        @property
        def output_schema(self):
            return self.picked

    (message,) = messages_of(lambda: run(PicksLater(config())))

    assert "answers in Question. " in message


class Named(AtomicAgent[Question, BasicChatOutputSchema]):
    pass


class Template[Input: BaseIOSchema, Output: BaseIOSchema](AtomicAgent[Input, Output]):
    pass


class HalfNamed[Output: BaseIOSchema](AtomicAgent[BasicChatInputSchema, Output]):
    pass


class ReadsItsSchemasWhileBuilding(AtomicAgent[Question, BasicChatOutputSchema]):
    def __init__(self, agent_config):
        super().__init__(agent_config)
        self.fields = list(self.input_schema.model_fields)


class Properties(AtomicAgent):
    @property
    def input_schema(self):
        return Question

    @property
    def output_schema(self):
        return BasicChatOutputSchema


def build_with[Input: BaseIOSchema, Output: BaseIOSchema](input_schema: type[Input], output_schema: type[Output]):
    return AtomicAgent[input_schema, output_schema](config())


@pytest.mark.parametrize(
    "build",
    [
        lambda: AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](config()),
        lambda: Named(config()),
        lambda: Template[BasicChatInputSchema, BasicChatOutputSchema](config()),
        lambda: HalfNamed[BasicChatOutputSchema](config()),
        lambda: ReadsItsSchemasWhileBuilding(config()),
        lambda: Properties(config()),
        lambda: build_with(BasicChatInputSchema, BasicChatOutputSchema),
    ],
    ids=["brackets", "subclass", "generic subclass", "half named", "read in __init__", "properties", "factory"],
)
def test_an_agent_that_names_its_schemas_is_quiet(build):
    def build_and_run():
        agent = build()
        agent.run({"chat_message": "Hello"}, history=ChatHistory())
        agent.run({"chat_message": "Hello"})

    assert messages_of(build_and_run) == []
