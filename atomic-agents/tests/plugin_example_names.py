"""The names the plugin's Python fragments borrow from the reader's own project.

A skill shows `agent.run(...)` without building an agent first. Everything such a fragment
takes for granted is given here, and nowhere else.
"""

from types import ModuleType
from typing import Any

import instructor
import openai
from pydantic import Field, create_model

from atomic_agents import (
    AgentConfig,
    AtomicAgent,
    BaseIOSchema,
    BaseTool,
    BaseToolConfig,
    BasicChatInputSchema,
    BasicChatOutputSchema,
)
from atomic_agents.context import BaseDynamicContextProvider, ChatHistory, SystemPromptGenerator
from document_examples import REPOSITORY, python_blocks, run_as_one_file

FRAMEWORK_REFERENCES = REPOSITORY / "claude-plugin" / "atomic-agents" / "skills" / "framework" / "references"
MODEL = "gpt-5.6-terra"
API_PARAMETERS = {"reasoning_effort": "none"}


class MyInput(BaseIOSchema):
    """The reader's input."""

    text: str = Field("text", description="What the reader sends.")

    def __init__(self, *_, **fields):
        """A fragment writes `MyInput(...)` where the reader fills in their own values."""
        super().__init__(**fields)


class MyOutput(BaseIOSchema):
    """The reader's output."""

    text: str = Field(..., description="What the model answers.")
    stop: bool = Field(True, description="Ends a loop that waits for the model to say so.")


class UserQuery(BaseIOSchema):
    """A question from a user."""

    question: str = Field("question", description="The question.")


class CalculatorInput(BaseIOSchema):
    """An arithmetic expression."""

    expression: str = Field(..., description="The expression.")


class SearchInput(BaseIOSchema):
    """A web search."""

    query: str = Field(..., description="The query.")


def schema(name: str, **fields) -> type[BaseIOSchema]:
    """A schema of the reader's own, with the fields a fragment reads or writes."""
    return create_model(
        name, __base__=BaseIOSchema, __doc__=f"The reader's {name}.", **{field: (kind, ...) for field, kind in fields.items()}
    )


RawDoc = schema("RawDoc", text=str)
Entities = schema("Entities", entities=list[str])
ScoreQuery = create_model(
    "ScoreQuery", __base__=BaseIOSchema, __doc__="What to score.", entities=(list[str], ...), threshold=(float, 0.5)
)
Scored = schema("Scored", scored=list[str])
SummaryReq = schema("SummaryReq", scored=Scored)
DocLookup = schema("DocLookup", q=str)
UserLookup = schema("UserLookup", q=str)
Items = schema("Items", items=list[str])
Summary = schema("Summary", docs=list[str], users=list[str])
DraftRequest = create_model(
    "DraftRequest", __base__=BaseIOSchema, __doc__="What to write.", topic=(str, ...), revise_notes=(str, "")
)
Draft = schema("Draft", text=str)
ReviewReq = schema("ReviewReq", draft=str)
Verdict = schema("Verdict", accept=bool, notes=str)
WriterIn = schema("WriterIn", task=str)
WriterOut = schema("WriterOut", content=str)
ReviewerIn = schema("ReviewerIn", content_to_review=str)
ReviewerOut = schema("ReviewerOut", approved=bool, feedback=str)
WeatherInput = schema("WeatherInput", city=str)
WeatherOutput = create_model(
    "WeatherOutput",
    __base__=BaseIOSchema,
    __doc__="The weather.",
    status=(str, ...),
    temperature_c=(float | None, None),
    summary=(str | None, None),
    error=(str | None, None),
)


class WeatherConfig(BaseToolConfig):
    api_key: str = ""
    base_url: str = "http://localhost"
    timeout: float = 1.0


AGENTS_OF_THE_READER = {
    "extractor": (RawDoc, Entities),
    "scorer": (ScoreQuery, Scored),
    "summarizer": (SummaryReq, BasicChatOutputSchema),
    "doc_agent": (DocLookup, Items),
    "user_agent": (UserLookup, Items),
    "summary_agent": (Summary, BasicChatOutputSchema),
}


class AgentOfTheReader[InputSchema: BaseIOSchema, OutputSchema: BaseIOSchema](AtomicAgent[InputSchema, OutputSchema]):
    """One `agent` for fragments that show the sync and the async calls side by side.

    `agent.run(...)` in a fragment means "with your input here", so `...` becomes one.
    """

    def run(self, user_input=None):
        return super().run(self._filled_in(user_input))

    async def run_async(self, user_input=None):
        return await self._as_async_agent().run_async(self._filled_in(user_input))

    async def run_async_stream(self, user_input=None):
        async for partial in self._as_async_agent().run_async_stream(self._filled_in(user_input)):
            yield partial

    def _filled_in(self, user_input):
        return MyInput() if user_input is ... else user_input

    def _as_async_agent(self) -> AtomicAgent[InputSchema, OutputSchema]:
        client = instructor.from_openai(openai.AsyncOpenAI())
        config = AgentConfig(client=client, model=MODEL, model_api_parameters=API_PARAMETERS)
        return AtomicAgent[self.input_schema, self.output_schema](config)


class NamedContext(BaseDynamicContextProvider):
    def __init__(self, *_):
        super().__init__(title=type(self).__name__)

    def set(self, *_):
        pass

    async def refresh(self):
        pass

    def get_info(self) -> str:
        return "context"


class EmptyVectorDatabase:
    def search(self, query, k):
        return []


async def fetch_remote() -> str:
    return "remote"


def render_schema(connection) -> str:
    return "schema"


def borrowed_names() -> dict[str, Any]:
    """A fresh set for one document. Call it after the OpenAI SDK has been taken offline."""
    client = instructor.from_openai(openai.OpenAI())
    config = AgentConfig(client=client, model=MODEL, model_api_parameters=API_PARAMETERS)

    def build_agent() -> AtomicAgent[MyInput, MyOutput]:
        return AgentOfTheReader[MyInput, MyOutput](config.model_copy(update={"history": ChatHistory()}))

    history = ChatHistory()
    history.add_message("user", MyInput())
    expected = MyOutput(text="1")

    names = {
        "__name__": "__main__",
        "AgentConfig": AgentConfig,
        "AtomicAgent": AtomicAgent,
        "BaseDynamicContextProvider": BaseDynamicContextProvider,
        "BaseIOSchema": BaseIOSchema,
        "BaseTool": BaseTool,
        "BaseToolConfig": BaseToolConfig,
        "BasicChatInputSchema": BasicChatInputSchema,
        "BasicChatOutputSchema": BasicChatOutputSchema,
        "ChatHistory": ChatHistory,
        "Field": Field,
        "SystemPromptGenerator": SystemPromptGenerator,
        "UserQuery": UserQuery,
        "WeatherInput": WeatherInput,
        "WeatherOutput": WeatherOutput,
        "WeatherConfig": WeatherConfig,
        "RawDoc": RawDoc,
        "Entities": Entities,
        "ScoreQuery": ScoreQuery,
        "SummaryReq": SummaryReq,
        "DocLookup": DocLookup,
        "UserLookup": UserLookup,
        "Summary": Summary,
        "DraftRequest": DraftRequest,
        "ReviewReq": ReviewReq,
        "WriterIn": WriterIn,
        "WriterOut": WriterOut,
        "ReviewerIn": ReviewerIn,
        "ReviewerOut": ReviewerOut,
        "doc": "A document.",
        "done": False,
        "next_url": "https://example.com",
        "scrape": lambda url: url,
        "NextStep": MyInput,
        "CalculatorInput": CalculatorInput,
        "SearchInput": SearchInput,
        "client": client,
        "c": client,
        "model": MODEL,
        "m": "the-readers-model",
        "config": config,
        "router_cfg": config,
        "history": history,
        "turn_id": history.get_current_turn_id(),
        "input_data": MyInput(),
        "query_input": MyInput(),
        "system_prompt": SystemPromptGenerator(),
        "query": MyInput(),
        "rag": NamedContext(),
        "ctx": NamedContext(),
        "vector_db": EmptyVectorDatabase(),
        "fetch_remote": fetch_remote,
        "render_schema": render_schema,
        "expected": expected,
        "expected_final_output": expected,
        "fake_async_client": instructor.from_openai(openai.AsyncOpenAI()),
        "fake_streaming_client": instructor.from_openai(openai.AsyncOpenAI()),
    }
    names |= {name: MyInput for name in ("MyInput", "Input", "In")}
    names |= {name: MyOutput for name in ("MyOutput", "Output", "Out", "RouteOut", "WorkOut")}
    names |= {name: build_agent() for name in ("agent", "router", "billing_agent", "tech_agent", "agent_a", "agent_b")}
    names |= {name: type(name, (NamedContext,), {}) for name in ("UserCtx", "TimeCtx", "SessionCtx", "ScrapedContentCtx")}
    for name, (input_schema, output_schema) in AGENTS_OF_THE_READER.items():
        names[name] = AgentOfTheReader[input_schema, output_schema](config.model_copy(update={"history": ChatHistory()}))
    names["writer"] = AtomicAgent[DraftRequest, Draft](config)
    names["reviewer"] = AtomicAgent[ReviewReq, Verdict](config)
    return names


def modules_of_the_reader() -> dict[str, ModuleType]:
    """The `my_app` package that testing.md imports, built from the code the other references show."""
    weather = run_the_block_that_defines(
        "class WeatherTool", FRAMEWORK_REFERENCES.parents[1] / "create-atomic-tool" / "SKILL.md"
    )
    schemas = run_the_block_that_defines("class SearchQuery", FRAMEWORK_REFERENCES / "schemas.md")

    class Answer(BaseIOSchema):
        """The answer to a question."""

        text: str = Field(..., description="The answer.")

    def create_qa_agent(client, model) -> AtomicAgent[UserQuery, Answer]:
        return AtomicAgent[UserQuery, Answer](AgentConfig(client=client, model=model))

    contents = {
        "my_app": {},
        "my_app.schemas": schemas | {"UserQuery": UserQuery, "Answer": Answer},
        "my_app.agents": {},
        "my_app.agents.qa_agent": {"create_qa_agent": create_qa_agent},
        "my_app.tools": {},
        "my_app.tools.weather_tool": weather,
    }
    modules = {}
    for name, members in contents.items():
        modules[name] = ModuleType(name)
        vars(modules[name]).update({key: value for key, value in members.items() if not key.startswith("__")})
    return modules


def run_the_block_that_defines(definition: str, document) -> dict[str, Any]:
    block = next(block for block in python_blocks(document) if definition in block)
    namespace = {"__name__": "__main__", "BaseIOSchema": BaseIOSchema, "BaseToolConfig": BaseToolConfig}
    return run_as_one_file([block], document, namespace)
