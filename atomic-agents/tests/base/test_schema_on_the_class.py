"""A component's schemas can be read from its class, so an agent can take a tool's input schema by name."""

from unittest.mock import Mock, create_autospec

import instructor
import pytest

from atomic_agents import AgentConfig, AtomicAgent, AtomicDecision, BaseIOSchema, BaseTool
from atomic_agents.agents.atomic_agent import BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.base.base_prompt import BasePrompt
from atomic_agents.base.base_resource import BaseResource


class Question(BaseIOSchema):
    """A question that takes a search to answer."""

    text: str


class Search(BaseIOSchema):
    """A search on the web."""

    query: str


class Results(BaseIOSchema):
    """What the search found."""

    titles: list[str]


class SearchTool(BaseTool[Search, Results]):
    """Finds pages."""

    def run(self, params: Search) -> Results:
        return Results(titles=[f"A page about {params.query}"])


class SearchResource(BaseResource[Search, Results]):
    """Reads a page."""

    def read(self, params: Search) -> Results:
        return Results(titles=[params.query])


class SearchPrompt(BasePrompt[Search, Results]):
    """Writes a prompt."""

    def generate(self, params: Search) -> Results:
        return Results(titles=[params.query])


class SearchAgent(AtomicAgent[Search, Results]):
    """Answers a search."""


class SearchDecision(AtomicDecision[Search, Results]):
    """Decides on a search."""


COMPONENTS = [SearchTool, SearchResource, SearchPrompt, SearchAgent, SearchDecision]


@pytest.mark.parametrize("component", COMPONENTS)
def test_the_class_gives_its_schemas(component: type) -> None:
    assert (component.input_schema, component.output_schema) == (Search, Results)


@pytest.mark.parametrize("component", COMPONENTS)
def test_a_subclass_gives_the_schemas_of_its_parent(component: type) -> None:
    class Special(component):
        pass

    assert (Special.input_schema, Special.output_schema) == (Search, Results)


def test_an_agent_takes_a_tools_input_schema_by_name() -> None:
    client = Mock(spec=instructor.Instructor)
    client.chat.completions.create.side_effect = lambda *, response_model, **_: response_model(query="parcels")
    plan_search = AtomicAgent[Question, SearchTool.input_schema](AgentConfig(client=client, model="test-model"))

    search = plan_search.run(Question(text="Where is my parcel?"))

    assert SearchTool().run(search).titles == ["A page about parcels"]


@pytest.mark.parametrize(
    ("component", "schemas"),
    [(AtomicAgent, (BasicChatInputSchema, BasicChatOutputSchema)), (BaseTool, (BaseIOSchema, BaseIOSchema))],
)
def test_a_class_without_types_gives_what_its_instances_give(component: type, schemas: tuple[type, type]) -> None:
    class Untyped(component):
        pass

    assert (Untyped.input_schema, Untyped.output_schema) == schemas


@pytest.mark.parametrize("base", [BaseTool, BaseResource, BasePrompt, AtomicAgent, AtomicDecision])
def test_a_class_that_leaves_its_schemas_open_says_to_name_them(base: type) -> None:
    class Reusable[In: BaseIOSchema, Out: BaseIOSchema](base[In, Out]):
        pass

    with pytest.raises(AttributeError, match=r"class Yours\(Reusable\[YourInput, YourOutput\]\)"):
        Reusable.input_schema
    create_autospec(Reusable)


@pytest.mark.parametrize("base", [BaseTool, BaseResource, BasePrompt, AtomicAgent, AtomicDecision])
def test_schemas_named_in_brackets_only_are_not_answered_with_other_ones(base: type) -> None:
    with pytest.raises(AttributeError, match=rf"class Yours\({base.__name__}\[YourInput, YourOutput\]\)"):
        base[Search, Results].output_schema


def test_a_decision_without_types_says_to_name_them() -> None:
    with pytest.raises(AttributeError, match="AtomicDecision doesn't name its schemas"):
        AtomicDecision.output_schema


def test_the_schema_of_an_instance_stays_read_only() -> None:
    with pytest.raises(AttributeError):
        SearchTool().input_schema = Question
