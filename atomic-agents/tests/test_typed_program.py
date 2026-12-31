"""A program the way a user writes it. In CI mypy and pyright read it too, and have to flag the one wrong connection."""

# pyright: strict, reportUnnecessaryTypeIgnoreComment=true

from typing import assert_type
from unittest.mock import Mock

import instructor
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BaseTool


class Question(BaseIOSchema):
    """A question that takes a search to answer."""

    text: str


class Search(BaseIOSchema):
    """A search on the web."""

    query: str


class Results(BaseIOSchema):
    """What the search found."""

    titles: list[str]


class CountedResults(Results):
    """What the search found, and how much there is."""

    total: int


class SearchTool(BaseTool[Search, Results]):
    """Finds pages."""

    def run(self, params: Search) -> Results:
        return Results(titles=[f"A page about {params.query}"])


@pytest.fixture
def plan_search() -> AtomicAgent[Question, Search]:
    client = Mock(spec=instructor.Instructor)
    client.chat.completions.create.return_value = Search(query="parcels")
    return AtomicAgent[Question, Search](AgentConfig(client=client, model="test-model"))


def test_the_output_of_the_agent_goes_into_the_tool(plan_search: AtomicAgent[Question, Search]) -> None:
    search = plan_search.run(Question(text="Where is my parcel?"))
    results = SearchTool().run(search)

    assert_type(search, Search)
    assert_type(results, Results)
    assert results.titles == ["A page about parcels"]


def test_the_wrong_connection_is_flagged(plan_search: AtomicAgent[Question, Search]) -> None:
    results = SearchTool().run(Search(query="parcels"))

    with pytest.warns(FutureWarning, match="Got Results. Pass a Question"):
        plan_search.run(results)  # type: ignore[arg-type]


def test_a_schema_read_from_the_class_keeps_its_type() -> None:
    assert_type(SearchTool.input_schema, type[Search])
    assert_type(SearchTool().output_schema, type[Results])
    assert SearchTool.input_schema(query="parcels") == Search(query="parcels")


def test_a_tool_may_still_give_its_schema_with_a_property() -> None:
    class CountingSearchTool(SearchTool):
        """Finds pages, and says how many."""

        @property
        def output_schema(self) -> type[CountedResults]:
            return CountedResults

    assert_type(CountingSearchTool().output_schema, type[CountedResults])
    assert CountingSearchTool().output_schema is CountedResults
