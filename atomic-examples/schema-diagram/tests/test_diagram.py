"""The diagram of the support desk and the rules it is drawn by. No key, no network, no model."""

from pathlib import Path
import sys
from typing import Literal, Optional

import instructor
import openai
import pytest
from pydantic import BaseModel, Field

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BaseTool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema_diagram.diagram import Link, Step, draw, type_name  # noqa: E402
from schema_diagram.main import support_desk_diagram  # noqa: E402
from schema_diagram.pipeline import ArticleLookup, ArticleQuery  # noqa: E402

SUPPORT_DESK = """flowchart LR
    s_CustomerMessage["<b>CustomerMessage</b><br>text: str"]
    s_Triage["<b>Triage</b><br>topic: Literal['billing', 'technical', 'other']<br>search_terms: list[str]"]
    s_ArticleQuery["<b>ArticleQuery</b><br>search_terms: list[str]<br>limit: int = 3"]
    s_Articles["<b>Articles</b><br>articles: list[Article]"]
    s_ReplyInput["<b>ReplyInput</b><br>text: str<br>articles: list[Article]"]
    s_Reply["<b>Reply</b><br>text: str<br>cited_titles: list[str] = list()"]
    s_Article["<b>Article</b><br>title: str<br>body: str"]
    c_triage(["<b>triage</b><br><i>AtomicAgent</i>"])
    c_article_lookup[["<b>article lookup</b><br><i>ArticleLookup</i>"]]
    c_reply(["<b>reply</b><br><i>AtomicAgent</i>"])
    s_CustomerMessage --> c_triage --> s_Triage
    s_ArticleQuery --> c_article_lookup --> s_Articles
    s_ReplyInput --> c_reply --> s_Reply
    s_Articles ---|"articles"| s_Article
    s_ReplyInput ---|"articles"| s_Article
    s_Triage -.->|"search_terms"| s_ArticleQuery
    s_Articles -.->|"articles"| s_ReplyInput
"""


class Question(BaseIOSchema):
    """A question."""

    text: str


class Answer(BaseIOSchema):
    """An answer."""

    text: str
    confidence: float = 0.5


class Summary(BaseIOSchema):
    """A summary."""

    summary: str


class Echo(BaseTool[Answer, Summary]):
    """Turns an answer into a summary."""

    def run(self, params: Answer) -> Summary:
        return Summary(summary=params.text)


@pytest.fixture
def agent() -> AtomicAgent[Question, Answer]:
    client = instructor.from_openai(openai.OpenAI(api_key="test"))
    return AtomicAgent[Question, Answer](AgentConfig(client=client, model="test-model"))


def test_support_desk_diagram():
    assert support_desk_diagram() == SUPPORT_DESK


def test_the_readme_shows_the_current_diagram():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert f"```mermaid\n{SUPPORT_DESK}```" in readme


def test_article_lookup_returns_the_best_matches_first():
    found = ArticleLookup().run(ArticleQuery(search_terms=["export", "error 500"], limit=2))

    assert [article.title for article in found.articles] == ["Export errors"]


def test_a_schema_two_components_share_is_one_node(agent):
    diagram = draw({"answer": agent, "summarize": Echo()})

    assert diagram.count('s_Answer["') == 1
    assert "s_Question --> c_answer --> s_Answer" in diagram
    assert "s_Answer --> c_summarize --> s_Summary" in diagram


def test_a_link_between_the_same_schema_draws_nothing_more(agent):
    assert draw({"answer": agent, "summarize": Echo()}, [Link("answer", "summarize")]).count("-.->") == 0


def test_an_unlabelled_link_shows_the_shared_fields(agent):
    diagram = draw({"ask": agent, "ask again": agent}, [Link("ask", "ask again")])

    assert '    s_Answer -.->|"text"| s_Question' in diagram


def test_steps_join_the_flow_through_their_schemas(agent):
    components = {"ask": agent, "summarize": Step(Summary, Summary), "check": Step(Answer, Summary)}

    diagram = draw(components, [Link("ask", "check"), Link("check", "summarize")])

    assert "s_Answer --> c_check --> s_Summary" in diagram
    assert 'c_check("<b>check</b><br><i>Step</i>")' in diagram
    assert diagram.count("-.->") == 0


def test_an_unlabelled_link_without_shared_fields_has_no_label(agent):
    diagram = draw({"ask": agent, "summarize": Step(Summary, Summary)}, [Link("ask", "summarize")])

    assert "    s_Answer -.-> s_Summary" in diagram


def test_an_explicit_label_is_escaped(agent):
    diagram = draw({"ask": agent, "summarize": Step(Summary, Summary)}, [Link("ask", "summarize", 'text -> "summary"')])

    assert 's_Answer -.->|"text -#gt; #quot;summary#quot;"| s_Summary' in diagram


def test_a_link_to_an_unknown_component_is_refused(agent):
    with pytest.raises(ValueError, match="'search', which is not one of the components: ask"):
        draw({"ask": agent}, [Link("ask", "search")])


def test_something_without_schemas_is_refused():
    with pytest.raises(TypeError, match="'helper' has no input_schema and output_schema"):
        draw({"helper": print})


def test_an_unknown_direction_is_refused(agent):
    with pytest.raises(ValueError, match="direction must be one of"):
        draw({"ask": agent}, direction="sideways")


def test_the_direction_is_the_first_line(agent):
    assert draw({"ask": agent}, direction="TB").startswith("flowchart TB\n")


class Node(BaseModel):
    name: str
    children: list["Node"] = Field(default_factory=list)


class Tree(BaseIOSchema):
    """A tree and an optional second one."""

    root: Node
    spare: Optional[Node] = None
    nodes_by_name: dict[str, Node] = {}


def test_nested_models_are_drawn_once_and_a_cycle_ends():
    diagram = draw({"walk": Step(Tree, Tree)})

    assert diagram.count('s_Node["') == 1
    assert 's_Tree ---|"root"| s_Node' in diagram
    assert 's_Tree ---|"spare"| s_Node' in diagram
    assert 's_Tree ---|"nodes_by_name"| s_Node' in diagram
    assert 's_Node ---|"children"| s_Node' in diagram


def test_nested_models_can_be_left_out():
    diagram = draw({"walk": Step(Tree, Tree)}, nested=False)

    assert "s_Node" not in diagram
    assert "root: Node" in diagram


class Odd(BaseIOSchema):
    """Labels with characters Mermaid would otherwise read as syntax."""

    mode: Literal['say "hi"', "<b>", "#1"] = "#1"
    note: str = "x" * 40


def test_labels_and_ids_cannot_break_the_syntax():
    diagram = draw({"end": Step(Odd, Odd), 'a "b"': Step(Odd, Odd), "a-b": Step(Odd, Odd)})

    assert "mode: Literal['say #quot;hi#quot;', '#lt;b#gt;', '#35;1'] = '#35;1'" in diagram
    assert "note: str = 'xxxxxxxxxxxxxxxxxxxx..." in diagram
    assert 'c_end("<b>end</b>' in diagram
    assert 'c_a__b_("<b>a #quot;b#quot;</b>' in diagram
    assert 'c_a_b("<b>a-b</b>' in diagram


def test_a_label_stays_on_one_line_of_the_diagram():
    diagram = draw(
        {"two\nlines": Step(Odd, Odd), "ask": Step(Tree, Odd)}, [Link("two\nlines", "ask", "first\nsecond | third")]
    )

    assert 'c_two_lines("<b>two lines</b>' in diagram
    assert 's_Odd -.->|"first second | third"| s_Tree' in diagram


def test_two_schemas_with_the_same_name_get_their_own_node():
    first = type("Result", (BaseIOSchema,), {"__doc__": "First.", "__annotations__": {"a": int}})
    second = type("Result", (BaseIOSchema,), {"__doc__": "Second.", "__annotations__": {"b": int}})

    diagram = draw({"one": Step(first, second)})

    assert 's_Result["<b>Result</b><br>a: int"]' in diagram
    assert 's_Result_2["<b>Result</b><br>b: int"]' in diagram
    assert "s_Result --> c_one --> s_Result_2" in diagram


@pytest.mark.parametrize(
    "annotation, expected",
    [
        (str, "str"),
        (Optional[int], "int | None"),
        (int | None, "int | None"),
        (list[dict[str, float]], "list[dict[str, float]]"),
        (tuple[int, ...], "tuple[int, ...]"),
        (Literal["a", 1], "Literal['a', 1]"),
        (list[Question], "list[Question]"),
    ],
)
def test_type_name(annotation, expected):
    assert type_name(annotation) == expected
