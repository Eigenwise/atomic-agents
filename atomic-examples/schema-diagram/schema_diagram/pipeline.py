"""A small support desk: an agent reads the message, a tool looks up help articles, and an agent writes the reply."""

from typing import Literal

import instructor
from pydantic import Field

from atomic_agents import AgentConfig, AtomicAgent, BaseIOSchema, BaseTool
from atomic_agents.context import SystemPromptGenerator

MODEL = "gpt-5.6-terra"


class CustomerMessage(BaseIOSchema):
    """A message from a customer."""

    text: str = Field(..., description="What the customer wrote")


class Triage(BaseIOSchema):
    """What the message is about and what to look up for it."""

    topic: Literal["billing", "technical", "other"] = Field(..., description="The team that should answer")
    search_terms: list[str] = Field(..., description="Words to look up in the help articles")


class ArticleQuery(BaseIOSchema):
    """Words to look up in the help articles."""

    search_terms: list[str] = Field(..., description="An article matches when its title or body has one of these")
    limit: int = Field(3, description="How many articles to return at most")


class Article(BaseIOSchema):
    """A help article."""

    title: str = Field(..., description="The title of the article")
    body: str = Field(..., description="The text of the article")


class Articles(BaseIOSchema):
    """The help articles that matched, best first."""

    articles: list[Article] = Field(..., description="The matching articles")


class ReplyInput(BaseIOSchema):
    """The customer's message and the articles that can help answer it."""

    text: str = Field(..., description="What the customer wrote")
    articles: list[Article] = Field(..., description="Help articles about the message")


class Reply(BaseIOSchema):
    """The answer to the customer."""

    text: str = Field(..., description="The reply, in at most three sentences")
    cited_titles: list[str] = Field(default_factory=list, description="Titles of the articles the reply used")


ARTICLES = [
    Article(title="Refunds", body="A double charge is refunded within five working days."),
    Article(title="Changing your card", body="A new card is used from the next invoice on."),
    Article(title="Export errors", body="Error 500 on export means the report is too large. Export one month at a time."),
]


class ArticleLookup(BaseTool[ArticleQuery, Articles]):
    """Finds help articles whose title or body contains one of the search terms."""

    def run(self, params: ArticleQuery) -> Articles:
        terms = [term.lower() for term in params.search_terms]

        def hits(article: Article) -> int:
            text = f"{article.title} {article.body}".lower()
            return sum(term in text for term in terms)

        matches = sorted((article for article in ARTICLES if hits(article)), key=hits, reverse=True)
        return Articles(articles=matches[: params.limit])


def build_components(client: instructor.Instructor) -> dict:
    """The support desk's agents and tool, by the names the diagram shows."""
    return {
        "triage": AtomicAgent[CustomerMessage, Triage](
            _config(client, "You sort support messages and pick the words to look up in the help articles.")
        ),
        "article lookup": ArticleLookup(),
        "reply": AtomicAgent[ReplyInput, Reply](
            _config(client, "You answer customers in at most three sentences, using only the help articles you get.")
        ),
    }


def _config(client: instructor.Instructor, background: str) -> AgentConfig:
    return AgentConfig(
        client=client,
        model=MODEL,
        system_prompt_generator=SystemPromptGenerator(background=[background]),
        model_api_parameters={"reasoning_effort": "none"},
    )
