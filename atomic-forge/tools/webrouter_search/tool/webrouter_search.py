import asyncio
import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Union

from pydantic import Field

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


logger = logging.getLogger(__name__)


################
# INPUT SCHEMA #
################
class WebRouterSearchToolInputSchema(BaseIOSchema):
    """
    Search the web through WebRouter's keyless search backends.
    Use this to find current information on a topic. No API key is needed.
    """

    queries: List[str] = Field(..., min_length=1, description="Search queries to run.")
    max_results_per_query: int = Field(default=5, ge=1, le=20, description="Maximum results per query.")


####################
# OUTPUT SCHEMA(S) #
####################
class WebRouterSearchResultItem(BaseIOSchema):
    """A single WebRouter search result."""

    query: str = Field(..., description="The query that produced this result.")
    title: str = Field(..., description="Title of the result.")
    url: str = Field(..., description="URL of the result.")
    snippet: Optional[str] = Field(None, description="Snippet text for the result.")
    published_date: Optional[str] = Field(None, description="Publish date, when the backend reports one.")


class WebRouterSearchFailure(BaseIOSchema):
    """A query that failed while other queries returned results."""

    query: str = Field(..., description="The query that failed.")
    error: str = Field(..., description="Why the query failed.")


class WebRouterSearchToolOutputSchema(BaseIOSchema):
    """Output of the WebRouter search tool."""

    results: List[WebRouterSearchResultItem] = Field(..., description="Matching results across all queries.")
    failures: List[WebRouterSearchFailure] = Field(
        default_factory=list, description="Queries that failed while others returned results, with the reason."
    )


#################
# CONFIGURATION #
#################
class WebRouterSearchToolConfig(BaseToolConfig):
    """Configuration for the WebRouterSearchTool."""

    timeout: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="Deadline in seconds for each query, fallbacks between backends included.",
    )
    max_snippet_chars: int = Field(
        default=1000, ge=0, description="Truncate each snippet to this many characters (0 keeps it whole)."
    )


#####################
# MAIN TOOL & LOGIC #
#####################
class WebRouterSearchTool(BaseTool[WebRouterSearchToolInputSchema, WebRouterSearchToolOutputSchema]):
    """Tool for keyless web search through WebRouter (https://github.com/Nimbleway/webrouter).

    The router is built with ``use_environment=False``: it reads no API keys from the
    environment or from .env files, so every search goes to the keyless backends and
    nothing is billed to an account.
    """

    def __init__(self, config: WebRouterSearchToolConfig = WebRouterSearchToolConfig()):
        super().__init__(config)
        self.timeout = config.timeout
        self.max_snippet_chars = config.max_snippet_chars

    @staticmethod
    def _make_router():
        from web_router import AsyncWebRouter

        return AsyncWebRouter(use_environment=False)

    def _snippet(self, text: Optional[str]) -> Optional[str]:
        text = (text or "").strip()
        if not text:
            return None
        if self.max_snippet_chars and len(text) > self.max_snippet_chars:
            return text[: self.max_snippet_chars]
        return text

    def _to_items(self, response, query: str, max_results: int) -> List[WebRouterSearchResultItem]:
        items: List[WebRouterSearchResultItem] = []
        for result in response.results:
            url = str(result.url or "").strip()
            if not url.lower().startswith(("http://", "https://")):
                continue
            title = str(result.title or "").strip() or url
            published = result.published_date
            items.append(
                WebRouterSearchResultItem(
                    query=query,
                    title=title,
                    url=url,
                    snippet=self._snippet(result.description or result.content),
                    published_date=str(published) if published else None,
                )
            )
            if len(items) >= max_results:
                break
        return items

    async def _query_outcome(
        self, router, query: str, max_results: int
    ) -> Union[List[WebRouterSearchResultItem], WebRouterSearchFailure]:
        try:
            response = await router.search(
                query,
                max_results=max_results,
                timeout=self.timeout,
                data_apis=False,
            )
        except Exception as error:
            return WebRouterSearchFailure(query=query, error=f"WebRouter query '{query}' failed: {error}")
        return self._to_items(response, query, max_results)

    async def run_async(self, params: WebRouterSearchToolInputSchema) -> WebRouterSearchToolOutputSchema:
        queries = list(dict.fromkeys(q.strip() for q in params.queries if q.strip()))
        if not queries:
            raise ValueError("At least one non-empty query is required.")

        async with self._make_router() as router:
            grouped = await asyncio.gather(*(self._query_outcome(router, q, params.max_results_per_query) for q in queries))

        results: List[WebRouterSearchResultItem] = []
        failures: List[WebRouterSearchFailure] = []
        for group in grouped:
            if isinstance(group, WebRouterSearchFailure):
                failures.append(group)
                logger.warning("%s", group.error)
                continue
            results.extend(group)

        if failures and not results:
            raise RuntimeError(failures[0].error)
        return WebRouterSearchToolOutputSchema(results=results, failures=failures)

    def run(self, params: WebRouterSearchToolInputSchema) -> WebRouterSearchToolOutputSchema:
        with ThreadPoolExecutor() as executor:
            return executor.submit(contextvars.copy_context().run, asyncio.run, self.run_async(params)).result()


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console

    console = Console()
    tool = WebRouterSearchTool()

    output = tool.run(WebRouterSearchToolInputSchema(queries=["atomic agents framework"], max_results_per_query=3))
    for item in output.results:
        console.print(f"[bold]{item.title}[/bold]")
        console.print(item.url)
        if item.snippet:
            console.print(item.snippet[:200])
        console.print()
