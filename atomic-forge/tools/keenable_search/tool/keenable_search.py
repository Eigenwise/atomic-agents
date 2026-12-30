import asyncio
import contextvars
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal, Optional, Union

import aiohttp
from pydantic import Field

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


logger = logging.getLogger(__name__)


################
# INPUT SCHEMA #
################
class KeenableSearchToolInputSchema(BaseIOSchema):
    """
    Search the web through the Keenable API and return ranked results with titles, URLs, and snippets.
    Works with an optional KEENABLE_API_KEY or without a key via the public endpoint
    (the keyless endpoint is rate limited per IP).
    """

    queries: List[str] = Field(..., description="Search queries to run.")
    max_results_per_query: int = Field(default=10, ge=1, le=20, description="Maximum results per query.")
    site: Optional[str] = Field(
        default=None,
        description="Optional domain filter to restrict results to a specific site (e.g., 'docs.python.org').",
    )
    published_after: Optional[str] = Field(
        default=None,
        description="Optional lower bound on publish time (YYYY-MM-DD, ISO 8601, or relative offset such as '7d').",
    )


####################
# OUTPUT SCHEMA(S) #
####################
class KeenableSearchResultItem(BaseIOSchema):
    """A single Keenable search result."""

    query: str = Field(..., description="The query that produced this result.")
    title: str = Field(..., description="Title of the result.")
    url: str = Field(..., description="URL of the result.")
    snippet: Optional[str] = Field(None, description="Snippet text from the search result.")


class KeenableSearchFailure(BaseIOSchema):
    """A query that failed while other queries returned results."""

    query: str = Field(..., description="The query that failed.")
    error: str = Field(..., description="Why the query failed, including the HTTP status when available.")


class KeenableSearchToolOutputSchema(BaseIOSchema):
    """Output of the Keenable search tool."""

    results: List[KeenableSearchResultItem] = Field(..., description="Matching results across all queries.")
    failures: List[KeenableSearchFailure] = Field(
        default_factory=list, description="Queries that failed while others returned results, with the reason."
    )


#################
# CONFIGURATION #
#################
class KeenableSearchToolConfig(BaseToolConfig):
    """Configuration for the KeenableSearchTool."""

    api_key: str = Field(
        default="",
        description=(
            "Keenable API key. Falls back to the KEENABLE_API_KEY environment variable. "
            "When omitted, the tool calls Keenable's keyless /v1/search/public endpoint, "
            "which is rate limited per IP."
        ),
    )
    base_url: str = Field(default="https://api.keenable.ai/v1", description="Keenable API base URL.")
    app_title: str = Field(
        default="atomic-agents-keenable-tool",
        description="Application identifier sent in the X-Keenable-Title header on keyless requests.",
    )
    mode: Literal["pro", "realtime"] = Field(default="pro", description="Keenable search mode ('pro' or 'realtime').")
    user_agent: str = Field(
        default="atomic-agents-keenable-tool/1.0 (+https://github.com/eigenwise/atomic-agents)",
        description="User agent for HTTP requests.",
    )
    timeout: float = Field(default=30.0, ge=1.0, le=300.0, description="HTTP request timeout in seconds.")


#####################
# MAIN TOOL & LOGIC #
#####################
class KeenableSearchTool(BaseTool[KeenableSearchToolInputSchema, KeenableSearchToolOutputSchema]):
    """
    Tool for searching the web via the Keenable API.

    Uses POST /v1/search when an API key is configured, or falls back to Keenable's keyless
    POST /v1/search/public endpoint (rate limited per IP) when no key is set.
    """

    def __init__(self, config: KeenableSearchToolConfig = KeenableSearchToolConfig()):
        super().__init__(config)
        self.api_key = config.api_key or os.getenv("KEENABLE_API_KEY", "")
        self.base_url = config.base_url.rstrip("/")
        self.app_title = config.app_title
        self.mode = config.mode
        self.user_agent = config.user_agent
        self.timeout = config.timeout

    @property
    def _endpoint(self) -> str:
        return f"{self.base_url}/search" if self.api_key else f"{self.base_url}/search/public"

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        else:
            headers["X-Keenable-Title"] = self.app_title
        return headers

    @staticmethod
    def _to_item(hit: dict, query: str) -> KeenableSearchResultItem:
        return KeenableSearchResultItem(
            query=query,
            title=hit["title"],
            url=hit["url"],
            snippet=hit.get("snippet") or None,
        )

    @staticmethod
    async def _post(session: aiohttp.ClientSession, url: str, payload: dict, what: str) -> dict:
        async with session.post(url, json=payload, allow_redirects=False) as resp:
            if resp.status != 200:
                detail = (await resp.text())[:200]
                raise Exception(f"Keenable {what}: {resp.status} {resp.reason} {detail}".rstrip())
            return await resp.json()

    def _redact_failure(self, detail: str) -> str:
        return detail.replace(self.api_key, "[redacted]") if self.api_key else detail

    async def _fetch(
        self,
        session: aiohttp.ClientSession,
        query: str,
        params: KeenableSearchToolInputSchema,
    ) -> List[KeenableSearchResultItem]:
        payload: dict = {
            "query": query,
            "max_results": params.max_results_per_query,
            "mode": self.mode,
        }
        if params.site:
            payload["site"] = params.site
        if params.published_after:
            payload["published_after"] = params.published_after

        data = await self._post(session, self._endpoint, payload, f"search failed for '{query}'")
        hits = data.get("results") or []
        return [self._to_item(hit, query) for hit in hits if hit.get("title") and hit.get("url")][
            : params.max_results_per_query
        ]

    async def _query_outcome(
        self, session: aiohttp.ClientSession, query: str, params: KeenableSearchToolInputSchema
    ) -> Union[List[KeenableSearchResultItem], KeenableSearchFailure]:
        try:
            return await self._fetch(session, query, params)
        except Exception as error:
            detail = self._redact_failure(f"Keenable query '{query}' failed: {error}")
            return KeenableSearchFailure(query=query, error=detail)

    async def run_async(self, params: KeenableSearchToolInputSchema) -> KeenableSearchToolOutputSchema:
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(headers=self._headers(), timeout=timeout) as session:
            tasks = [self._query_outcome(session, q, params) for q in params.queries]
            grouped = await asyncio.gather(*tasks, return_exceptions=True)

        results: List[KeenableSearchResultItem] = []
        failures: List[KeenableSearchFailure] = []
        for group in grouped:
            if isinstance(group, KeenableSearchFailure):
                failures.append(group)
                logger.warning("%s", group.error)
                continue
            if isinstance(group, BaseException):
                raise group
            results.extend(group)

        if failures and not results:
            raise RuntimeError(failures[0].error)
        return KeenableSearchToolOutputSchema(results=results, failures=failures)

    def run(self, params: KeenableSearchToolInputSchema) -> KeenableSearchToolOutputSchema:
        with ThreadPoolExecutor() as executor:
            return executor.submit(contextvars.copy_context().run, asyncio.run, self.run_async(params)).result()


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from dotenv import load_dotenv
    from rich.console import Console

    load_dotenv()
    console = Console()
    tool = KeenableSearchTool(config=KeenableSearchToolConfig(api_key=os.getenv("KEENABLE_API_KEY", "")))

    output = tool.run(
        KeenableSearchToolInputSchema(
            queries=["atomic agents framework"],
            max_results_per_query=3,
        )
    )
    for item in output.results:
        console.print(f"[bold]{item.title}[/bold]")
        console.print(item.url)
        if item.snippet:
            console.print(item.snippet[:200])
        console.print()
