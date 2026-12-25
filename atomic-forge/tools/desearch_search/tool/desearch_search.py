import os

import requests
from pydantic import BaseModel, Field, SecretStr, ValidationError

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


################
# Input schema #
################
class DesearchSearchToolInputSchema(BaseIOSchema):
    """Search the web with Desearch. Use the same query and next_start to continue a search."""

    query: str = Field(..., pattern=r"\S", description="A web search query containing at least one non-whitespace character.")
    start: int = Field(0, ge=0, le=100, strict=True, description="Number of results to skip, from 0 to 100.")


##################
# Output schemas #
##################
class DesearchSearchResult(BaseModel):
    """A single web search result."""

    title: str = Field(..., description="Title of the result.")
    link: str = Field(..., description="URL of the result.")
    snippet: str = Field(..., description="Short excerpt, or an empty string if unavailable.")


class DesearchSearchToolOutputSchema(BaseIOSchema):
    """A page of web search results and the next offset to try."""

    results: list[DesearchSearchResult] = Field(..., description="Search results in the order returned by Desearch.")
    next_start: int | None = Field(
        ..., description="Next offset to try, or null if the page is empty or the next offset would exceed 100."
    )


class _WebSearchResponse(BaseModel):
    data: list[DesearchSearchResult]


#################
# Configuration #
#################
class DesearchSearchToolConfig(BaseToolConfig):
    """Set an API key explicitly or let the tool read DESEARCH_API_KEY."""

    api_key: SecretStr | None = Field(
        None, description="Desearch API key. Defaults to the DESEARCH_API_KEY environment variable."
    )


##############
# Tool logic #
##############
class DesearchSearchTool(BaseTool[DesearchSearchToolInputSchema, DesearchSearchToolOutputSchema]):
    """Fetch one page of Desearch web results per call."""

    def __init__(self, config: DesearchSearchToolConfig | None = None) -> None:
        config = config if config is not None else DesearchSearchToolConfig()
        super().__init__(config)
        self._api_key = config.api_key if config.api_key is not None else SecretStr(os.getenv("DESEARCH_API_KEY", ""))

    def run(self, params: DesearchSearchToolInputSchema) -> DesearchSearchToolOutputSchema:
        """Fetch a page at the requested offset and calculate the next offset to try."""
        api_key = self._api_key.get_secret_value()
        if not api_key.strip():
            raise ValueError("Set DESEARCH_API_KEY or configure an API key before running Desearch web search.")

        try:
            response = requests.get(
                "https://api.desearch.ai/web",
                params={"query": params.query, "start": params.start},
                headers={"Authorization": api_key},
                timeout=30,
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Desearch web search request failed or timed out.") from None

        if response.status_code != 200:
            raise RuntimeError(f"Desearch web search returned HTTP {response.status_code}.")

        try:
            results = _WebSearchResponse.model_validate_json(response.content).data
        except ValidationError:
            raise RuntimeError("Desearch web search returned an invalid response.") from None

        next_start = params.start + len(results)
        return DesearchSearchToolOutputSchema(
            results=results,
            next_start=next_start if results and next_start <= 100 else None,
        )


#################
# Example usage #
#################
if __name__ == "__main__":
    tool = DesearchSearchTool()
    print(tool.run(DesearchSearchToolInputSchema(query="Python dataclasses")))
