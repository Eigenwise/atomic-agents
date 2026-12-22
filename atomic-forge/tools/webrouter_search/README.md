# WebRouter Search Tool

## Overview
Searches the web through [WebRouter](https://github.com/Nimbleway/webrouter), an open source (Apache-2.0) search router, and returns each result's title, URL, snippet, and publish date when known. It needs no API key: WebRouter sends each query to its keyless search backends and moves to the next one when a backend fails or returns nothing. Useful for local agents and quick prototypes that should search the web without signing up for a search API.

## Prerequisites and Dependencies
- Python 3.12 or later
- `atomic-agents`
- `pydantic`
- `webrouter` (`>=0.19,<0.20`)

No API key is needed.

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `webrouter_search`.
2. Or copy the `tool/` folder directly into your project and install `webrouter`.

## Configuration
- `timeout` (float): deadline in seconds for each query, fallbacks between backends included (default 30).
- `max_snippet_chars` (int): truncate each snippet to this many characters (default 1000, `0` keeps it whole). Some backends return a whole page as the snippet.

The tool builds its router with `use_environment=False`, so WebRouter reads no API keys from the environment or from `.env` files. Search API keys you have exported for other tools are not used or sent, and nothing is billed to an account.

## Input & Output Structure

### Input Schema
- `queries` (list[str], at least one): search queries to run. Blank and duplicate queries are dropped.
- `max_results_per_query` (int): 1-20 (default 5).

### Output Schema
- `results`: a list of `WebRouterSearchResultItem` items, each with `query`, `title`, `url`, and optional `snippet` and `published_date`. Results without an http(s) URL are skipped; an empty title falls back to the URL.
- `failures`: queries that failed while others returned results, each with `query` and `error`. They are also logged as warnings.

## Usage
If no query returns results and at least one failed, `run` raises the first error instead of returning an empty list.

```python
from tool.webrouter_search import WebRouterSearchTool, WebRouterSearchToolInputSchema

tool = WebRouterSearchTool()

output = tool.run(WebRouterSearchToolInputSchema(
    queries=["retrieval augmented generation"],
    max_results_per_query=3,
))

for item in output.results:
    print(item.title, "-", item.url)
    print(item.snippet)
```

## Privacy
Queries are sent to WebRouter's keyless search backends, starting with Nimble; if one fails, the next one receives the query. See the [WebRouter README](https://github.com/Nimbleway/webrouter) for the current order.

## Contributing
PRs welcome. See the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project.
