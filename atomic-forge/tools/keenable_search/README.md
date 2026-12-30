# Keenable Search Tool

Atomic Forge tool for semantic web search via the [Keenable API](https://docs.keenable.ai/api-reference/search).

Works with an API key (`KEENABLE_API_KEY`) or without a key via Keenable's keyless public endpoint. Note that the keyless endpoint is rate limited per IP address (see [Keenable rate limits](https://docs.keenable.ai/rate-limits) and [Data and privacy](https://docs.keenable.ai/data-privacy)).

## Installation

1. Use the Atomic Assembler CLI: run `atomic` and pick `keenable_search`.
2. Or copy this folder into your project and install dependencies from `requirements.txt`.

## Configuration

`KeenableSearchToolConfig` options:

- `api_key` (str): Keenable API key (falls back to `KEENABLE_API_KEY`). Leave empty to use the keyless `/v1/search/public` endpoint (rate limited per IP).
- `base_url` (str): API base URL (default `https://api.keenable.ai/v1`).
- `app_title` (str): Application identifier sent in `X-Keenable-Title` for keyless requests (default `atomic-agents-keenable-tool`).
- `mode` (str): Search mode, `"pro"` (default) or `"realtime"`.
- `timeout` (float): HTTP timeout in seconds (default 30).

## Input & Output Structure

### Input Schema
- `queries` (list[str]): search queries to run.
- `max_results_per_query` (int): 1–20 (default 10).
- `site` (str, optional): restrict results to a specific domain (e.g., `docs.python.org`).
- `published_after` (str, optional): lower bound on publish time (YYYY-MM-DD, ISO 8601, or relative offset like `7d`).

### Output Schema
A list of `KeenableSearchResultItem` items, each with `query`, `title`, `url`, and optional `snippet`.

`failures` lists unsuccessful queries and their error messages when other queries returned results. If at least one query failed and none returned results, the tool raises `RuntimeError` with the first failure. Configured API keys are redacted from error messages before logging or raising.

## Usage

```python
from tool.keenable_search import KeenableSearchTool, KeenableSearchToolConfig, KeenableSearchToolInputSchema

# Keyless (rate limited per IP) or keyed via KEENABLE_API_KEY
tool = KeenableSearchTool(config=KeenableSearchToolConfig())

output = tool.run(KeenableSearchToolInputSchema(
    queries=["retrieval augmented generation"],
    max_results_per_query=3,
))

for item in output.results:
    print(item.title, "-", item.url)
    if item.snippet:
        print(item.snippet[:200])
```

## Contributing
PRs welcome. See the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project.
