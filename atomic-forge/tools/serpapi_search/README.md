# SerpApi Search Tool

## Overview
Searches Google Maps, Google Shopping or Google Jobs through [SerpApi](https://serpapi.com) and returns structured results: places with address, rating, phone, website, opening hours and coordinates; products with price, seller, rating and link; job postings with company, location, where they were posted, posting date and apply links. Requires a SerpApi API key.

## Prerequisites and Dependencies
- Python 3.12 or later
- `atomic-agents`
- `pydantic`
- `aiohttp`
- A SerpApi API key from [serpapi.com/atomic-agents](https://serpapi.com/atomic-agents), set as `SERPAPI_API_KEY` or passed in the config

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `Serpapi Search`.
2. Or copy the `tool/` folder directly into your project.

## Configuration
- `api_key` (`SecretStr`, a plain string is accepted): SerpApi API key. Falls back to the `SERPAPI_API_KEY` environment variable when empty. SerpApi takes the key as a query parameter, so it is part of the request URL; raised errors, log messages and `failures` redact the configured key (when it is at least 8 characters), any `api_key=` parameter and anything in SerpApi's key format (64 hex characters). In tracebacks that capture local variables, the key does not appear in the tool's own state or in anything derived from a response; the inputs you pass in, such as a query, appear there as given, the same as in your own code's frames.
- `base_url` (str): API base URL (default `https://serpapi.com`).
- `hl` (str): language code for the results (default `en`).
- `gl` (str, optional): country code for the search, e.g. `us` or `de`. It overrides the country of a `location`, so leave it unset to let the location decide. Without either, `us` is used.
- `maps_zoom` (int): map zoom used with a `location` on Google Maps, 3 (continent) to 21 (street). Default 14.
- `max_description_chars` (int, optional): truncate each job description to this many characters. No limit when unset.
- `timeout` (float): HTTP timeout in seconds (default 30).

## Input & Output Structure

### Input Schema
- `queries` (list[str], at least one): search queries to run, up to 400 characters each. Surrounding whitespace is stripped, blank queries are rejected, and duplicates are sent once. Up to 5 are sent at once; the rest wait their turn without using up their timeout.
- `engine` (str): `google_maps`, `google_shopping` or `google_jobs`.
- `location` (str, optional): where to search from, e.g. `Austin, Texas, United States`. Up to 200 characters.
- `max_results_per_query` (int): 1-20 (default 10). Results come from the first results page; for Google Jobs, SerpApi usually returns up to 10.

### Output Schema
Only the list for the requested engine is filled.
- `places` (`google_maps`): a query that names one specific place returns just that place. Each has `query`, `title`, and optional `address`, `type`, `rating`, `reviews`, `phone`, `website`, `opening_hours` (by weekday), `latitude`, `longitude`, `place_id`.
- `products` (`google_shopping`): when the main product list is empty, the inline and categorized product lists are used together instead. Each has `query`, `title`, and optional `price` (as shown), `extracted_price` (a number), `old_price`, `seller`, `rating`, `reviews`, `delivery`, `link`.
- `jobs` (`google_jobs`): `query`, `title`, `work_from_home` (`true` only when the posting is marked as work from home), `apply_options` (each with `title` and `link`, empty when none are listed), and optional `company`, `location`, `via` (where it was posted), `link` (the posting on that site), `posted_at`, `schedule_type`, `salary`, `description`.
- `failures`: queries that failed while others returned results, each with `query` and `error` (the HTTP status and SerpApi's error message; for 429 the `Retry-After` value, in seconds or as an HTTP date). They are also logged as warnings.

Results without a title are skipped, and badly typed optional fields or links that are not valid http(s) URLs are left empty. Spaces, quotes, `<`, `>`, `\` and a `%` that doesn't start an escape are percent-encoded in links.

## Usage
A search Google has no results for returns an empty list. A response with no readable results, or with a search status other than `Success`, counts as a failed query. If no query returns results and at least one failed (for example a wrong API key, no searches left, or a malformed response), `run` raises the first error instead of returning an empty list. Redirects are not followed; they are reported as errors.

Each request includes `source=atomic-agents`, which tells SerpApi the search came from this tool.

With the Atomic Assembler the tool lands in a `serpapi_search/` folder, so import it from there (if you copied only `tool/`, import from `tool.serpapi_search` instead):

```python
from serpapi_search.tool.serpapi_search import SerpApiSearchTool, SerpApiSearchToolConfig, SerpApiSearchToolInputSchema

tool = SerpApiSearchTool(config=SerpApiSearchToolConfig(api_key="your-serpapi-api-key"))

output = tool.run(SerpApiSearchToolInputSchema(
    queries=["coffee"],
    engine="google_maps",
    location="Austin, Texas, United States",
    max_results_per_query=5,
))

for place in output.places:
    print(place.title, place.rating, place.address, place.website)
```

In async code, call `await tool.run_async(params)` instead. `run()` blocks the calling thread until the searches finish, so don't call it from inside a running event loop.

The engines are documented at [serpapi.com/google-maps-api](https://serpapi.com/google-maps-api), [serpapi.com/google-shopping-api](https://serpapi.com/google-shopping-api) and [serpapi.com/google-jobs-api](https://serpapi.com/google-jobs-api).

## Contributing
PRs welcome. See the main repo's [contributing guide](/docs/contributing.md).

## License
Same as the main Atomic Agents project.
