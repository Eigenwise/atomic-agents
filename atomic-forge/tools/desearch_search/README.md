# Desearch Search Tool

This Atomic Forge tool uses [Desearch's web search endpoint](https://api.desearch.ai/openapi.json)
to return result titles, links, and snippets. It accepts a result offset so an agent can
resume a search where it left off.

## Setup

From this directory, install the runtime dependencies in a Python 3.12+ virtual environment
and set your Desearch API key.

```sh
python -m pip install -r requirements.txt
export DESEARCH_API_KEY='<DESEARCH_API_KEY>'
```

Replace the placeholder with your key. You can also pass a key through
`DesearchSearchToolConfig(api_key=SecretStr(...))`.

## Usage

```python
from tool.desearch_search import DesearchSearchTool, DesearchSearchToolInputSchema

tool = DesearchSearchTool()
query = "Python dataclasses"
page = tool.run(DesearchSearchToolInputSchema(query=query))
for result in page.results:
    print(result.title, result.link)

if page.next_start is not None:
    next_page = tool.run(DesearchSearchToolInputSchema(query=query, start=page.next_start))
    print(next_page)
```

Each call fetches one page of up to 20 results. `start` defaults to 0 and accepts any integer
from 0 to 100. A short page can still have more results. `next_start` is the current offset
plus the number of results returned. It is `None` when the response has no results or the
next offset would exceed 100. A request at an otherwise valid next offset can return no
results.

The tool raises `ValueError` if the key is missing and `RuntimeError` for HTTP errors,
network failures, and invalid responses. HTTP error messages include the status code.

## Tests

Run the mocked tests from this directory in the Atomic Agents checkout.

```sh
uv run pytest tests/test_desearch_search.py
```
