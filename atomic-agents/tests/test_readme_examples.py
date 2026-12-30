"""Run the Python in README.md from top to bottom, the way somebody pastes it into one file."""

import json
from pathlib import Path
from typing import Any

import httpx
from markdown_it import MarkdownIt
import openai

README = Path(__file__).resolve().parents[2] / "README.md"


def python_blocks(document: Path) -> list[str]:
    """Return each Python block, padded so an error names the line in the document itself."""
    tokens = MarkdownIt().parse(document.read_text(encoding="utf-8"))
    return ["\n" * (token.map[0] + 1) + token.content for token in tokens if token.type == "fence" and token.info == "python"]


def value_that_fits(schema: dict[str, Any]) -> Any:
    match schema["type"]:
        case "string":
            return "text"
        case "integer":
            return 1
        case "array":
            return [value_that_fits(schema["items"])]
        case "object":
            return {name: value_that_fits(field) for name, field in schema["properties"].items()}
        case other:
            raise NotImplementedError(f"No example value for JSON schema type {other!r}")


def answer_in_the_requested_schema(request: httpx.Request) -> httpx.Response:
    function = json.loads(request.content)["tools"][0]["function"]
    call = {"name": function["name"], "arguments": json.dumps(value_that_fits(function["parameters"]))}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call-1", "type": "function", "function": call}],
    }
    completion = {"id": "completion", "object": "chat.completion", "created": 0, "model": "m"}
    completion["choices"] = [{"index": 0, "message": message, "finish_reason": "tool_calls"}]
    return httpx.Response(200, json=completion)


class OfflineOpenAI(openai.OpenAI):
    def __init__(self):
        transport = httpx.MockTransport(answer_in_the_requested_schema)
        super().__init__(api_key="not-used", http_client=httpx.Client(transport=transport))


def test_every_python_example_in_the_readme_runs(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", OfflineOpenAI)
    blocks = python_blocks(README)
    assert blocks

    pasted_file = {"__name__": "__main__"}
    for block in blocks:
        exec(compile(block, str(README), "exec"), pasted_file)
