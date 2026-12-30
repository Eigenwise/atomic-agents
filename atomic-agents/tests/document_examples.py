"""Run the Python in a Markdown document against a model that answers offline."""

import json
from pathlib import Path
from typing import Any

import httpx
from markdown_it import MarkdownIt
import openai

REPOSITORY = Path(__file__).resolve().parents[2]


def python_blocks(document: Path, section: str | None = None) -> list[str]:
    """Return each Python block, padded so an error names the line in the document itself."""
    blocks = []
    current_section = None
    tokens = MarkdownIt().parse(document.read_text(encoding="utf-8"))
    for position, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            current_section = tokens[position + 1].content
        if token.type == "fence" and token.info == "python" and section in (None, current_section):
            blocks.append("\n" * (token.map[0] + 1) + token.content)
    return blocks


def run_as_one_file(blocks: list[str], document: Path) -> dict[str, Any]:
    pasted_file = {"__name__": "__main__"}
    for block in blocks:
        exec(compile(block, str(document), "exec"), pasted_file)
    return pasted_file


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
    body = json.loads(request.content)
    function = body["tools"][0]["function"]
    return tool_call_response(function["name"], value_that_fits(function["parameters"]), stream=body.get("stream", False))


def tool_call_response(name: str, arguments: dict[str, Any], stream: bool = False) -> httpx.Response:
    call = {"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    choice = {"index": 0, "delta" if stream else "message": message, "finish_reason": "tool_calls"}
    completion = {"id": "completion", "created": 0, "model": "m", "choices": [choice]}
    if stream:
        chunk = json.dumps(completion | {"object": "chat.completion.chunk"})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {chunk}\n\ndata: [DONE]\n\n")
    return httpx.Response(200, json=completion | {"object": "chat.completion"})


class OfflineOpenAI(openai.OpenAI):
    def __init__(self):
        transport = httpx.MockTransport(answer_in_the_requested_schema)
        super().__init__(api_key="not-used", http_client=httpx.Client(transport=transport))


class OfflineAsyncOpenAI(openai.AsyncOpenAI):
    answer = staticmethod(answer_in_the_requested_schema)

    def __init__(self, **_):
        transport = httpx.MockTransport(self.answer)
        super().__init__(api_key="not-used", http_client=httpx.AsyncClient(transport=transport))
