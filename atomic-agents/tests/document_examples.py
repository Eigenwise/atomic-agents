"""Run the Python in a Markdown document against a model that answers offline."""

import ast
import asyncio
from collections.abc import Iterator
import inspect
import json
from pathlib import Path
import re
from typing import Any

import httpx
from markdown_it import MarkdownIt
import openai

REPOSITORY = Path(__file__).resolve().parents[2]
NOT_RUN = re.compile(r"<!-- not run: (?P<reason>.+?) -->")


def python_blocks(document: Path, section: str | None = None) -> list[str]:
    """Return each Python block, padded so an error names the line in the document itself."""
    return [
        "\n" * (line - 1) + code for line, code, left_out_because in fenced_python(document, section) if not left_out_because
    ]


def blocks_left_out(document: Path) -> list[tuple[int, str]]:
    """The line and the reason of each block under a `<!-- not run: reason -->` comment."""
    return [(line, left_out_because) for line, _, left_out_because in fenced_python(document) if left_out_because]


def fenced_python(document: Path, section: str | None = None) -> Iterator[tuple[int, str, str | None]]:
    current_section = None
    tokens = MarkdownIt("commonmark", {"html": True}).parse(document.read_text(encoding="utf-8"))
    for position, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            current_section = tokens[position + 1].content
        if token.type == "fence" and token.info == "python" and section in (None, current_section):
            comment = NOT_RUN.match(tokens[position - 1].content) if position else None
            yield token.map[0] + 2, token.content, comment and comment["reason"]


def run_as_one_file(blocks: list[str], document: Path, namespace: dict[str, Any] | None = None) -> dict[str, Any]:
    pasted_file = {"__name__": "__main__"} if namespace is None else namespace
    for block in blocks:
        code = compile(block, str(document), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if code.co_flags & inspect.CO_COROUTINE:
            asyncio.run(eval(code, pasted_file))
        else:
            exec(code, pasted_file)
    return pasted_file


def value_that_fits(schema: dict[str, Any], definitions: dict[str, Any]) -> Any:
    match schema:
        case {"$ref": reference}:
            return value_that_fits(definitions[reference.removeprefix("#/$defs/")], definitions)
        case {"anyOf": [first_choice, *_]}:
            return value_that_fits(first_choice, definitions)
        case {"const": only_choice}:
            return only_choice
        case {"enum": [first_choice, *_]}:
            return first_choice
        case {"type": "string"}:
            # Reads as a number and as an expression too, for an example that computes with the answer.
            return "1"
        case {"type": "integer" | "number"}:
            return 1
        case {"type": "boolean"}:
            return True
        case {"type": "array", "items": item}:
            return [value_that_fits(item, definitions)]
        case {"type": "object", "properties": fields}:
            return {name: value_that_fits(field, definitions) for name, field in fields.items()}
        case {"type": "object"}:
            return {}
        case _:
            raise NotImplementedError(f"No example value for JSON schema {schema}")


def why_openai_refuses(body: dict[str, Any]) -> str | None:
    if not body["model"].startswith("gpt-"):
        return None
    reasoning_effort = body.get("reasoning_effort")
    if body["model"] == "gpt-6.2-sol" and reasoning_effort == "none":
        return "Unsupported value: 'reasoning_effort' does not support 'none' with this model."
    if "tools" in body and reasoning_effort != "none":
        return "On this model, function tools conflict with the default 'reasoning_effort' in Chat Completions."
    if "temperature" in body and reasoning_effort != "none":
        return f"Unsupported value: 'temperature' does not support {body['temperature']} with this model."
    if "max_tokens" in body:
        return "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
    return None


def answer_in_the_requested_schema(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if refusal := why_openai_refuses(body):
        return httpx.Response(400, json={"error": {"message": refusal}})
    stream = body.get("stream", False)
    match body:
        case {"tools": [{"function": {"name": name, "parameters": schema}}, *_]}:
            return tool_call_response(name, value_that_fits(schema, schema.get("$defs", {})), stream)
        case {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}:
            answer = json.dumps(value_that_fits(schema, schema.get("$defs", {})))
            return completion_response({"role": "assistant", "content": answer}, "stop", stream)
        case _:
            raise NotImplementedError("The request asks for neither a tool call nor a JSON schema")


def tool_call_response(name: str, arguments: dict[str, Any], stream: bool = False) -> httpx.Response:
    call = {"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return completion_response({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls", stream)


def completion_response(message: dict[str, Any], finish_reason: str, stream: bool) -> httpx.Response:
    choice = {"index": 0, "delta" if stream else "message": message, "finish_reason": finish_reason}
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    completion = {"id": "completion", "created": 0, "model": "m", "choices": [choice], "usage": usage}
    if stream:
        chunk = json.dumps(completion | {"object": "chat.completion.chunk"})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {chunk}\n\ndata: [DONE]\n\n")
    return httpx.Response(200, json=completion | {"object": "chat.completion"})


class OfflineOpenAI(openai.OpenAI):
    answer = staticmethod(answer_in_the_requested_schema)

    def __init__(self, **options):
        transport = httpx.MockTransport(self.answer)
        super().__init__(**options | {"api_key": "not-used", "http_client": httpx.Client(transport=transport)})


class OfflineAsyncOpenAI(openai.AsyncOpenAI):
    answer = staticmethod(answer_in_the_requested_schema)

    def __init__(self, **options):
        transport = httpx.MockTransport(self.answer)
        super().__init__(**options | {"api_key": "not-used", "http_client": httpx.AsyncClient(transport=transport)})
