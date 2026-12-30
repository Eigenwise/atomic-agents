import json
import traceback
from unittest.mock import Mock

import pytest
import requests
from pydantic import SecretStr, ValidationError

from tool.desearch_search import (
    DesearchSearchTool,
    DesearchSearchToolConfig,
    DesearchSearchToolInputSchema,
    DesearchSearchToolOutputSchema,
)


@pytest.fixture
def canary_key(monkeypatch: pytest.MonkeyPatch) -> str:
    key = "desearch-test-canary"
    monkeypatch.setenv("DESEARCH_API_KEY", key)
    return key


@pytest.fixture
def send(monkeypatch: pytest.MonkeyPatch) -> Mock:
    transport = Mock()
    monkeypatch.setattr(requests.Session, "send", transport)
    return transport


def response(status: int, content: bytes) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    result._content = content
    return result


def test_short_page_advances_by_result_count(send: Mock, canary_key: str) -> None:
    item = {"title": "Dataclasses", "link": "https://example.org/dataclasses", "snippet": ""}
    send.side_effect = [
        response(200, json.dumps({"data": [item], "usage_count": 1}).encode()),
        response(200, b'{"data": []}'),
    ]
    tool = DesearchSearchTool()
    query = "python dataclasses & typing"

    page = tool.run(DesearchSearchToolInputSchema(query=query, start=7))
    assert isinstance(page, DesearchSearchToolOutputSchema)
    assert page.results[0].model_dump() == item
    assert page.next_start == 8

    empty_page = tool.run(DesearchSearchToolInputSchema(query=query, start=page.next_start))
    assert empty_page.results == []
    assert empty_page.next_start is None

    first_request = send.call_args_list[0].args[0]
    assert first_request.method == "GET"
    assert first_request.url == "https://api.desearch.ai/web?query=python+dataclasses+%26+typing&start=7"
    assert first_request.headers["Authorization"] == canary_key
    assert send.call_args_list[0].kwargs["timeout"] == 30
    assert send.call_args_list[0].kwargs["allow_redirects"] is False
    assert send.call_args_list[1].args[0].url == "https://api.desearch.ai/web?query=python+dataclasses+%26+typing&start=8"


@pytest.mark.parametrize(("start", "next_start"), [(99, 100), (100, None)])
def test_offset_limit(send: Mock, canary_key: str, start: int, next_start: int | None) -> None:
    send.return_value = response(200, b'{"data": [{"title": "Page", "link": "https://example.org", "snippet": ""}]}')
    page = DesearchSearchTool().run(DesearchSearchToolInputSchema(query="python", start=start))
    assert page.next_start == next_start


def test_explicit_key_overrides_environment(send: Mock, canary_key: str) -> None:
    send.return_value = response(200, b'{"data": []}')
    config = DesearchSearchToolConfig(api_key=SecretStr("explicit-canary"))
    tool = DesearchSearchTool(config=config)
    tool.run(DesearchSearchToolInputSchema(query="python"))
    request = send.call_args.args[0]
    assert request.headers["Authorization"] == "explicit-canary"
    assert request.url == "https://api.desearch.ai/web?query=python&start=0"
    assert "explicit-canary" not in repr(config)


@pytest.mark.parametrize("key", [None, " \t"])
def test_missing_key(monkeypatch: pytest.MonkeyPatch, send: Mock, key: str | None) -> None:
    if key is None:
        monkeypatch.delenv("DESEARCH_API_KEY", raising=False)
    else:
        monkeypatch.setenv("DESEARCH_API_KEY", key)
    with pytest.raises(ValueError, match="DESEARCH_API_KEY"):
        DesearchSearchTool().run(DesearchSearchToolInputSchema(query="python"))
    send.assert_not_called()


@pytest.mark.parametrize("query", ["", " \t\n"])
def test_invalid_query(query: str) -> None:
    with pytest.raises(ValidationError, match="query"):
        DesearchSearchToolInputSchema(query=query)


@pytest.mark.parametrize("start", [-1, 101, 1.5])
def test_invalid_offset(start: int | float) -> None:
    with pytest.raises(ValidationError, match="start"):
        DesearchSearchToolInputSchema.model_validate({"query": "python", "start": start})


@pytest.mark.parametrize("status", [302, 401, 402, 429, 503])
def test_http_error_does_not_include_response_body(send: Mock, canary_key: str, status: int) -> None:
    send.return_value = response(status, canary_key.encode())
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as error:
        DesearchSearchTool().run(DesearchSearchToolInputSchema(query="python"))

    send.assert_called_once()
    assert canary_key not in str(error.value)


@pytest.mark.parametrize("body", [b"<html>", b"{}", b'{"data": null}', b'{"data": [{"title": "Incomplete result"}]}'])
def test_invalid_response_is_distinct_from_empty_page(send: Mock, canary_key: str, body: bytes) -> None:
    send.return_value = response(200, body)
    with pytest.raises(RuntimeError, match="invalid response"):
        DesearchSearchTool().run(DesearchSearchToolInputSchema(query="python"))


def test_timeout_does_not_include_original_error(send: Mock, canary_key: str) -> None:
    send.side_effect = requests.Timeout(canary_key)
    with pytest.raises(RuntimeError, match="timed out") as error:
        DesearchSearchTool().run(DesearchSearchToolInputSchema(query="python"))

    assert canary_key not in "".join(traceback.format_exception(error.value))
