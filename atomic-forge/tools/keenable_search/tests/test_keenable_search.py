import os
import sys
from unittest.mock import patch

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.keenable_search import (  # noqa: E402
    KeenableSearchTool,
    KeenableSearchToolConfig,
    KeenableSearchToolInputSchema,
)


class FakeResponse:
    def __init__(self, status=200, reason="OK", json_data=None, text_data=""):
        self.status = status
        self.reason = reason
        self._json = json_data or {}
        self._text = text_data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        return self._json

    async def text(self):
        return self._text


class FakeSession:
    recorded_headers = None
    recorded_calls = []
    followed_redirects = None
    responses = {}

    def __init__(self, headers=None, timeout=None):
        FakeSession.recorded_headers = headers

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, url, json=None, allow_redirects=True):
        FakeSession.recorded_calls.append((url, json))
        FakeSession.followed_redirects = allow_redirects
        query = (json or {}).get("query", "")
        return FakeSession.responses[query]


def test_keyless_uses_public_endpoint_and_title_header(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    FakeSession.recorded_calls = []
    FakeSession.responses = {
        "atomic agents": FakeResponse(
            json_data={
                "results": [
                    {
                        "title": "Atomic Agents",
                        "url": "https://example.com/atomic",
                        "snippet": "Lightweight agent framework.",
                    },
                    {
                        "title": "",
                        "url": "https://example.com/missing-title",
                        "snippet": "Should be skipped.",
                    },
                ]
            }
        )
    }

    tool = KeenableSearchTool(config=KeenableSearchToolConfig(app_title="my-test-app"))
    with patch("tool.keenable_search.aiohttp.ClientSession", FakeSession):
        output = tool.run(
            KeenableSearchToolInputSchema(
                queries=["atomic agents"],
                max_results_per_query=5,
                site="example.com",
                published_after="7d",
            )
        )

    assert len(output.results) == 1
    assert output.results[0].title == "Atomic Agents"
    assert output.results[0].url == "https://example.com/atomic"
    assert output.results[0].snippet == "Lightweight agent framework."
    assert output.failures == []

    assert FakeSession.recorded_headers["X-Keenable-Title"] == "my-test-app"
    assert "X-API-Key" not in FakeSession.recorded_headers
    assert FakeSession.recorded_calls[0][0] == "https://api.keenable.ai/v1/search/public"
    assert FakeSession.recorded_calls[0][1] == {
        "query": "atomic agents",
        "max_results": 5,
        "mode": "pro",
        "site": "example.com",
        "published_after": "7d",
    }


def test_keyed_uses_v1_search_and_api_key_header():
    FakeSession.recorded_calls = []
    FakeSession.responses = {
        "python": FakeResponse(
            json_data={"results": [{"title": "Python Docs", "url": "https://docs.python.org", "snippet": "Official docs."}]}
        )
    }

    tool = KeenableSearchTool(config=KeenableSearchToolConfig(api_key="kn_test_secret", mode="realtime"))
    with patch("tool.keenable_search.aiohttp.ClientSession", FakeSession):
        output = tool.run(KeenableSearchToolInputSchema(queries=["python"], max_results_per_query=3))

    assert len(output.results) == 1
    assert output.results[0].snippet == "Official docs."
    assert FakeSession.recorded_headers["X-API-Key"] == "kn_test_secret"
    assert "X-Keenable-Title" not in FakeSession.recorded_headers
    assert FakeSession.followed_redirects is False
    assert FakeSession.recorded_calls[0][0] == "https://api.keenable.ai/v1/search"
    assert FakeSession.recorded_calls[0][1]["mode"] == "realtime"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValidationError):
        KeenableSearchToolConfig(mode="fast")


def test_partial_failure_records_failure_and_keeps_other_results():
    FakeSession.recorded_calls = []
    FakeSession.responses = {
        "good": FakeResponse(json_data={"results": [{"title": "Good", "url": "https://example.com/good", "snippet": "OK"}]}),
        "bad": FakeResponse(status=429, reason="Too Many Requests", text_data="rate limit exceeded"),
    }

    tool = KeenableSearchTool(config=KeenableSearchToolConfig(api_key=""))
    with patch("tool.keenable_search.aiohttp.ClientSession", FakeSession):
        output = tool.run(KeenableSearchToolInputSchema(queries=["good", "bad"]))

    assert len(output.results) == 1
    assert output.results[0].title == "Good"
    assert len(output.failures) == 1
    assert output.failures[0].query == "bad"
    assert "429" in output.failures[0].error


def test_all_queries_failing_raises_and_redacts_api_key():
    FakeSession.recorded_calls = []
    FakeSession.responses = {
        "fail": FakeResponse(status=401, reason="Unauthorized", text_data="invalid key kn_secret_999"),
    }

    tool = KeenableSearchTool(config=KeenableSearchToolConfig(api_key="kn_secret_999"))
    with patch("tool.keenable_search.aiohttp.ClientSession", FakeSession):
        with pytest.raises(RuntimeError) as exc_info:
            tool.run(KeenableSearchToolInputSchema(queries=["fail"]))

    assert "kn_secret_999" not in str(exc_info.value)
    assert "[redacted]" in str(exc_info.value)
    assert "401" in str(exc_info.value)
