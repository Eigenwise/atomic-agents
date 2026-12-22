import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.webrouter_search import (  # noqa: E402
    WebRouterSearchTool,
    WebRouterSearchToolConfig,
    WebRouterSearchToolInputSchema,
    WebRouterSearchToolOutputSchema,
)


def _result(url, title="Title", description="Snippet", content=None, published_date=None):
    return SimpleNamespace(url=url, title=title, description=description, content=content, published_date=published_date)


class FakeRouter:
    """Stands in for web_router.AsyncWebRouter; records calls and returns canned responses."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        return False

    async def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        outcome = self.responses[query]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(results=outcome)


def _tool_with(router, **config):
    tool = WebRouterSearchTool(WebRouterSearchToolConfig(**config))
    patcher = patch.object(WebRouterSearchTool, "_make_router", staticmethod(lambda: router))
    return tool, patcher


def test_maps_results_and_passes_keyless_options():
    router = FakeRouter(
        {
            "python": [
                _result(
                    "https://www.python.org/", "Welcome to Python.org", "Python lets you work quickly.", None, "2026-12-01"
                ),
                _result("https://docs.python.org/3/", "", None, "Page text"),
            ]
        }
    )
    tool, patcher = _tool_with(router, timeout=12.0)
    with patcher:
        output = tool.run(WebRouterSearchToolInputSchema(queries=["python"], max_results_per_query=3))

    assert isinstance(output, WebRouterSearchToolOutputSchema)
    assert [r.url for r in output.results] == ["https://www.python.org/", "https://docs.python.org/3/"]
    first, second = output.results
    assert first.title == "Welcome to Python.org"
    assert first.snippet == "Python lets you work quickly."
    assert first.published_date == "2026-12-01"
    assert second.title == "https://docs.python.org/3/"  # empty title falls back to the URL
    assert second.snippet == "Page text"  # content is used when there is no description
    assert output.failures == []
    assert router.calls == [("python", {"max_results": 3, "timeout": 12.0, "data_apis": False})]
    assert router.closed


def test_skips_non_http_urls_and_caps_results():
    router = FakeRouter(
        {
            "q": [
                _result("javascript:alert(1)"),
                _result("ftp://example.com/file"),
                _result(""),
                _result("https://a.example/"),
                _result("HTTP://b.example/"),
                _result("https://c.example/"),
            ]
        }
    )
    tool, patcher = _tool_with(router)
    with patcher:
        output = tool.run(WebRouterSearchToolInputSchema(queries=["q"], max_results_per_query=2))
    assert [r.url for r in output.results] == ["https://a.example/", "HTTP://b.example/"]


def test_truncates_long_snippets():
    router = FakeRouter({"q": [_result("https://a.example/", description="x" * 50)]})
    tool, patcher = _tool_with(router, max_snippet_chars=10)
    with patcher:
        output = tool.run(WebRouterSearchToolInputSchema(queries=["q"]))
    assert output.results[0].snippet == "x" * 10


def test_dedupes_and_strips_queries():
    router = FakeRouter({"q": [_result("https://a.example/")]})
    tool, patcher = _tool_with(router)
    with patcher:
        tool.run(WebRouterSearchToolInputSchema(queries=[" q ", "q", "  "]))
    assert [call[0] for call in router.calls] == ["q"]


def test_partial_failure_is_reported():
    router = FakeRouter({"good": [_result("https://a.example/")], "bad": RuntimeError("all backends failed")})
    tool, patcher = _tool_with(router)
    with patcher:
        output = tool.run(WebRouterSearchToolInputSchema(queries=["good", "bad"]))
    assert [r.url for r in output.results] == ["https://a.example/"]
    assert len(output.failures) == 1
    assert output.failures[0].query == "bad"
    assert "all backends failed" in output.failures[0].error


def test_all_failed_raises():
    router = FakeRouter({"bad": RuntimeError("all backends failed")})
    tool, patcher = _tool_with(router)
    with patcher, pytest.raises(RuntimeError, match="all backends failed"):
        tool.run(WebRouterSearchToolInputSchema(queries=["bad"]))
    assert router.closed


def test_empty_results_are_not_a_failure():
    router = FakeRouter({"q": []})
    tool, patcher = _tool_with(router)
    with patcher:
        output = tool.run(WebRouterSearchToolInputSchema(queries=["q"]))
    assert output.results == [] and output.failures == []


def test_blank_queries_raise():
    tool = WebRouterSearchTool()
    with pytest.raises(ValueError):
        tool.run(WebRouterSearchToolInputSchema(queries=["   "]))


def test_real_router_reads_no_keys_from_environment(monkeypatch):
    """The real router is built keyless even when provider keys are exported."""
    for name in ("TAVILY_API_KEY", "EXA_API_KEY", "BRAVE_API_KEY", "NIMBLE_API_KEY", "SERPER_API_KEY"):
        monkeypatch.setenv(name, "fake-key-should-not-be-read")
    with patch("web_router.AsyncWebRouter") as router_cls:
        WebRouterSearchTool._make_router()
    router_cls.assert_called_once_with(use_environment=False)
