"""Failed queries are reported through the real HTTP client, not just logged."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tool.wikipedia_search import WikipediaSearchTool, WikipediaSearchToolInputSchema


def _point_at(monkeypatch, base_url):
    # The tool builds every URL from _api_base and has no base URL setting.
    monkeypatch.setattr(WikipediaSearchTool, "_api_base", staticmethod(lambda language: base_url))


async def _ok_summary(request):
    title = request.match_info["title"]
    return web.json_response({"title": title, "extract": f"Summary of {title}."})


async def _run(monkeypatch, search, queries, summary=_ok_summary, **kwargs):
    app = web.Application()
    app.router.add_get("/w/api.php", search)
    app.router.add_get("/api/rest_v1/page/summary/{title}", summary)
    async with TestServer(app) as server:
        _point_at(monkeypatch, str(server.make_url("")).rstrip("/"))
        return await WikipediaSearchTool().run_async(WikipediaSearchToolInputSchema(queries=queries, **kwargs))


def _titles_search(*titles):
    async def search(request):
        return web.json_response({"query": {"search": [{"title": title} for title in titles]}})

    return search


@pytest.mark.asyncio
async def test_failed_search_is_reported_next_to_successful_results(monkeypatch):
    async def search(request):
        if request.query["srsearch"] == "good":
            return await _titles_search("Result")(request)
        return web.json_response({"error": "too many requests"}, status=429)

    output = await _run(monkeypatch, search, ["bad", "good"])

    assert [(article.query, article.title) for article in output.results] == [("good", "Result")]
    assert [failure.query for failure in output.failures] == ["bad"]
    assert "429" in output.failures[0].error
    assert output.model_dump(mode="json")["failures"][0]["query"] == "bad"


@pytest.mark.asyncio
async def test_api_error_envelope_is_reported(monkeypatch):
    # MediaWiki reports parameter errors with HTTP 200, e.g. an empty srsearch gives missingparam.
    async def search(request):
        return web.json_response({"error": {"code": "missingparam", "info": 'The "srsearch" parameter must be set.'}})

    output = await _run(monkeypatch, search, [""])

    assert output.results == []
    assert [failure.query for failure in output.failures] == [""]
    assert "srsearch" in output.failures[0].error


@pytest.mark.asyncio
async def test_query_is_reported_when_no_summary_loads(monkeypatch):
    async def summary(request):
        if request.match_info["title"] == "Missing":
            return web.Response(status=404)
        return web.Response(status=414)

    output = await _run(monkeypatch, _titles_search("東京", "Missing"), ["Tokyo"], summary=summary, max_results_per_query=2)

    assert output.results == []
    assert [failure.query for failure in output.failures] == ["Tokyo"]
    assert "414" in output.failures[0].error


@pytest.mark.asyncio
async def test_one_failed_summary_keeps_the_other_articles(monkeypatch):
    async def summary(request):
        if request.match_info["title"] == "Broken":
            return web.Response(status=500)
        return await _ok_summary(request)

    output = await _run(monkeypatch, _titles_search("Broken", "Working"), ["q"], summary=summary, max_results_per_query=2)

    assert [article.title for article in output.results] == ["Working"]
    assert output.failures == []


@pytest.mark.asyncio
async def test_successful_empty_search_has_no_failures(monkeypatch):
    output = await _run(monkeypatch, _titles_search(), ["no matches"])

    assert output.results == []
    assert output.failures == []


def test_unreachable_host_is_reported_by_sync_wrapper(monkeypatch):
    # Reserve then close a local port, so the connection is refused without contacting any external host.
    async def closed_port():
        server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        server.close()
        await server.wait_closed()
        return port

    _point_at(monkeypatch, f"http://127.0.0.1:{asyncio.run(closed_port())}")
    output = WikipediaSearchTool().run(WikipediaSearchToolInputSchema(queries=["Tokyo"]))

    assert output.results == []
    assert [failure.query for failure in output.failures] == ["Tokyo"]
    assert output.failures[0].error
