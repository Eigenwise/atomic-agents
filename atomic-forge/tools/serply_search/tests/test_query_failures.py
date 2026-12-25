"""Failed Serply queries are reported instead of looking like empty searches."""

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.serply_search import SerplySearchTool, SerplySearchToolConfig, SerplySearchToolInputSchema  # noqa: E402


@pytest.fixture
def serply_http():
    # Maps a query to (status, body); other queries get one result.
    answers = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            query = parse_qs(urlparse(self.path).query)["q"][0]
            status, body = answers.get(query, (200, {"results": [{"title": "A page", "link": "https://example.test/page"}]}))
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", answers
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_rejected_api_key_is_reported_instead_of_returning_no_results(serply_http, mode):
    base_url, answers = serply_http
    answers["python"] = (401, {"detail": "Invalid API key"})
    tool = SerplySearchTool(SerplySearchToolConfig(api_key="mistyped-key", base_url=base_url))
    params = SerplySearchToolInputSchema(queries=["python"])

    output = tool.run(params) if mode == "sync" else asyncio.run(tool.run_async(params))

    assert output.results == []
    assert [failure.query for failure in output.failures] == ["python"]
    assert "401" in output.failures[0].error
    assert "mistyped-key" not in output.failures[0].error


def test_failed_query_is_reported_next_to_successful_results(serply_http):
    base_url, answers = serply_http
    answers["bad"] = (503, {"detail": "Service Unavailable"})
    tool = SerplySearchTool(SerplySearchToolConfig(api_key="test-only-key", base_url=base_url))

    output = asyncio.run(tool.run_async(SerplySearchToolInputSchema(queries=["good", "bad"])))

    assert [item.query for item in output.results] == ["good"]
    assert [failure.query for failure in output.failures] == ["bad"]
    assert "503" in output.failures[0].error


def test_successful_empty_search_has_no_failures(serply_http):
    base_url, answers = serply_http
    answers["nothing"] = (200, {"results": []})
    tool = SerplySearchTool(SerplySearchToolConfig(api_key="test-only-key", base_url=base_url))

    output = asyncio.run(tool.run_async(SerplySearchToolInputSchema(queries=["nothing"])))

    assert output.results == []
    assert output.failures == []
