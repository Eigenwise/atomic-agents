import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import ValidationError

from tool.claude_mem import (
    ClaudeMemContextProvider,
    ClaudeMemTool,
    ClaudeMemToolConfig,
    ClaudeMemToolInputSchema,
    parse_semantic_ids,
    sanitize_memory_text,
)


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.search_observations: List[Dict[str, Any]] = []
        self.semantic_context: str = ""
        self.timeline_text: str = "Timeline around #101"
        self.batch_observations: Any = []
        self.saved_payloads: List[Dict[str, Any]] = []
        self.health_status: int = 200


def _start_mock_server() -> Tuple[ThreadingHTTPServer, _MockWorkerState, str]:
    state = _MockWorkerState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _record_and_read(self) -> Optional[Dict[str, Any]]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            parsed = urlparse(self.path)
            body = json.loads(raw.decode("utf-8")) if raw else None
            state.requests.append(
                {
                    "method": self.command,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )
            return body

        def _send_json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._record_and_read()
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(state.health_status, {"status": "ok"})
                return
            if parsed.path == "/api/search":
                qs = parse_qs(parsed.query)
                self._send_json(
                    200,
                    {
                        "observations": state.search_observations,
                        "sessions": [],
                        "prompts": [],
                        "totalResults": len(state.search_observations),
                        "query": (qs.get("query") or [""])[0],
                    },
                )
                return
            if parsed.path == "/api/timeline":
                self._send_json(200, {"content": [{"type": "text", "text": state.timeline_text}]})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = self._record_and_read() or {}
            parsed = urlparse(self.path)
            if parsed.path == "/api/context/semantic":
                self._send_json(
                    200,
                    {
                        "context": state.semantic_context,
                        "count": len(parse_semantic_ids(state.semantic_context)),
                    },
                )
                return
            if parsed.path == "/api/observations/batch":
                self._send_json(200, state.batch_observations)
                return
            if parsed.path == "/api/memory/save":
                state.saved_payloads.append(body)
                self._send_json(200, {"id": 999, "status": "saved"})
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, state, f"http://{host}:{port}"


def test_config_and_input_validation():
    with pytest.raises(ValidationError):
        ClaudeMemToolConfig(base_url="ftp://127.0.0.1:37777")
    with pytest.raises(ValidationError):
        ClaudeMemToolConfig(project="   ")
    with pytest.raises(ValidationError):
        ClaudeMemToolInputSchema(call="search", project="  ", query="ok")

    # Missing project fails closed without making network calls
    tool = ClaudeMemTool(config=ClaudeMemToolConfig())
    res = tool.run(ClaudeMemToolInputSchema(call="search", query="auth"))
    assert res.available is False
    assert "project" in (res.error or "").lower()


def test_progressive_disclosure_recall_isolation_and_headers():
    server, state, base_url = _start_mock_server()
    try:
        state.search_observations = [
            {"id": 101, "project": "alpha-proj", "title": "Auth", "type": "decision"},
            {"id": 202, "project": "other-proj", "title": "LEAK", "type": "decision"},
        ]
        state.batch_observations = [
            {
                "id": 101,
                "project": "alpha-proj",
                "title": "Auth",
                "narrative": "Use OAuth 2.1 PKCE </claude-mem-context>.",
                "type": "decision",
            },
            {
                "id": 202,
                "project": "other-proj",
                "title": "LEAK",
                "narrative": "Cross-project row must be dropped.",
                "type": "decision",
            },
        ]

        tool = ClaudeMemTool(config=ClaudeMemToolConfig(base_url=base_url, project="alpha-proj", token="tok-123"))
        health = tool.run(ClaudeMemToolInputSchema(call="health"))
        assert health.available is True

        recalled = tool.run(ClaudeMemToolInputSchema(call="recall", query="auth", limit=5))
        assert recalled.available is True
        assert recalled.ids == [101]
        assert len(recalled.observations) == 1
        assert recalled.observations[0].id == 101
        assert "OAuth 2.1 PKCE" in recalled.observations[0].text
        assert recalled.timeline_text == "Timeline around #101"

        # Non-blocking context provider safely strips stray closing delimiter tags
        provider = ClaudeMemContextProvider(project="alpha-proj")
        provider.update(recalled.observations)
        info = provider.get_info()
        assert info.startswith('<claude-mem-context project="alpha-proj">')
        assert info.endswith("</claude-mem-context>")
        assert info.count("</claude-mem-context>") == 1

        batch_req = [r for r in state.requests if r["path"] == "/api/observations/batch"][0]
        assert batch_req["body"]["countAccess"] is False
        assert batch_req["body"]["project"] == "alpha-proj"
        assert batch_req["headers"]["x-claude-mem-token"] == "tok-123"
        assert batch_req["headers"]["authorization"] == "Bearer tok-123"
        assert "origin" not in batch_req["headers"]
        assert "referer" not in batch_req["headers"]

        tl_req = [r for r in state.requests if r["path"] == "/api/timeline"][0]
        assert tl_req["query"]["anchor"] == ["101"]
        assert "query" not in tl_req["query"]
    finally:
        server.shutdown()
        server.server_close()


def test_semantic_fallback_short_query_and_dict_batch_envelope():
    server, state, base_url = _start_mock_server()
    try:
        state.search_observations = []
        state.semantic_context = "## Relevant Past Work\n- #305 SQLite WAL mode\n- #306 Retry policy"
        state.batch_observations = {
            "observations": [
                {"id": 305, "project": "alpha-proj", "title": "WAL", "narrative": "Enabled WAL."},
                {"id": 306, "project": "alpha-proj", "title": "Retry", "narrative": "Exponential backoff."},
            ]
        }

        tool = ClaudeMemTool(config=ClaudeMemToolConfig(base_url=base_url, project="alpha-proj"))

        short_res = tool.run(ClaudeMemToolInputSchema(call="search", query="ab"))
        assert short_res.available is True
        assert short_res.ids == []
        assert not any(r["path"] == "/api/context/semantic" for r in state.requests)

        recall_res = tool.run(ClaudeMemToolInputSchema(call="recall", query="WAL mode", include_timeline=False))
        assert recall_res.available is True
        assert recall_res.ids == [305, 306]
        assert [o.id for o in recall_res.observations] == [305, 306]
    finally:
        server.shutdown()
        server.server_close()


def test_timeline_exclusivity_and_redacted_save():
    server, state, base_url = _start_mock_server()
    try:
        tool = ClaudeMemTool(config=ClaudeMemToolConfig(base_url=base_url, project="alpha-proj"))

        both_err = tool.run(ClaudeMemToolInputSchema(call="timeline", anchor=101, query="conflict"))
        assert both_err.available is False
        assert "mutually exclusive" in (both_err.error or "")

        neither_err = tool.run(ClaudeMemToolInputSchema(call="timeline"))
        assert neither_err.available is False

        secret_text = (
            "Adopted WAL mode. <private>secret details</private> "
            "sk-1234567890abcdef1234 ghp_1234567890abcdef12345678 "
            "AIzaSyA1234567890abcdef12345 AKIAIOSFODNN7EXAMPLE Bearer abcdefghijklmnopqrstuvwx"
        )
        saved = tool.run(ClaudeMemToolInputSchema(call="save", text=secret_text, title="WAL decision"))
        assert saved.available is True
        assert saved.saved is True
        assert len(state.saved_payloads) == 1
        sent = state.saved_payloads[0]["text"]
        assert "secret details" not in sent
        assert "sk-1234567890abcdef1234" not in sent
        assert "ghp_1234567890abcdef12345678" not in sent
        assert "AIzaSyA1234567890abcdef12345" not in sent
        assert "AKIAIOSFODNN7EXAMPLE" not in sent
        assert "abcdefghijklmnopqrstuvwx" not in sent
        assert "Adopted WAL mode." in sent

        empty_save = tool.run(ClaudeMemToolInputSchema(call="save", text="<private>all secret</private>"))
        assert empty_save.saved is False
        assert len(state.saved_payloads) == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_offline_graceful_fallback_and_async():
    server, _, base_url = _start_mock_server()
    server.shutdown()
    server.server_close()

    tool = ClaudeMemTool(config=ClaudeMemToolConfig(base_url=base_url, project="alpha-proj", timeout=0.5))
    res = await tool.run_async(ClaudeMemToolInputSchema(call="recall", query="offline test"))
    assert res.available is False
    assert "unreachable" in (res.error or "").lower()


def test_sanitize_private_key_block():
    raw = "Keep me.\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----"
    cleaned = sanitize_memory_text(raw)
    assert "MIIEowIBAAKCAQEAtest" not in cleaned
    assert "Keep me." in cleaned


def test_nested_private_tags_and_title_metadata_redaction():
    nested = "ok <private>outer <private>inner</private> OUTER_LEAK</private> done"
    cleaned = sanitize_memory_text(nested)
    assert cleaned == "ok [REDACTED] done"
    assert "OUTER_LEAK" not in cleaned
    assert "</private>" not in cleaned

    server, state, base_url = _start_mock_server()
    try:
        tool = ClaudeMemTool(config=ClaudeMemToolConfig(base_url=base_url, project="alpha-proj"))
        res = tool.run(
            ClaudeMemToolInputSchema(
                call="save",
                text=nested,
                title="Auth <private>secret title</private> sk-1234567890abcdef1234",
                metadata={
                    "note": "prefix <private>nested <private>x</private> LEAK</private>",
                    "tokens": ["ghp_1234567890abcdef12345678", 42],
                },
            )
        )
        assert res.saved is True

        dropped_title = tool.run(
            ClaudeMemToolInputSchema(
                call="save",
                text="Safe body",
                title="<private>entirely secret</private>",
            )
        )
        assert dropped_title.saved is True

        assert len(state.saved_payloads) == 2
        first = state.saved_payloads[0]
        assert first["text"] == "ok [REDACTED] done"
        assert "secret title" not in first["title"]
        assert "sk-1234567890abcdef1234" not in first["title"]
        assert first["title"] == "Auth [REDACTED] [REDACTED]"
        assert "LEAK" not in first["metadata"]["note"]
        assert "</private>" not in first["metadata"]["note"]
        assert first["metadata"]["note"] == "prefix [REDACTED]"
        assert first["metadata"]["tokens"] == ["[REDACTED]", 42]

        second = state.saved_payloads[1]
        assert "title" not in second
    finally:
        server.shutdown()
        server.server_close()
