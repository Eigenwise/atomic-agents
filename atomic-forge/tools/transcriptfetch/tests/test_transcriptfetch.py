import os
import sys
from unittest.mock import patch

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.transcriptfetch import (  # noqa: E402
    TranscriptFetchError,
    TranscriptFetchTool,
    TranscriptFetchToolConfig,
    TranscriptFetchToolInputSchema,
)

VIDEO = "https://www.youtube.com/watch?v=jNQXAC9IVRw"

TRANSCRIPT = {
    "kind": "transcript",
    "video_id": "jNQXAC9IVRw",
    "url": VIDEO,
    "platform": "youtube",
    "title": "Me at the zoo",
    "channel": "jawed",
    "duration": 19,
    "language": "en",
    "source": "captions",
    "text": "All right, so here we are, in front of the elephants",
    "segments": [
        {"start": 1.2, "duration": 2.16, "text": "All right, so here we are,"},
        {"start": 3.4, "duration": 2.0, "text": "in front of the elephants"},
    ],
}


class FakeResponse:
    def __init__(self, status, body=None, reason="OK", headers=None):
        self.status = status
        self.reason = reason
        self.headers = headers or {}
        self._body = body

    async def json(self, content_type=None):
        if self._body is None:
            raise ValueError("no body")
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    """Stands in for aiohttp.ClientSession; replays queued responses and records calls."""

    def __init__(self, post_responses, get_responses=()):
        self.post_responses = list(post_responses)
        self.get_responses = list(get_responses)
        self.posts = []
        self.gets = []
        self.headers = {}

    def __call__(self, headers=None, timeout=None):
        self.headers = headers or {}
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None):
        self.posts.append((url, json))
        return self.post_responses.pop(0)

    def get(self, url):
        self.gets.append(url)
        return self.get_responses.pop(0)


def make_tool(**kwargs):
    return TranscriptFetchTool(TranscriptFetchToolConfig(api_key="KEY", poll_interval=0, **kwargs))


def run_with(session, tool, params):
    with patch("tool.transcriptfetch.aiohttp.ClientSession", session):
        return tool.run(params)


def test_success_returns_transcript_and_metadata():
    session = FakeSession([FakeResponse(200, {"ok": True, "data": TRANSCRIPT, "usage": {"credits_spent": 0}})])
    result = run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO, mode="captions", language="en"))

    assert result.text.startswith("All right")
    assert [s.start for s in result.segments] == [1.2, 3.4]
    assert result.segments[0].duration == 2.16
    assert result.title == "Me at the zoo"
    assert result.language == "en" and result.source == "captions" and result.platform == "youtube"

    url, body = session.posts[0]
    assert url == "https://transcriptfetch.com/api/v2/transcripts/video"
    assert body == {"video": VIDEO, "mode": "captions", "timestamps": True, "language": "en"}
    assert session.headers["Authorization"] == "Bearer KEY"
    assert session.headers["Content-Type"] == "application/json"


def test_plain_text_when_timestamps_false():
    plain = {k: v for k, v in TRANSCRIPT.items() if k != "segments"}
    session = FakeSession([FakeResponse(200, {"ok": True, "data": plain})])
    result = run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO, timestamps=False))

    assert result.segments == []
    assert result.text == TRANSCRIPT["text"]
    assert session.posts[0][1] == {"video": VIDEO, "mode": "auto", "timestamps": False}


def test_202_then_completed_polls_the_poll_url():
    session = FakeSession(
        [
            FakeResponse(
                202,
                {"ok": True, "status": "processing", "job_id": "asr_1", "poll_url": "/api/v2/transcripts/jobs/asr_1"},
            )
        ],
        [
            FakeResponse(200, {"ok": True, "status": "processing", "job_id": "asr_1", "data": None}),
            FakeResponse(200, {"ok": True, "status": "completed", "job_id": "asr_1", "data": TRANSCRIPT}),
        ],
    )
    result = run_with(session, make_tool(), TranscriptFetchToolInputSchema(video="https://example.com/a.mp3"))

    assert result.text == TRANSCRIPT["text"]
    assert session.gets == ["https://transcriptfetch.com/api/v2/transcripts/jobs/asr_1"] * 2


def test_202_then_failed_raises():
    session = FakeSession(
        [FakeResponse(202, {"poll_url": "/api/v2/transcripts/jobs/asr_2"})],
        [FakeResponse(200, {"ok": False, "status": "failed", "error": {"code": "asr_failed", "message": "audio unreadable"}})],
    )
    with pytest.raises(TranscriptFetchError, match="audio unreadable"):
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))


def test_202_times_out_after_max_wait():
    session = FakeSession(
        [FakeResponse(202, {"poll_url": "/api/v2/transcripts/jobs/asr_3"})],
        [FakeResponse(200, {"status": "processing"})],
    )
    with pytest.raises(TranscriptFetchError, match="still running"):
        run_with(session, make_tool(max_wait=0), TranscriptFetchToolInputSchema(video=VIDEO))


def poll_session(*get_responses):
    return FakeSession([FakeResponse(202, {"poll_url": "/api/v2/transcripts/jobs/asr_4"})], get_responses)


def run_recording_sleeps(session, tool):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    with patch("tool.transcriptfetch.asyncio.sleep", fake_sleep):
        result = run_with(session, tool, TranscriptFetchToolInputSchema(video=VIDEO))
    return result, sleeps


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_busy_answer_while_polling_does_not_end_the_job(status):
    session = poll_session(
        FakeResponse(200, {"status": "processing"}),
        FakeResponse(status, None, "Busy"),
        FakeResponse(200, {"status": "completed", "data": TRANSCRIPT}),
    )
    result, _ = run_recording_sleeps(session, make_tool())

    assert result.text == TRANSCRIPT["text"]
    assert len(session.gets) == 3


def test_retry_after_is_honoured_while_polling():
    session = poll_session(
        FakeResponse(429, None, "Too Many Requests", {"Retry-After": "30"}),
        FakeResponse(503, None, "Service Unavailable", {"Retry-After": "0"}),
        FakeResponse(503, None, "Service Unavailable", {"Retry-After": "Fri, 25 Dec 2026 12:00:00 GMT"}),
        FakeResponse(200, {"status": "completed", "data": TRANSCRIPT}),
    )
    tool = TranscriptFetchTool(TranscriptFetchToolConfig(api_key="KEY", poll_interval=2))
    _, sleeps = run_recording_sleeps(session, tool)

    assert sleeps == [30, 2, 2]


def test_busy_answers_stop_at_max_wait_with_the_api_error():
    session = poll_session(
        FakeResponse(429, {"error": {"code": "rate_limited", "message": "slow down"}}, headers={"Retry-After": "60"})
    )
    with pytest.raises(TranscriptFetchError, match="rate_limited.*slow down") as excinfo:
        run_with(session, make_tool(max_wait=10), TranscriptFetchToolInputSchema(video=VIDEO))
    assert excinfo.value.status == 429
    assert len(session.gets) == 1


def test_other_errors_while_polling_still_raise_at_once():
    session = poll_session(FakeResponse(404, {"error": {"code": "job_not_found", "message": "No such job"}}))
    with pytest.raises(TranscriptFetchError, match="job_not_found"):
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))
    assert len(session.gets) == 1


def test_401_raises_key_error():
    session = FakeSession(
        [FakeResponse(401, {"ok": False, "error": {"code": "unauthorized", "message": "bad key"}}, "Unauthorized")]
    )
    with pytest.raises(TranscriptFetchError, match="rejected the API key") as excinfo:
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))
    assert excinfo.value.status == 401


def test_402_raises_out_of_credits():
    session = FakeSession(
        [FakeResponse(402, {"ok": False, "error": {"code": "insufficient_credits", "message": "no credits"}})]
    )
    with pytest.raises(TranscriptFetchError, match="out of credits") as excinfo:
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))
    assert excinfo.value.status == 402
    assert excinfo.value.code == "insufficient_credits"


def test_other_error_includes_code_and_message():
    session = FakeSession([FakeResponse(404, {"ok": False, "error": {"code": "video_not_found", "message": "No such video"}})])
    with pytest.raises(TranscriptFetchError, match="video_not_found.*No such video"):
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))


def test_error_without_json_body_uses_reason():
    session = FakeSession([FakeResponse(502, None, "Bad Gateway")])
    with pytest.raises(TranscriptFetchError, match="502.*Bad Gateway"):
        run_with(session, make_tool(), TranscriptFetchToolInputSchema(video=VIDEO))


def test_missing_api_key_raises_before_any_request(monkeypatch):
    monkeypatch.delenv("TRANSCRIPTFETCH_API_KEY", raising=False)
    session = FakeSession([])
    tool = TranscriptFetchTool(TranscriptFetchToolConfig())
    with pytest.raises(ValueError, match="API key is missing"):
        run_with(session, tool, TranscriptFetchToolInputSchema(video=VIDEO))
    assert session.posts == []


def test_api_key_falls_back_to_environment(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTFETCH_API_KEY", "ENVKEY")
    session = FakeSession([FakeResponse(200, {"data": TRANSCRIPT})])
    run_with(session, TranscriptFetchTool(TranscriptFetchToolConfig()), TranscriptFetchToolInputSchema(video=VIDEO))
    assert session.headers["Authorization"] == "Bearer ENVKEY"


def test_api_key_hidden_in_config_repr():
    assert "KEY" not in repr(TranscriptFetchToolConfig(api_key="KEY"))


@pytest.mark.parametrize(
    "kwargs",
    [{"video": ""}, {"video": VIDEO, "mode": "fast"}, {"video": VIDEO, "language": "x"}],
)
def test_input_validation_rejects_bad_values(kwargs):
    with pytest.raises(ValidationError):
        TranscriptFetchToolInputSchema(**kwargs)


def test_input_defaults():
    params = TranscriptFetchToolInputSchema(video=VIDEO)
    assert params.mode == "auto" and params.timestamps is True and params.language is None


@pytest.mark.asyncio
async def test_run_async():
    session = FakeSession([FakeResponse(200, {"data": TRANSCRIPT})])
    with patch("tool.transcriptfetch.aiohttp.ClientSession", session):
        result = await make_tool().run_async(TranscriptFetchToolInputSchema(video=VIDEO))
    assert result.video_id == "jNQXAC9IVRw"


if __name__ == "__main__":
    pytest.main([__file__])
