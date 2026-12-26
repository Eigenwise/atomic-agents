import os
import sys
from unittest.mock import patch

import pytest
import requests
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.imagineart import (  # noqa: E402
    ImagineArtTool,
    ImagineArtToolConfig,
    ImagineArtToolInputSchema,
)

BASE = "https://api.imagine.art/v1"


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def make_tool(**config):
    config.setdefault("api_key", "test-key")
    config.setdefault("poll_interval", 0.1)
    return ImagineArtTool(ImagineArtToolConfig(**config))


def test_image_generation_polls_until_completed():
    responses = [
        FakeResponse(202, {"status": "success", "data": {"id": "gen_1", "status": "pending"}}),
        FakeResponse(200, {"data": {"id": "gen_1", "status": "processing"}}),
        FakeResponse(
            200,
            {"data": {"id": "gen_1", "status": "completed", "images": [{"url": "https://cdn.example/a.png"}]}},
        ),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses) as request:
        output = make_tool().run(ImagineArtToolInputSchema(prompt="a lighthouse", aspect_ratio="16:9"))

    assert output.error is None
    assert output.generation_id == "gen_1"
    assert output.status == "completed"
    assert output.urls == ["https://cdn.example/a.png"]
    submit = request.call_args_list[0]
    assert submit.args == ("POST", BASE + "/image/generate")
    assert submit.kwargs["json"] == {"model": "imagineart-2.0", "input": {"prompt": "a lighthouse", "aspect_ratio": "16:9"}}
    assert submit.kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert submit.kwargs["allow_redirects"] is False
    poll = request.call_args_list[1]
    assert poll.args == ("GET", BASE + "/generations/gen_1/status")


def test_video_defaults_and_duration():
    responses = [
        FakeResponse(202, {"data": {"id": "gen_2"}}),
        FakeResponse(200, {"data": {"status": "completed", "videos": [{"url": "https://cdn.example/v.mp4"}]}}),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses) as request:
        output = make_tool().run(ImagineArtToolInputSchema(prompt="waves", kind="video", duration=5))

    assert output.urls == ["https://cdn.example/v.mp4"]
    assert output.model == "happy-wan"
    assert request.call_args_list[0].args == ("POST", BASE + "/video/generate")
    assert request.call_args_list[0].kwargs["json"] == {"model": "happy-wan", "input": {"prompt": "waves", "duration": 5}}


def test_model_override():
    responses = [
        FakeResponse(202, {"data": {"id": "gen_3"}}),
        FakeResponse(200, {"data": {"status": "completed", "images": ["https://cdn.example/b.png"]}}),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses) as request:
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x", model="imagineart-1.5-pro"))

    assert output.model == "imagineart-1.5-pro"
    assert request.call_args_list[0].kwargs["json"]["model"] == "imagineart-1.5-pro"


def test_missing_api_key_makes_no_request(monkeypatch):
    monkeypatch.delenv("IMAGINE_API_KEY", raising=False)
    with patch("tool.imagineart.requests.request") as request:
        output = ImagineArtTool(ImagineArtToolConfig()).run(ImagineArtToolInputSchema(prompt="x"))

    request.assert_not_called()
    assert "IMAGINE_API_KEY" in output.error


def test_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("IMAGINE_API_KEY", "env-key")
    responses = [
        FakeResponse(202, {"data": {"id": "gen_4"}}),
        FakeResponse(200, {"data": {"status": "completed", "images": [{"url": "https://cdn.example/c.png"}]}}),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses) as request:
        output = ImagineArtTool(ImagineArtToolConfig(poll_interval=0.1)).run(ImagineArtToolInputSchema(prompt="x"))

    assert output.error is None
    assert request.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer env-key"


def test_submit_http_error_is_reported():
    with patch(
        "tool.imagineart.requests.request",
        return_value=FakeResponse(401, {"error": {"message": "Invalid API key"}}),
    ):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))

    assert output.error == "ImagineArt returned 401: Invalid API key"
    assert output.generation_id is None


def test_failed_generation_is_reported_with_id():
    responses = [
        FakeResponse(202, {"data": {"id": "gen_5"}}),
        FakeResponse(200, {"data": {"status": "failed", "error": "content policy"}}),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))

    assert output.generation_id == "gen_5"
    assert "failed" in output.error and "content policy" in output.error


def test_poll_timeout_keeps_generation_id():
    responses = [FakeResponse(202, {"data": {"id": "gen_6"}})] + [FakeResponse(200, {"data": {"status": "processing"}})] * 50
    with patch("tool.imagineart.requests.request", side_effect=responses):
        output = make_tool(poll_timeout=1.0).run(ImagineArtToolInputSchema(prompt="x"))

    assert output.generation_id == "gen_6"
    assert "instead of resubmitting" in output.error


def test_missing_generation_id_does_not_resubmit():
    with patch("tool.imagineart.requests.request", return_value=FakeResponse(202, {"data": {}})) as request:
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))

    assert request.call_count == 1
    assert "no generation ID" in output.error


def test_completed_without_url_is_an_error():
    responses = [
        FakeResponse(202, {"data": {"id": "gen_7"}}),
        FakeResponse(200, {"data": {"status": "completed", "images": []}}),
    ]
    with patch("tool.imagineart.requests.request", side_effect=responses):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))

    assert output.generation_id == "gen_7"
    assert "no media URL" in output.error


def test_network_error_and_non_json():
    with patch("tool.imagineart.requests.request", side_effect=requests.ConnectionError("down")):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))
    assert "Could not reach ImagineArt (ConnectionError)" in output.error

    with patch("tool.imagineart.requests.request", return_value=FakeResponse(200, ValueError("nope"))):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))
    assert "not JSON" in output.error


def test_redirect_is_not_followed():
    with patch("tool.imagineart.requests.request", return_value=FakeResponse(302, {})):
        output = make_tool().run(ImagineArtToolInputSchema(prompt="x"))
    assert "redirect" in output.error


def test_blank_prompt_and_bad_base_url_rejected():
    with pytest.raises(ValidationError):
        ImagineArtToolInputSchema(prompt="   ")
    with pytest.raises(ValidationError):
        ImagineArtToolConfig(base_url="http://api.imagine.art/v1")
    with pytest.raises(ValidationError):
        ImagineArtToolInputSchema(prompt="x", kind="video", duration=46)
