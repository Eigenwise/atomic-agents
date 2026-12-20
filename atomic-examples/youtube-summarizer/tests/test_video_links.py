"""Both examples carry their own copy of the transcript tool and accept the same video links."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(params=["youtube-summarizer", "youtube-to-recipe"])
def transcript_tool(request):
    name = request.param
    path = Path(__file__).resolve().parents[2] / name / name.replace("-", "_") / "tools" / "youtube_transcript_scraper.py"
    spec = importlib.util.spec_from_file_location(f"video_link_test_{name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.YouTubeTranscriptTool


@pytest.mark.parametrize(
    "video_url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://music.youtube.com/watch?v=dQw4w9WgXcQ&list=RDAMVM",
        "https://youtu.be/dQw4w9WgXcQ?si=share-token",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ],
)
def test_supported_links_give_the_video_id(transcript_tool, video_url):
    assert transcript_tool.extract_video_id(video_url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "video_url",
    [
        "",
        "not a URL",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.example.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
    ],
)
def test_unsupported_input_is_rejected(transcript_tool, video_url):
    with pytest.raises(ValueError, match="Invalid YouTube video URL or ID"):
        transcript_tool.extract_video_id(video_url)
