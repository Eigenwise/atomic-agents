"""YouTube's captions overlap, so both examples take the video's length from where the last caption ends."""

import importlib.util
from pathlib import Path

import pytest
from youtube_transcript_api import FetchedTranscript, FetchedTranscriptSnippet


@pytest.fixture(params=["youtube-summarizer", "youtube-to-recipe"])
def example(request):
    name = request.param
    path = Path(__file__).resolve().parents[2] / name / name.replace("-", "_") / "tools" / "youtube_transcript_scraper.py"
    spec = importlib.util.spec_from_file_location(f"video_length_test_{name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OVERLAPPING = [
    FetchedTranscriptSnippet(text="first", start=0.0, duration=6.0),
    FetchedTranscriptSnippet(text="second", start=3.0, duration=6.0),
    FetchedTranscriptSnippet(text="third", start=6.0, duration=4.0),
]


@pytest.mark.parametrize(("snippets", "length"), [(OVERLAPPING, 10.0), ([], 0.0)], ids=["overlapping", "no captions"])
def test_a_video_is_as_long_as_its_last_caption(example, monkeypatch, snippets, length):
    captions = FetchedTranscript(
        snippets=snippets,
        video_id="abcdefghijk",
        language="English",
        language_code="en",
        is_generated=True,
    )
    monkeypatch.setattr(example.YouTubeTranscriptApi, "fetch", lambda *args, **kwargs: captions)
    tool = example.YouTubeTranscriptTool()
    monkeypatch.setattr(
        tool,
        "fetch_video_metadata",
        lambda video_id: example.VideoMetadata(
            id=video_id, title="Offline video", channel="Offline channel", published_at="2025-01-01T00:00:00Z"
        ),
    )

    result = tool.run(example.YouTubeTranscriptToolInputSchema(video_url="abcdefghijk"))

    assert result.duration == length
