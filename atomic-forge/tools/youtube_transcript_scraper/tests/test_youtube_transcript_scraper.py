import os
import sys
import pytest
from unittest.mock import ANY, patch, MagicMock
from datetime import datetime

from youtube_transcript_api import (
    FetchedTranscript,
    FetchedTranscriptSnippet,
    Transcript,
    TranscriptList,
    TranscriptsDisabled,
)

# Add the parent directory of 'tests' to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.youtube_transcript_scraper import (  # noqa: E402
    YouTubeTranscriptTool,
    YouTubeTranscriptToolInputSchema,
    YouTubeTranscriptToolOutputSchema,
    YouTubeTranscriptToolConfig,
)

FETCH_TARGET = "tool.youtube_transcript_scraper.YouTubeTranscriptApi.fetch"


def fetched_rick_astley_transcript() -> FetchedTranscript:
    return FetchedTranscript(
        snippets=[
            FetchedTranscriptSnippet(text="Never gonna give you up", start=0.0, duration=5.0),
            FetchedTranscriptSnippet(text="Never gonna let you down", start=5.0, duration=5.0),
        ],
        video_id="dQw4w9WgXcQ",
        language="English",
        language_code="en",
        is_generated=False,
    )


@pytest.mark.parametrize(
    "mock_video_url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=share-token",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_youtube_transcript_tool(mock_video_url):
    mock_api_key = "mock_api_key"
    mock_video_id = "dQw4w9WgXcQ"
    mock_metadata = {
        "title": "Rick Astley - Never Gonna Give You Up",
        "channelTitle": "Rick Astley",
        "publishedAt": "2009-10-25T06:57:33Z",
    }

    with (
        patch(FETCH_TARGET, autospec=True, return_value=fetched_rick_astley_transcript()) as mock_fetch,
        patch("tool.youtube_transcript_scraper.build") as mock_build,
    ):
        mock_youtube = MagicMock()
        mock_build.return_value = mock_youtube
        mock_youtube.videos().list().execute.return_value = {
            "items": [{"snippet": mock_metadata, "contentDetails": {"duration": "PT10S"}}]
        }

        youtube_transcript_tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key=mock_api_key))
        input_schema = YouTubeTranscriptToolInputSchema(video_url=mock_video_url)
        result = youtube_transcript_tool.run(input_schema)

        mock_fetch.assert_called_once_with(ANY, mock_video_id)
        assert isinstance(result, YouTubeTranscriptToolOutputSchema)
        assert result.transcript == "Never gonna give you up Never gonna let you down"
        assert result.duration == 10.0
        assert result.comments == []
        assert result.metadata.model_dump() == {
            "id": mock_video_id,
            "title": mock_metadata["title"],
            "channel": mock_metadata["channelTitle"],
            "published_at": datetime.fromisoformat(mock_metadata["publishedAt"]),
        }


def test_youtube_transcript_tool_with_language():
    mock_api_key = "mock_api_key"
    mock_video_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    mock_metadata = {
        "title": "Rick Astley - Never Gonna Give You Up",
        "channelTitle": "Rick Astley",
        "publishedAt": "2009-10-25T06:57:33Z",
    }

    with (
        patch(FETCH_TARGET, autospec=True, return_value=fetched_rick_astley_transcript()) as mock_fetch,
        patch("tool.youtube_transcript_scraper.build") as mock_build,
    ):
        mock_youtube = MagicMock()
        mock_build.return_value = mock_youtube
        mock_youtube.videos().list().execute.return_value = {
            "items": [{"snippet": mock_metadata, "contentDetails": {"duration": "PT10S"}}]
        }

        youtube_transcript_tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key=mock_api_key))
        input_schema = YouTubeTranscriptToolInputSchema(video_url=mock_video_url, language="de")
        result = youtube_transcript_tool.run(input_schema)

        mock_fetch.assert_called_once_with(ANY, "dQw4w9WgXcQ", languages=["de"])
        assert isinstance(result, YouTubeTranscriptToolOutputSchema)
        assert result.transcript == "Never gonna give you up Never gonna let you down"


def available_transcripts(manual: list[str], generated: list[str]) -> TranscriptList:
    def by_language_code(language_codes: list[str], is_generated: bool) -> dict[str, Transcript]:
        return {
            code: Transcript(MagicMock(), "9bZkp7q19f0", "https://captions.example", code, code, is_generated, [])
            for code in language_codes
        }

    return TranscriptList("9bZkp7q19f0", by_language_code(manual, False), by_language_code(generated, True), [])


@pytest.mark.parametrize(
    ("manual", "generated", "expected"),
    [
        ([], ["ko"], ("ko", True)),
        (["de", "ko"], ["ko"], ("ko", False)),
        (["de", "ko"], [], ("de", False)),
        (["de", "en"], ["ko"], ("en", False)),
        (["ar", "en-GB"], ["ko"], ("en-GB", False)),
    ],
)
def test_omitted_language_falls_back_to_the_spoken_language(manual, generated, expected):
    def fetch_transcript(transcript: Transcript, preserve_formatting: bool = False) -> tuple[str, bool]:
        return transcript.language_code, transcript.is_generated

    with (
        patch(
            "tool.youtube_transcript_scraper.YouTubeTranscriptApi.list",
            return_value=available_transcripts(manual, generated),
        ),
        patch.object(Transcript, "fetch", fetch_transcript),
    ):
        assert YouTubeTranscriptTool._fetch_transcript("9bZkp7q19f0", None) == expected


def test_youtube_transcript_tool_no_transcript():
    mock_api_key = "mock_api_key"
    mock_video_url = "https://www.youtube.com/watch?v=9bZkp7q19f0"

    with patch(
        "tool.youtube_transcript_scraper.YouTubeTranscriptApi.list",
        return_value=available_transcripts(manual=[], generated=["ko"]),
    ):
        youtube_transcript_tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key=mock_api_key))
        input_schema = YouTubeTranscriptToolInputSchema(video_url=mock_video_url, language="en")

        with pytest.raises(Exception) as excinfo:
            youtube_transcript_tool.run(input_schema)

        assert "Failed to fetch transcript" in str(excinfo.value)


def test_youtube_transcript_tool_transcripts_disabled():
    mock_api_key = "mock_api_key"
    mock_video_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    with patch(
        FETCH_TARGET,
        autospec=True,
        side_effect=TranscriptsDisabled("dQw4w9WgXcQ"),
    ):
        youtube_transcript_tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key=mock_api_key))
        input_schema = YouTubeTranscriptToolInputSchema(video_url=mock_video_url)

        with pytest.raises(Exception) as excinfo:
            youtube_transcript_tool.run(input_schema)

        assert "Failed to fetch transcript" in str(excinfo.value)


def test_fetch_video_metadata_no_items():
    mock_api_key = "mock_api_key"

    with patch("tool.youtube_transcript_scraper.build") as mock_build:
        mock_youtube = MagicMock()
        mock_build.return_value = mock_youtube
        mock_youtube.videos().list().execute.return_value = {"items": []}

        youtube_transcript_tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key=mock_api_key))

        with pytest.raises(Exception) as excinfo:
            youtube_transcript_tool.fetch_video_metadata("dQw4w9WgXcQ")

        assert "No metadata found for video" in str(excinfo.value)


@pytest.mark.parametrize(
    "video_url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "http://youtube.com/watch?feature=shared&v=dQw4w9WgXcQ&t=30#comments",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://music.youtube.com/watch?v=dQw4w9WgXcQ&list=RDAMVM",
        "https://WWW.YouTube.COM/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=share-token&t=30",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
        "https://www.youtube.com/embed/dQw4w9WgXcQ?start=30",
        "https://www.youtube.com/embed/dQw4w9WgXcQ/",
        "https://www.youtube.com/live/dQw4w9WgXcQ?feature=share",
        "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
        "youtube.com/watch?v=dQw4w9WgXcQ&t=30",
        "youtu.be/dQw4w9WgXcQ",
        "youtube.com/watch?v=dQw4w9WgXcQ&next=https://example.com",
        "HTTPS://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "  https://youtu.be/dQw4w9WgXcQ  ",
        "dQw4w9WgXcQ",
    ],
)
def test_extract_video_id(video_url):
    assert YouTubeTranscriptTool.extract_video_id(video_url) == "dQw4w9WgXcQ"


def test_extract_video_id_keeps_underscores_and_hyphens():
    assert YouTubeTranscriptTool.extract_video_id("https://www.youtube.com/watch?v=aB_12-xyZ09") == "aB_12-xyZ09"


@pytest.mark.parametrize(
    "video_url",
    [
        "",
        "not a URL",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "example.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.example.com/watch?v=dQw4w9WgXcQ",
        "https://example.com/?next=https://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com@elsewhere.example/watch?v=dQw4w9WgXcQ",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "//www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQextra",
        "https://www.youtube.com/watch?v=dQw4w9WgXc!",
        "https://www.youtube.com/watch?v=&v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/",
        "https://youtu.be/",
        "https://youtu.be/dQw4w9WgXcQ/extra",
        "https://www.youtube.com/embed/dQw4w9WgXcQ/extra",
        "https://www.youtube-nocookie.com/watch?v=dQw4w9WgXcQ",
        "https://[invalid/watch?v=dQw4w9WgXcQ",
    ],
)
def test_extract_video_id_rejects_unsupported_input(video_url):
    with pytest.raises(ValueError, match="Invalid YouTube video URL or ID"):
        YouTubeTranscriptTool.extract_video_id(video_url)


def test_unsupported_video_url_does_not_call_external_services():
    tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key="mock_api_key"))
    with patch(FETCH_TARGET) as mock_fetch, patch("tool.youtube_transcript_scraper.build") as mock_build:
        with pytest.raises(ValueError, match="Invalid YouTube video URL or ID"):
            tool.run(YouTubeTranscriptToolInputSchema(video_url="https://example.com/watch?v=dQw4w9WgXcQ"))
        mock_fetch.assert_not_called()
        mock_build.assert_not_called()


@pytest.mark.parametrize(
    "snippets, api_duration, expected",
    [
        ([(0, 2), (120, 2)], "PT5M", 300.0),
        ([(0, 10), (5, 10)], "PT10S", 10.0),
        ([(0, 2)], "PT40S", 40.0),
        ([], "PT2M", 120.0),
        ([(0, 2)], "P1DT2H3M4.5S", 93784.5),
        ([], "PT0S", 0.0),
        ([], "P0D", 0.0),
    ],
)
def test_duration_comes_from_video_details(snippets, api_duration, expected):
    transcript = FetchedTranscript(
        snippets=[FetchedTranscriptSnippet(text="caption", start=start, duration=duration) for start, duration in snippets],
        video_id="dQw4w9WgXcQ",
        language="English",
        language_code="en",
        is_generated=False,
    )
    with patch(FETCH_TARGET, return_value=transcript), patch("tool.youtube_transcript_scraper.build") as mock_build:
        mock_build.return_value.videos.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "snippet": {"title": "Example", "channelTitle": "Channel", "publishedAt": "2026-01-01T00:00:00Z"},
                    "contentDetails": {"duration": api_duration},
                }
            ]
        }
        tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key="test-key"))
        result = tool.run(YouTubeTranscriptToolInputSchema(video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ"))

    assert result.duration == expected
    mock_build.return_value.videos.return_value.list.assert_called_once_with(part="snippet,contentDetails", id="dQw4w9WgXcQ")


@pytest.mark.parametrize("content_details", [{}, {"duration": None}, {"duration": "not-a-duration"}])
def test_missing_video_duration_is_not_replaced_with_caption_lengths(content_details):
    with (
        patch(FETCH_TARGET, return_value=fetched_rick_astley_transcript()),
        patch("tool.youtube_transcript_scraper.build") as mock_build,
    ):
        mock_build.return_value.videos.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "snippet": {"title": "Example", "channelTitle": "Channel", "publishedAt": "2026-01-01T00:00:00Z"},
                    "contentDetails": content_details,
                }
            ]
        }
        tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key="test-key"))
        with pytest.raises(ValueError):
            tool.run(YouTubeTranscriptToolInputSchema(video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ"))


@pytest.mark.parametrize("content_details", [None, {}, {"duration": None}, {"duration": "not-a-duration"}])
def test_fetch_video_metadata_does_not_require_valid_duration(content_details):
    item = {"snippet": {"title": "Example", "channelTitle": "Channel", "publishedAt": "2026-01-01T00:00:00Z"}}
    if content_details is not None:
        item["contentDetails"] = content_details
    with patch("tool.youtube_transcript_scraper.build") as mock_build:
        mock_build.return_value.videos().list().execute.return_value = {"items": [item]}
        tool = YouTubeTranscriptTool(YouTubeTranscriptToolConfig(api_key="test-key"))
        metadata = tool.fetch_video_metadata("dQw4w9WgXcQ")
    assert metadata.id == "dQw4w9WgXcQ"
    assert metadata.title == "Example"
    assert metadata.channel == "Channel"


if __name__ == "__main__":
    pytest.main([__file__])
