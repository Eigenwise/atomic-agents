import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit
from pydantic import Field, BaseModel, TypeAdapter
from datetime import datetime, timedelta

from googleapiclient.discovery import build
from googleapiclient.http import build_http
from youtube_transcript_api import (
    FetchedTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig

VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")
SHARE_LINK_HOST = "youtu.be"
YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"})
PRIVACY_EMBED_HOSTS = frozenset({"youtube-nocookie.com", "www.youtube-nocookie.com"})
VIDEO_PATH_PREFIXES = frozenset({"shorts", "embed", "live"})
INVALID_VIDEO_URL_MESSAGE = (
    "Invalid YouTube video URL or ID. Use a watch, youtu.be, shorts, embed or live URL, or an 11-character video ID."
)


################
# INPUT SCHEMA #
################
class YouTubeTranscriptToolInputSchema(BaseIOSchema):
    """
    Tool for fetching the transcript of a YouTube video using the YouTube Transcript API.
    Returns the transcript with text, start time, and duration.
    """

    video_url: str = Field(
        ...,
        description=(
            "The YouTube video to fetch the transcript for: a watch, youtu.be, Shorts, embed or live URL "
            "(with or without https://), or a bare 11-character video ID."
        ),
    )
    language: Optional[str] = Field(
        None,
        description=(
            "Language code for the transcript (e.g., 'en' for English). "
            "When omitted, English is used if available, otherwise the spoken language or another available one."
        ),
    )


#################
# OUTPUT SCHEMA #
#################
class VideoMetadata(BaseModel):
    """Schema for YouTube video metadata."""

    id: str = Field(..., description="The YouTube video ID.")
    title: str = Field(..., description="The title of the YouTube video.")
    channel: str = Field(..., description="The name of the YouTube channel.")
    published_at: datetime = Field(..., description="The publication date and time of the video.")


class YouTubeTranscriptToolOutputSchema(BaseIOSchema):
    """
    Output schema for the YouTubeTranscriptTool. Contains the transcript text, duration, comments, and metadata.
    """

    transcript: str = Field(..., description="Transcript of the YouTube video.")
    duration: float = Field(..., description="Duration of the YouTube video in seconds.")
    comments: List[str] = Field(default_factory=list, description="Comments on the YouTube video.")
    metadata: VideoMetadata = Field(..., description="Metadata of the YouTube video.")


#################
# CONFIGURATION #
#################
class YouTubeTranscriptToolConfig(BaseToolConfig):
    api_key: str = Field(
        description="YouTube API key for fetching video metadata.",
        default=os.getenv("YOUTUBE_API_KEY"),
    )


#####################
# MAIN TOOL & LOGIC #
#####################
class YouTubeTranscriptTool(BaseTool[YouTubeTranscriptToolInputSchema, YouTubeTranscriptToolOutputSchema]):
    """
    Tool for fetching the transcript of a YouTube video using the YouTube Transcript API.

    Attributes:
        input_schema (YouTubeTranscriptToolInputSchema): The schema for the input data.
        output_schema (YouTubeTranscriptToolOutputSchema): The schema for the output data.
    """

    input_schema = YouTubeTranscriptToolInputSchema
    output_schema = YouTubeTranscriptToolOutputSchema

    def __init__(self, config: YouTubeTranscriptToolConfig):
        """
        Initializes the YouTubeTranscriptTool.

        Args:
            config (YouTubeTranscriptToolConfig): Configuration for the tool.
        """
        super().__init__(config)
        self.api_key = config.api_key

    def run(self, params: YouTubeTranscriptToolInputSchema) -> YouTubeTranscriptToolOutputSchema:
        """
        Runs the YouTubeTranscriptTool with the given parameters.

        Args:
            params (YouTubeTranscriptToolInputSchema): The input parameters for the tool, adhering to the input schema.

        Returns:
            YouTubeTranscriptToolOutputSchema: The output of the tool, adhering to the output schema.

        Raises:
            ValueError: If the video URL or ID is not a supported form.
            Exception: If fetching the transcript fails.
        """
        video_id = self.extract_video_id(params.video_url)
        try:
            fetched_transcript = self._fetch_transcript(video_id, params.language)
        except (NoTranscriptFound, TranscriptsDisabled) as e:
            raise Exception(f"Failed to fetch transcript for video '{video_id}': {str(e)}")

        transcripts = fetched_transcript.to_raw_data()
        transcript_text = " ".join([transcript["text"] for transcript in transcripts])
        metadata, video = self._fetch_video_details(video_id)
        duration = video.get("contentDetails", {}).get("duration")
        if not isinstance(duration, str) or not duration.startswith("P"):
            raise ValueError(f"No valid video duration found for video '{video_id}'")
        total_duration = TypeAdapter(timedelta).validate_python(duration).total_seconds()

        return YouTubeTranscriptToolOutputSchema(
            transcript=transcript_text,
            duration=total_duration,
            comments=[],
            metadata=metadata,
        )

    @staticmethod
    def _fetch_transcript(video_id: str, language: Optional[str]) -> FetchedTranscript:
        """Fetches the transcript in the given language, or in English or the spoken language when none is given."""
        transcript_api = YouTubeTranscriptApi()
        if language:
            return transcript_api.fetch(video_id, languages=[language])
        try:
            return transcript_api.fetch(video_id)
        except NoTranscriptFound:
            # fetch() only looks for plain "en". YouTube generates captions in the spoken language, so that one goes first.
            transcripts = transcript_api.list(video_id)
            spoken_languages = [transcript.language_code for transcript in transcripts if transcript.is_generated]
            all_languages = [transcript.language_code for transcript in transcripts]
            regional_english = [code for code in all_languages if code.startswith("en-")]
            return transcripts.find_transcript(regional_english + spoken_languages + all_languages).fetch()

    @staticmethod
    def extract_video_id(url: str) -> str:
        """
        Extracts the video ID from a watch, youtu.be, Shorts, embed or live URL, or returns a bare ID as is.

        Args:
            url (str): A YouTube video URL, with or without a scheme, or an 11-character video ID.

        Returns:
            str: The extracted video ID.

        Raises:
            ValueError: If the value is not a supported YouTube URL or a video ID.
        """
        value = url.strip()
        video_id = value if VIDEO_ID_PATTERN.fullmatch(value) else YouTubeTranscriptTool._video_id_from_url(value)
        if not VIDEO_ID_PATTERN.fullmatch(video_id):
            raise ValueError(INVALID_VIDEO_URL_MESSAGE)
        return video_id

    @staticmethod
    def _video_id_from_url(url: str) -> str:
        """Returns the part of the URL that should hold the video ID, or an empty string for an unsupported URL."""
        has_web_scheme = url.lower().startswith(("http://", "https://"))
        try:
            parsed = urlsplit(url if has_web_scheme else f"https://{url}")
        except ValueError:
            return ""

        path_segments = parsed.path.strip("/").split("/")
        if parsed.hostname == SHARE_LINK_HOST and len(path_segments) == 1:
            return path_segments[0]
        if parsed.hostname in YOUTUBE_HOSTS:
            if path_segments == ["watch"]:
                return parse_qs(parsed.query, keep_blank_values=True).get("v", [""])[0]
            if len(path_segments) == 2 and path_segments[0] in VIDEO_PATH_PREFIXES:
                return path_segments[1]
        if parsed.hostname in PRIVACY_EMBED_HOSTS and len(path_segments) == 2 and path_segments[0] == "embed":
            return path_segments[1]
        return ""

    def fetch_video_metadata(self, video_id: str) -> VideoMetadata:
        """
        Fetches metadata for a YouTube video.

        Args:
            video_id (str): The YouTube video ID.

        Returns:
            VideoMetadata: The metadata of the video.

        Raises:
            Exception: If no metadata is found for the video.
        """
        metadata, _ = self._fetch_video_details(video_id)
        return metadata

    def _fetch_video_details(self, video_id: str) -> Tuple[VideoMetadata, Dict[str, Any]]:
        """Fetch metadata and the raw video item in a single API request."""
        youtube = build("youtube", "v3", http=build_http())
        try:
            request = youtube.videos().list(part="snippet,contentDetails", id=video_id)
            # A key in the address would stand in the text of every HttpError.
            request.headers["X-Goog-Api-Key"] = self.api_key or ""
            response = request.execute()
        finally:
            youtube.close()

        if not response["items"]:
            raise Exception(f"No metadata found for video '{video_id}'")

        video = response["items"][0]
        video_info = video["snippet"]
        metadata = VideoMetadata(
            id=video_id,
            title=video_info["title"],
            channel=video_info["channelTitle"],
            published_at=datetime.fromisoformat(video_info["publishedAt"]),
        )
        return metadata, video


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":
    from rich.console import Console
    from dotenv import load_dotenv

    load_dotenv()

    rich_console = Console()
    api_key = os.getenv("YOUTUBE_API_KEY")
    search_tool_instance = YouTubeTranscriptTool(config=YouTubeTranscriptToolConfig(api_key=api_key))

    search_input = YouTubeTranscriptTool.input_schema(video_url="https://www.youtube.com/watch?v=t1e8gqXLbsU", language="en")

    output = search_tool_instance.run(search_input)
    rich_console.print(output)
