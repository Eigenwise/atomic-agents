import os
import re
from typing import List, Optional
from urllib.parse import parse_qs, urlsplit

from pydantic import Field, BaseModel
from datetime import datetime

from googleapiclient.discovery import build
from googleapiclient.http import build_http
from youtube_transcript_api import (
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
    language: Optional[str] = Field(None, description="Language code for the transcript (e.g., 'en' for English).")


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
    """
    Configuration for the YouTubeTranscriptTool.

    Attributes:
        languages (List[str]): List of language codes to try when fetching transcripts.
        api_key (Optional[str]): YouTube API key for the video metadata. YOUTUBE_API_KEY when left out.
    """

    languages: List[str] = ["en", "en-US", "en-GB"]
    api_key: Optional[str] = None


#####################
# MAIN TOOL & LOGIC #
#####################
class YouTubeTranscriptTool(BaseTool[YouTubeTranscriptToolInputSchema, YouTubeTranscriptToolOutputSchema]):
    """
    Tool for extracting transcripts from YouTube videos.

    Attributes:
        input_schema (YouTubeTranscriptToolInputSchema): The schema for the input data.
        output_schema (YouTubeTranscriptToolOutputSchema): The schema for the output data.
        languages (List[str]): List of language codes to try when fetching transcripts.
    """

    input_schema = YouTubeTranscriptToolInputSchema
    output_schema = YouTubeTranscriptToolOutputSchema

    def __init__(self, config: YouTubeTranscriptToolConfig = YouTubeTranscriptToolConfig()):
        """
        Initializes the YouTubeTranscriptTool.

        Args:
            config (YouTubeTranscriptToolConfig): Configuration for the tool.
        """
        super().__init__(config)
        self.languages = config.languages
        self.api_key = config.api_key

    def run(self, params: YouTubeTranscriptToolInputSchema) -> YouTubeTranscriptToolOutputSchema:
        """
        Runs the YouTubeTranscriptTool with the given parameters.

        Args:
            params (YouTubeTranscriptToolInputSchema): The input parameters for the tool, adhering to the input schema.

        Returns:
            YouTubeTranscriptToolOutputSchema: The output of the tool, adhering to the output schema.

        Raises:
            Exception: If fetching the transcript fails.
        """
        video_id = self.extract_video_id(params.video_url)
        transcript_api = YouTubeTranscriptApi()
        try:
            if params.language:
                fetched_transcript = transcript_api.fetch(video_id, languages=[params.language])
            else:
                fetched_transcript = transcript_api.fetch(video_id, languages=self.languages)
        except (NoTranscriptFound, TranscriptsDisabled) as e:
            raise Exception(f"Failed to fetch transcript for video '{video_id}': {str(e)}")

        transcripts = fetched_transcript.to_raw_data()
        transcript_text = " ".join([transcript["text"] for transcript in transcripts])
        total_duration = max((transcript["start"] + transcript["duration"] for transcript in transcripts), default=0.0)

        metadata = self.fetch_video_metadata(video_id)

        return YouTubeTranscriptToolOutputSchema(
            transcript=transcript_text,
            duration=total_duration,
            comments=[],
            metadata=metadata,
        )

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
        youtube = build("youtube", "v3", http=build_http())
        try:
            request = youtube.videos().list(part="snippet", id=video_id)
            # A key in the address would stand in the text of every HttpError.
            request.headers["X-Goog-Api-Key"] = self.api_key or os.getenv("YOUTUBE_API_KEY", "")
            response = request.execute()
        finally:
            youtube.close()

        if not response["items"]:
            raise Exception(f"No metadata found for video '{video_id}'")

        video_info = response["items"][0]["snippet"]
        return VideoMetadata(
            id=video_id,
            title=video_info["title"],
            channel=video_info["channelTitle"],
            published_at=datetime.fromisoformat(video_info["publishedAt"]),
        )


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":
    from rich.console import Console
    from dotenv import load_dotenv

    load_dotenv()

    rich_console = Console()
    search_tool_instance = YouTubeTranscriptTool(config=YouTubeTranscriptToolConfig())

    search_input = YouTubeTranscriptTool.input_schema(video_url="https://www.youtube.com/watch?v=t1e8gqXLbsU", language="en")

    output = search_tool_instance.run(search_input)
    rich_console.print(output)
