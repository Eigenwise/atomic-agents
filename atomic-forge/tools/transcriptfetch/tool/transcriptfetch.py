import asyncio
import contextvars
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Literal, Optional

import aiohttp
from pydantic import Field, SecretStr

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


################
# INPUT SCHEMA #
################
class TranscriptFetchToolInputSchema(BaseIOSchema):
    """
    Get the transcript of a video through the TranscriptFetch API.
    Accepts a YouTube, TikTok or Instagram URL, a YouTube video id, or a direct audio or video file URL.
    Use mode 'captions' to read existing captions only, or 'auto' to also transcribe the audio with AI
    when a video has no captions. Requires a TranscriptFetch API key.
    """

    video: str = Field(
        ...,
        min_length=1,
        description="YouTube, TikTok or Instagram URL, a YouTube video id, or a direct audio or video file URL.",
    )
    mode: Literal["captions", "auto"] = Field(
        default="auto",
        description="'captions' only reads existing captions and never pays for audio transcription. "
        "'auto' transcribes the audio with AI when the video has no captions.",
    )
    language: Optional[str] = Field(default=None, min_length=2, description="Preferred transcript language code, e.g. 'en'.")
    timestamps: bool = Field(
        default=True,
        description="Return timed segments in addition to the text. When false, only the plain text is returned.",
    )


####################
# OUTPUT SCHEMA(S) #
####################
class TranscriptFetchSegment(BaseIOSchema):
    """One timed piece of a transcript."""

    start: float = Field(..., description="Start time in seconds.")
    duration: Optional[float] = Field(default=None, description="Length of the segment in seconds.")
    text: str = Field(..., description="Text spoken in the segment.")


class TranscriptFetchToolOutputSchema(BaseIOSchema):
    """The transcript of a video, with its metadata."""

    text: str = Field(..., description="The full transcript as one string.")
    segments: List[TranscriptFetchSegment] = Field(
        default_factory=list, description="Timed segments. Empty when timestamps is false."
    )
    language: Optional[str] = Field(default=None, description="Language of the transcript.")
    source: Optional[str] = Field(default=None, description="Where the text came from, e.g. 'captions'.")
    video_id: Optional[str] = Field(default=None, description="Platform video id.")
    url: Optional[str] = Field(default=None, description="Canonical URL of the video.")
    platform: Optional[str] = Field(default=None, description="Platform of the video, e.g. 'youtube'.")
    title: Optional[str] = Field(default=None, description="Video title.")
    channel: Optional[str] = Field(default=None, description="Channel or author name.")
    duration: Optional[float] = Field(default=None, description="Video length in seconds.")


#################
# CONFIGURATION #
#################
class TranscriptFetchToolConfig(BaseToolConfig):
    """Configuration for the TranscriptFetchTool."""

    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="TranscriptFetch API key. Falls back to the TRANSCRIPTFETCH_API_KEY environment variable. Hidden in repr.",
    )
    base_url: str = Field(default="https://transcriptfetch.com", description="TranscriptFetch base URL.")
    timeout: float = Field(default=60.0, ge=1.0, description="HTTP request timeout in seconds.")
    poll_interval: float = Field(default=3.0, ge=0.0, description="Seconds between status checks of a long transcription.")
    max_wait: float = Field(default=300.0, ge=0.0, description="Longest time in seconds to wait for a long transcription.")


#####################
# MAIN TOOL & LOGIC #
#####################
class TranscriptFetchError(Exception):
    """The TranscriptFetch API returned an error or an unusable response."""

    def __init__(self, message: str, status: Optional[int] = None, code: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.code = code


class TranscriptFetchTool(BaseTool[TranscriptFetchToolInputSchema, TranscriptFetchToolOutputSchema]):
    """Tool for fetching video transcripts via the TranscriptFetch API."""

    ENDPOINT = "/api/v2/transcripts/video"
    # Answers that say "not now" while a job is being polled. The job itself keeps running on the server.
    BUSY_STATUSES = (429, 502, 503, 504)

    def __init__(self, config: TranscriptFetchToolConfig = TranscriptFetchToolConfig()):
        super().__init__(config)
        self._api_key = SecretStr(config.api_key.get_secret_value() or os.getenv("TRANSCRIPTFETCH_API_KEY", ""))
        self.base_url = config.base_url.rstrip("/")
        self.timeout = config.timeout
        self.poll_interval = config.poll_interval
        self.max_wait = config.max_wait

    @staticmethod
    async def _read_json(response: aiohttp.ClientResponse) -> Dict[str, Any]:
        try:
            data = await response.json(content_type=None)
        except (aiohttp.ContentTypeError, ValueError):
            data = None
        return data if isinstance(data, dict) else {}

    @classmethod
    async def _raise_for_error(cls, response: aiohttp.ClientResponse) -> None:
        body = await cls._read_json(response)
        error = body.get("error")
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        message = error.get("message") or response.reason or "request failed"
        if response.status == 401:
            raise TranscriptFetchError(
                "TranscriptFetch rejected the API key (401). Check TranscriptFetch config api_key or TRANSCRIPTFETCH_API_KEY.",
                status=401,
                code=code,
            )
        if response.status == 402:
            raise TranscriptFetchError(
                "TranscriptFetch account is out of credits (402). Add credits at https://transcriptfetch.com/dashboard.",
                status=402,
                code=code,
            )
        raise TranscriptFetchError(
            f"TranscriptFetch error {response.status} ({code or 'unknown'}): {message}", response.status, code
        )

    @staticmethod
    def _to_output(body: Dict[str, Any]) -> TranscriptFetchToolOutputSchema:
        data = body.get("data") if isinstance(body.get("data"), dict) else body
        if not isinstance(data.get("text"), str) and isinstance(data.get("result"), dict):
            data = data["result"]
        if not isinstance(data.get("text"), str):
            raise TranscriptFetchError("TranscriptFetch returned a response without transcript text.")
        segments = [
            TranscriptFetchSegment(start=s["start"], duration=s.get("duration"), text=s["text"])
            for s in data.get("segments") or []
            if isinstance(s, dict) and "start" in s and isinstance(s.get("text"), str)
        ]
        return TranscriptFetchToolOutputSchema(
            text=data["text"],
            segments=segments,
            language=data.get("language"),
            source=data.get("source"),
            video_id=data.get("video_id"),
            url=data.get("url"),
            platform=data.get("platform"),
            title=data.get("title"),
            channel=data.get("channel"),
            duration=data.get("duration"),
        )

    @staticmethod
    def _retry_after(response: aiohttp.ClientResponse) -> float:
        """Seconds the server asked to wait, or 0 when it sent none (or a date instead of a number)."""
        value = response.headers.get("Retry-After", "").strip()
        return float(value) if value.isdecimal() else 0.0

    async def _poll(self, session: aiohttp.ClientSession, poll_url: str) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_wait
        url = poll_url if poll_url.startswith("http") else f"{self.base_url}{poll_url}"
        while True:
            async with session.get(url) as response:
                if response.status in self.BUSY_STATUSES:
                    wait = max(self.poll_interval, self._retry_after(response))
                    if loop.time() + wait > deadline:
                        await self._raise_for_error(response)
                    await asyncio.sleep(wait)
                    continue
                if response.status != 200:
                    await self._raise_for_error(response)
                body = await self._read_json(response)
            # The job status is at the top level; "data" holds the transcript once it is completed.
            payload = body.get("data") if isinstance(body.get("data"), dict) else {}
            status = body.get("status") or payload.get("status")
            if status == "completed":
                return body
            if status == "failed":
                error = body.get("error") or payload.get("error")
                message = error.get("message") if isinstance(error, dict) else error
                raise TranscriptFetchError(f"TranscriptFetch transcription failed: {message or 'no reason given'}")
            if loop.time() + self.poll_interval > deadline:
                raise TranscriptFetchError(f"TranscriptFetch transcription was still running after {self.max_wait:g} seconds.")
            await asyncio.sleep(self.poll_interval)

    async def run_async(self, params: TranscriptFetchToolInputSchema) -> TranscriptFetchToolOutputSchema:
        api_key = self._api_key.get_secret_value()
        if not api_key:
            raise ValueError(
                "TranscriptFetch API key is missing. Set TranscriptFetchToolConfig.api_key or the TRANSCRIPTFETCH_API_KEY "
                "environment variable."
            )

        payload: Dict[str, Any] = {"video": params.video, "mode": params.mode, "timestamps": params.timestamps}
        if params.language:
            payload["language"] = params.language

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            async with session.post(f"{self.base_url}{self.ENDPOINT}", json=payload) as response:
                if response.status not in (200, 202):
                    await self._raise_for_error(response)
                body = await self._read_json(response)
                status = response.status
            if status == 202:
                job = body.get("data") if isinstance(body.get("data"), dict) else body
                poll_url = job.get("poll_url") or body.get("poll_url")
                if not poll_url:
                    raise TranscriptFetchError("TranscriptFetch accepted the job but returned no poll_url.")
                body = await self._poll(session, poll_url)
        return self._to_output(body)

    def run(self, params: TranscriptFetchToolInputSchema) -> TranscriptFetchToolOutputSchema:
        with ThreadPoolExecutor() as executor:
            return executor.submit(contextvars.copy_context().run, asyncio.run, self.run_async(params)).result()


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from dotenv import load_dotenv
    from rich.console import Console

    load_dotenv()
    console = Console()
    tool = TranscriptFetchTool(config=TranscriptFetchToolConfig(api_key=os.getenv("TRANSCRIPTFETCH_API_KEY", "")))
    output = tool.run(TranscriptFetchToolInputSchema(video="https://www.youtube.com/watch?v=jNQXAC9IVRw", mode="captions"))
    console.print(f"[bold]{output.title}[/bold] ({output.language}, {output.source})")
    console.print(output.text)
