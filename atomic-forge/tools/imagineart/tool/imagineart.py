import asyncio
import os
import time
from typing import List, Literal, Optional
from urllib.parse import urlsplit

import requests
from pydantic import Field, field_validator

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig

DEFAULT_MODELS = {"image": "imagineart-2.0", "video": "happy-wan"}
COMPLETED_STATUSES = {"completed", "succeeded", "success"}
FAILED_STATUSES = {"failed", "error", "cancelled", "canceled"}


class ImagineArtError(Exception):
    """A request or response problem, worded so it can be handed back to an agent."""

    def __init__(self, message: str, generation_id: Optional[str] = None):
        super().__init__(message)
        self.generation_id = generation_id


################
# INPUT SCHEMA #
################
class ImagineArtToolInputSchema(BaseIOSchema):
    """
    Generates an image or a video from a text prompt with ImagineArt. The generation runs in the
    background on ImagineArt's side; this tool submits it, waits for it to finish, and returns the
    URL of the finished image or video. Needs an ImagineArt API key (paid credits).
    """

    prompt: str = Field(..., description="What to generate, described in plain words.")
    kind: Literal["image", "video"] = Field(
        "image", description="'image' for a still image (the default), 'video' for a short video clip."
    )
    model: Optional[str] = Field(
        None,
        description="ImagineArt model ID. Defaults to 'imagineart-2.0' for images and 'happy-wan' for video.",
    )
    aspect_ratio: Optional[str] = Field(
        None, description="Optional aspect ratio such as '1:1', '16:9' or '9:16'. Supported values depend on the model."
    )
    duration: Optional[int] = Field(
        None, ge=2, le=45, description="Video length in seconds (2 to 45). Only sent for video generations."
    )

    @field_validator("prompt", "model", "aspect_ratio")
    @classmethod
    def reject_blank(cls, value: Optional[str]) -> Optional[str]:
        """A blank value fails here rather than as a paid API error later."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank: leave it out instead")
        return value if value is None else value.strip()


####################
# OUTPUT SCHEMA(S) #
####################
class ImagineArtToolOutputSchema(BaseIOSchema):
    """Output of the ImagineArt tool."""

    kind: str = Field(..., description="What was generated: 'image' or 'video'.")
    model: str = Field(..., description="The model the generation was submitted to.")
    generation_id: Optional[str] = Field(None, description="ImagineArt's ID for the generation, once submitted.")
    status: Optional[str] = Field(None, description="The generation's final status, e.g. 'completed'.")
    urls: List[str] = Field(
        default_factory=list,
        description="URLs of the finished image(s) or video. These are signed and temporary; download to keep.",
    )
    error: Optional[str] = Field(None, description="Error message when the generation failed.")


#################
# CONFIGURATION #
#################
class ImagineArtToolConfig(BaseToolConfig):
    """Configuration for the ImagineArtTool."""

    api_key: Optional[str] = Field(
        None, description="ImagineArt API key. Falls back to the IMAGINE_API_KEY environment variable."
    )
    base_url: str = Field(default="https://api.imagine.art/v1", description="ImagineArt API base URL (HTTPS only).")
    timeout: float = Field(default=30.0, ge=1.0, le=120.0, description="HTTP request timeout in seconds.")
    poll_interval: float = Field(default=3.0, ge=0.1, le=60.0, description="Seconds between status checks.")
    poll_timeout: float = Field(
        default=600.0, ge=1.0, le=1800.0, description="Longest wait for a generation to finish, in seconds."
    )

    @field_validator("base_url")
    @classmethod
    def require_https_host(cls, value: str) -> str:
        """Reject anything but an https:// URL with a host, so the API key is never sent in the clear."""
        base_url = value.strip().rstrip("/")
        try:
            parts = urlsplit(base_url)
            if parts.scheme == "https" and parts.hostname:
                _ = parts.port  # urlsplit defers malformed or out-of-range port checks until this access.
                return base_url
        except ValueError:
            pass
        raise ValueError("base_url must be an https:// URL with a host, e.g. https://api.imagine.art/v1")


###########
# HELPERS #
###########
def error_message(response: requests.Response) -> str:
    """A non-success answer as an agent can act on it, using the API's own error text when it sends one."""
    if 300 <= response.status_code < 400:
        return f"ImagineArt answered with a redirect ({response.status_code}); redirects are not followed."
    try:
        body = response.json()
    except ValueError:
        body = None
    message = ""
    if isinstance(body, dict):
        error = body.get("error") or body.get("message")
        if isinstance(error, dict):
            error = error.get("message")
        if isinstance(error, str):
            message = error.strip()[:300]
    return f"ImagineArt returned {response.status_code}" + (f": {message}" if message else ".")


def result_urls(data: dict) -> List[str]:
    """Finished media URLs from a completed status body ('images'/'videos'/'outputs' lists)."""
    urls = []
    for key in ("images", "videos", "outputs"):
        items = data.get(key)
        if isinstance(items, list):
            for item in items:
                url = item.get("url") if isinstance(item, dict) else item
                if isinstance(url, str) and url:
                    urls.append(url)
    return urls


#####################
# MAIN TOOL & LOGIC #
#####################
class ImagineArtTool(BaseTool[ImagineArtToolInputSchema, ImagineArtToolOutputSchema]):
    """Tool that generates images and videos with ImagineArt, waiting for each generation to finish."""

    def __init__(self, config: ImagineArtToolConfig = ImagineArtToolConfig()):
        super().__init__(config)
        self.api_key = config.api_key or os.getenv("IMAGINE_API_KEY", "")
        self.base_url = config.base_url
        self.timeout = config.timeout
        self.poll_interval = config.poll_interval
        self.poll_timeout = config.poll_timeout

    def request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        """One API call. Redirects are never followed, so the key only ever goes to the configured origin."""
        try:
            response = requests.request(
                method,
                self.base_url + path,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"},
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ImagineArtError(f"Could not reach ImagineArt ({type(error).__name__}).") from None
        if response.status_code not in (200, 202):
            raise ImagineArtError(error_message(response))
        try:
            body = response.json()
        except ValueError:
            raise ImagineArtError("ImagineArt returned a response that is not JSON.") from None
        if not isinstance(body, dict):
            raise ImagineArtError("ImagineArt returned an unexpected response body.")
        data = body.get("data")
        return data if isinstance(data, dict) else body

    def generate(self, params: ImagineArtToolInputSchema) -> ImagineArtToolOutputSchema:
        if not self.api_key:
            raise ImagineArtError("No ImagineArt API key: pass api_key in the tool config or set IMAGINE_API_KEY.")
        model = params.model or DEFAULT_MODELS[params.kind]
        # The API takes model at the top level and every generation field under "input".
        generation_input = {"prompt": params.prompt}
        if params.aspect_ratio:
            generation_input["aspect_ratio"] = params.aspect_ratio
        if params.kind == "video" and params.duration:
            generation_input["duration"] = params.duration
        payload = {"model": model, "input": generation_input}

        submitted = self.request("POST", f"/{params.kind}/generate", payload)
        generation_id = submitted.get("id")
        if not isinstance(generation_id, str) or not generation_id:
            # The job may still have been accepted and billed; never resubmit blindly.
            raise ImagineArtError("ImagineArt accepted the request but returned no generation ID; not resubmitting.")

        deadline = time.monotonic() + self.poll_timeout
        while True:
            data = self.request("GET", f"/generations/{generation_id}/status")
            status = str(data.get("status") or "").lower()
            if status in COMPLETED_STATUSES:
                urls = result_urls(data)
                if not urls:
                    raise ImagineArtError("ImagineArt reported completion but returned no media URL.", generation_id)
                return ImagineArtToolOutputSchema(
                    kind=params.kind, model=model, generation_id=generation_id, status=status, urls=urls
                )
            if status in FAILED_STATUSES:
                detail = data.get("error") or data.get("message")
                if isinstance(detail, dict):
                    detail = detail.get("message")
                suffix = f": {str(detail)[:300]}" if detail else "."
                raise ImagineArtError(f"ImagineArt generation {status}{suffix}", generation_id)
            if time.monotonic() >= deadline:
                raise ImagineArtError(
                    f"ImagineArt generation still {status or 'pending'} after {self.poll_timeout:.0f}s; "
                    f"check generation {generation_id} later instead of resubmitting.",
                    generation_id,
                )
            time.sleep(min(self.poll_interval, max(0.0, deadline - time.monotonic())))

    def run(self, params: ImagineArtToolInputSchema) -> ImagineArtToolOutputSchema:
        model = params.model or DEFAULT_MODELS[params.kind]
        try:
            return self.generate(params)
        except ImagineArtError as error:
            return ImagineArtToolOutputSchema(
                kind=params.kind, model=model, generation_id=error.generation_id, error=str(error)
            )

    async def run_async(self, params: ImagineArtToolInputSchema) -> ImagineArtToolOutputSchema:
        return await asyncio.to_thread(self.run, params)


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console

    console = Console()
    tool = ImagineArtTool()  # reads IMAGINE_API_KEY from the environment

    output = tool.run(
        ImagineArtToolInputSchema(prompt="A lighthouse at dawn, waves breaking on dark rocks", aspect_ratio="16:9")
    )
    console.rule("[bold cyan]ImagineArt image")
    console.print(output.error or output.urls)
