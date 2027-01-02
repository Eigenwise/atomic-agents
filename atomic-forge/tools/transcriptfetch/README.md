# TranscriptFetch Tool

## Overview
Gets the transcript of a video through the [TranscriptFetch](https://transcriptfetch.com) API. The tool accepts a YouTube, TikTok or Instagram URL, a YouTube video id, or a direct audio or video file URL, and returns the transcript text, timed segments and basic video metadata (title, channel, duration, language). Requires a TranscriptFetch API key.

## Prerequisites and Dependencies
- Python 3.12 or later
- `atomic-agents`
- `pydantic`
- `aiohttp`
- A TranscriptFetch API key from [transcriptfetch.com/dashboard/api-keys](https://transcriptfetch.com/dashboard/api-keys), set as `TRANSCRIPTFETCH_API_KEY` or passed in the config. New accounts get 50 free credits.

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `transcriptfetch`.
2. Or copy the `tool/` folder directly into your project.

## Configuration
- `api_key` (`SecretStr`, a plain string is accepted): TranscriptFetch API key. Falls back to the `TRANSCRIPTFETCH_API_KEY` environment variable when empty. It is only sent in the `Authorization` header and is hidden in the config's `repr`.
- `base_url` (str): API base URL (default `https://transcriptfetch.com`).
- `timeout` (float): HTTP timeout in seconds for each request (default 60).
- `poll_interval` (float): seconds between status checks when a long transcription is still running (default 3).
- `max_wait` (float): longest time in seconds to wait for a long transcription (default 300).

## Input & Output Structure

### Input Schema
- `video` (str): YouTube, TikTok or Instagram URL, a YouTube video id, or a direct audio or video file URL.
- `mode` (str): `captions` or `auto`. `captions` only reads existing captions and never pays for audio transcription. `auto` (default) transcribes the audio with AI when a video has no captions.
- `language` (str, optional): preferred language code, for example `en`.
- `timestamps` (bool): `True` (default) returns timed segments. `False` returns only the plain text.

### Output Schema
- `text` (str): the full transcript.
- `segments` (list): timed pieces, each with `start` (seconds), `duration` (seconds) and `text`. Empty when `timestamps` is `False`.
- `language`, `source` (for example `captions`), `video_id`, `url`, `platform`, `title`, `channel`, `duration` (seconds): optional metadata.

## Usage

```python
from tool.transcriptfetch import TranscriptFetchTool, TranscriptFetchToolConfig, TranscriptFetchToolInputSchema

tool = TranscriptFetchTool(config=TranscriptFetchToolConfig(api_key="your-transcriptfetch-api-key"))

output = tool.run(TranscriptFetchToolInputSchema(
    video="https://www.youtube.com/watch?v=jNQXAC9IVRw",
    mode="captions",
))

print(output.title, output.language)
print(output.text)
```

`run_async` is also available for use inside an event loop.

## Errors
The tool raises `TranscriptFetchError` (with `status` and `code` attributes) when the API returns an error: 401 for a missing or rejected key, 402 when the account is out of credits, and any other error with the API's `error.code` and message. Failed requests are not charged. A missing key raises `ValueError` before any request is made.

Long transcriptions return `202` with a `poll_url`. The tool polls it every `poll_interval` seconds until the job is `completed` or `failed`, and raises `TranscriptFetchError` if `max_wait` passes first. A 429, 502, 503 or 504 while polling does not end the job: the tool waits (for `Retry-After` seconds when the API sends it) and asks again, within `max_wait`.

The request and response formats are documented at [transcriptfetch.com/docs](https://transcriptfetch.com/docs).

## Contributing
PRs welcome. See the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project.
