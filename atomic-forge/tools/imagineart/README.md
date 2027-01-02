# ImagineArt Tool

## Overview
Generates images and short videos from a text prompt with [ImagineArt](https://imagine.art). The forge had search, scraping and data tools but nothing that makes media, so an agent that needs a picture for a post, a slide or a product mock has to leave the framework. This tool fills that gap: give it a prompt, it submits the generation, waits for it to finish, and returns the URL of the finished image or video.

ImagineArt generations are asynchronous and paid: each one spends credits from your account, and the returned URLs are signed and temporary, so download anything you want to keep. At the public prices checked on 2026-12-25, the default image model (`imagineart-2.0`) is $0.045 per image and the default video model (`happy-wan`, 720P unless the model default changes) is $0.063 per second, so a 5-second clip is $0.315. Prices can change; check `GET https://api.imagine.art/v1/cost` before generating.

## Prerequisites and Dependencies
- Python 3.12 or later
- An ImagineArt API key in the `IMAGINE_API_KEY` environment variable (or passed in the config)
- `atomic-agents`
- `pydantic`
- `requests`

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `imagineart`.
2. Or copy the `tool/` folder directly into your project.

## Configuration
- `api_key` (str, optional): ImagineArt API key. Falls back to `IMAGINE_API_KEY`.
- `base_url` (str): API base URL (default `https://api.imagine.art/v1`). Must be an `https://` URL with a host, checked when the config is created. Redirects are not followed, so the key only goes to this origin.
- `timeout` (float): HTTP timeout per request in seconds (default 30).
- `poll_interval` (float): seconds between status checks (default 3).
- `poll_timeout` (float): longest wait for a generation to finish in seconds (default 600). On timeout the output keeps the `generation_id`, so you can check that job later instead of paying for a second one.

## Input & Output Structure

### Input Schema
- `prompt` (str): what to generate, in plain words.
- `kind` (str): `image` (default) or `video`.
- `model` (str, optional): ImagineArt model ID. Defaults to `imagineart-2.0` for images and `happy-wan` for video.
- `aspect_ratio` (str, optional): such as `1:1`, `16:9` or `9:16`. Supported values depend on the model.
- `duration` (int, optional): video length in seconds, 2 to 45. Only sent for video.

### Output Schema
- `kind` (str): what was generated.
- `model` (str): the model used.
- `generation_id` (str, optional): ImagineArt's ID for the generation, set once submitted.
- `status` (str, optional): the final status, e.g. `completed`.
- `urls` (list[str]): URLs of the finished image(s) or video.
- `error` (str, optional): set instead of raising when the key is missing, the request fails, the generation fails, or the wait times out.

## Usage

```python
from tool.imagineart import ImagineArtTool, ImagineArtToolInputSchema

tool = ImagineArtTool()  # reads IMAGINE_API_KEY from the environment

image = tool.run(ImagineArtToolInputSchema(
    prompt="A lighthouse at dawn, waves breaking on dark rocks",
    aspect_ratio="16:9",
))
print(image.error or image.urls)

video = tool.run(ImagineArtToolInputSchema(
    prompt="Waves rolling onto a beach at sunset",
    kind="video",
    duration=5,
))
print(video.error or video.urls)
```

## Contributing
PRs welcome. See the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project.
