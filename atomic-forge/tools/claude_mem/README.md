# Claude-Mem Tool

## Overview
Persistent, project-isolated memory tool for Atomic Agents powered by [Claude-Mem](https://github.com/thedotmack/claude-mem) (`Apache-2.0`). Supports Claude-Mem's 3-step progressive disclosure workflow (`search` -> `timeline` -> `get_observations`) and opt-in durable saving (`save`) against the local Claude-Mem worker HTTP API (`http://127.0.0.1:37777`, zero API key required for local SQLite/FTS5 reads).

For MCP-based agents, Claude-Mem also exposes local stdio MCP (`npx -y claude-mem@17.18.1 mcp`) and hosted Streamable HTTP MCP (`https://cmem.ai/api/mcp` with OAuth 2.1 PKCE + RFC 7591 DCR).

## Prerequisites and Dependencies
- Python 3.12 or later
- `atomic-agents`
- `pydantic`
- `requests`
- Optional local worker: `npx claude-mem install` (starts worker on `http://127.0.0.1:37777`)

## Installation
1. Use the Atomic Assembler CLI: run `atomic` and pick `claude_mem`.
2. Or copy the `tool/` folder directly into your project.

## Configuration
- `base_url`: Local Claude-Mem worker URL (default `http://127.0.0.1:37777`).
- `project`: Required project scope for strict per-project isolation (can also be passed per call or via `CLAUDE_MEM_PROJECT`).
- `token`: Optional loopback worker auth token (falls back to `CLAUDE_MEM_TOKEN`), sent via `X-Claude-Mem-Token` and `Authorization: Bearer`.
- `timeout`: Request timeout in seconds (default `10.0`).

## Input & Output Structure

### Input Schema (`ClaudeMemToolInputSchema`)
- `call`: `"health" | "recall" | "search" | "timeline" | "get_observations" | "save"`
- `project`: Optional per-call project override (non-empty required for all calls except `health`).
- `query`: Search query for `recall`, `search`, or `timeline` (mutually exclusive with `anchor`).
- `anchor`: Integer observation ID for `timeline` (mutually exclusive with `query`).
- `ids`: Integer observation IDs for `get_observations`.
- `depth_before` / `depth_after`: Timeline window bounds (default `2`).
- `limit`: Max observations to return (1–50, default `8`).
- `obs_type`: Optional observation type filter for `search`.
- `text`, `title`, `metadata`: Fields for opt-in `save` (`<private>...</private>` blocks and secret tokens are redacted before upload).
- `include_timeline`: Whether `recall` fetches timeline context before batch observation lookup (default `True`).

### Output Schema (`ClaudeMemToolOutputSchema`)
- `call`: Executed operation name.
- `project`: Effective project scope used.
- `available`: `True` when the worker responded cleanly; `False` on offline/validation errors.
- `ids`: Discovered or fetched observation IDs.
- `observations`: Normalized `ClaudeMemObservationSchema` items.
- `timeline_text`: Timeline text envelope when requested.
- `saved`: Save outcome when `call == "save"`.
- `error`: Human-readable error message when `available` is `False` or saving was skipped.

## Usage

```python
from tool.claude_mem import (
    ClaudeMemContextProvider,
    ClaudeMemTool,
    ClaudeMemToolConfig,
    ClaudeMemToolInputSchema,
)

tool = ClaudeMemTool(config=ClaudeMemToolConfig(project="my-app"))

# 3-step progressive disclosure recall
recalled = tool.run(ClaudeMemToolInputSchema(call="recall", query="auth decision", limit=5))
for obs in recalled.observations:
    print(f"[#{obs.id}] {obs.title}: {obs.text}")

# Optional non-blocking context provider injection
provider = ClaudeMemContextProvider(project="my-app")
provider.update(recalled.observations)
```

## Error Handling
- Missing or blank `project` fails closed before making any HTTP call (`available=False`, `error` populated).
- Passing both `anchor` and `query` to `timeline` fails closed before making any HTTP call.
- When the local worker is offline or times out, `run()` / `run_async()` returns `available=False` with a descriptive `error` instead of raising.

## Contributing
PRs welcome — see the main repo `CONTRIBUTING.md`.

## License
Same as the main Atomic Agents project (`MIT`).
