# Connect an MCP Server

An MCP server offers tools to any program that speaks the Model Context Protocol. `fetch_mcp_tools` and `fetch_mcp_tools_async` turn each of them into a typed tool class, so you call it like any other tool from the [Tools guide](tools.md).

A server without a login only needs its address:

```python
from atomic_agents.connectors.mcp import fetch_mcp_tools

tools = fetch_mcp_tools("http://localhost:6969")
```

A server that wants a key gets an `MCPConnection` in place of the address. `MCPConnection` is newer than 2.17.0. On 2.17.0 or older, open the session yourself, as the last part of this page shows.

## A server on the web that wants a key

This one searches the web through [Tavily's hosted server](https://docs.tavily.com/documentation/mcp):

```python
import os

from atomic_agents.connectors.mcp import MCPConnection, fetch_mcp_tools

tavily = MCPConnection(
    url="https://mcp.tavily.com/mcp/",
    headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
)
tools = {tool.mcp_tool_name: tool for tool in fetch_mcp_tools(tavily)}

search_tool = tools["tavily_search"]()
question = search_tool.input_schema(tool_name="tavily_search", query="What is the Model Context Protocol?")
print(search_tool.run(question).model_dump_json(indent=2))
```

The tools keep the connection and sign in again on every call. `fetch_mcp_resources`, `fetch_mcp_prompts`, `fetch_mcp_attributes_with_schema` and the `_async` versions take an `MCPConnection` in the same place.

- Most servers read the key from `Authorization: Bearer ...`. Some want another header, such as `X-API-Key`. Their own documentation says which.
- Does your token expire? Pass a function as `headers`. It's called for every new connection, so it can return a fresh token: `headers=lambda: {"Authorization": f"Bearer {current_token()}"}`.
- `MCPConnection` doesn't open a browser for you to log in. Get the token first, then pass it.
- For an old server that only speaks SSE, add `sse=True`.

## A server on your own computer that wants a key

A server that you start with a command doesn't see your environment variables. The MCP package passes on a short list only, such as `PATH`. Give it the key by name in `env`:

```python
import os

from atomic_agents.connectors.mcp import MCPConnection, fetch_mcp_tools

tavily = MCPConnection(
    command=["npx", "-y", "tavily-mcp"],
    env={"TAVILY_API_KEY": os.environ["TAVILY_API_KEY"]},
)
print([tool.mcp_tool_name for tool in fetch_mcp_tools(tavily)])
```

`command` can also be one string, `"npx -y tavily-mcp"`. `working_directory` sets the folder it starts in.

## When it goes wrong

Fetching raises an `MCPConnectionError` that names the cause:

```python
from atomic_agents.connectors.mcp import MCPConnection, MCPConnectionError, fetch_mcp_tools

try:
    tools = fetch_mcp_tools(MCPConnection(url="http://localhost:1"))
except MCPConnectionError as error:
    print(error)
```

| What happened | The message says |
| --- | --- |
| No key | `wants a login (401)` |
| Wrong or expired key | `doesn't accept this login (401)` |
| The key isn't allowed to do this | `refused access (403)` |
| Nothing at that address | `isn't there`, or `has nothing at this address (404)` |
| The command doesn't exist | `can't be started` |
| The server quit | `stopped before it answered` |
| No answer in time | `didn't answer within 60 seconds` |
| The server points to another host | `sends you on to ...`. Your headers don't go along |

A tool that fails while you call it raises a `RuntimeError` with the same message in it, and the `MCPConnectionError` as its `__cause__`.

Connecting and one call together may take 60 seconds. Pass `timeout=300` for slow tools.

**Some servers let you in with a wrong key.** Tavily's does: you still get the list of tools, and `run` raises nothing, because the server doesn't mark its refusal as an error. You see this instead of search results:

```json
{
  "error": "Search failed",
  "status": 401,
  "detail": {"error": "Unauthorized: missing or invalid API key."}
}
```

So a list of tools is no proof that your key works. Make one small call and read what comes back.

## Keep your key out of sight

An `MCPConnection` never shows its headers, its environment variables, or the path and query of its address, not when you print it and not in its errors. When a server repeats your key in an error, you read `***` there. Only plain lowercase words in the path of an address, like `/database`, stay readable. A password inside a longer value, such as `postgres://user:password@host` in `env`, isn't recognised when the server repeats just that password.

Put the key in a header and not in the address, even when the server allows both. The packages below Atomic Agents write whole addresses to their logs, and an answer they can't read as it came in. For a local server, use `env` and not an argument in the command: other programs can read those arguments, and errors don't hide them.

## Open the session yourself

Do this to keep one connection open for many calls, or on version 2.17.0 and older. You open the session with the key in its headers, and hand it over as `client_session`:

```python
import asyncio
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from atomic_agents.connectors.mcp import fetch_mcp_tools_async

ADDRESS = "https://mcp.tavily.com/mcp/"


async def search(question: str) -> str:
    headers = {"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"}
    async with streamablehttp_client(ADDRESS, headers=headers) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            tools = {tool.mcp_tool_name: tool for tool in await fetch_mcp_tools_async(client_session=session)}
            search_tool = tools["tavily_search"]()
            answer = await search_tool.arun(search_tool.input_schema(tool_name="tavily_search", query=question))
            return answer.model_dump_json(indent=2)


print(asyncio.run(search("What is the Model Context Protocol?")))
```

- The tools use this one session, so call them inside the `async with` blocks. After that the connection is closed.
- Use `arun` there. `run` can't work on a session that lives in the same event loop.
- The address is used exactly as you write it, so give the complete one, `/mcp` included.
- `fetch_mcp_resources_async` and `fetch_mcp_prompts_async` take the same `client_session`.

Errors come from the MCP package here. A server that refuses you gives an `ExceptionGroup` that says `unhandled errors in a TaskGroup (1 sub-exception)`. The cause is at the bottom of the traceback: `httpx.HTTPStatusError: Client error '401 Unauthorized' for url ...`. You can catch it with `except*`:

```python
import httpx

try:
    print(asyncio.run(search("What is the Model Context Protocol?")))
except* httpx.HTTPStatusError:
    print("The server refused the key")
```

A local server gets its key through `StdioServerParameters`:

```python
from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(
    command="npx",
    args=["-y", "tavily-mcp"],
    env={"TAVILY_API_KEY": os.environ["TAVILY_API_KEY"]},
)


async def list_tools() -> list[str]:
    async with stdio_client(SERVER) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            tools = await fetch_mcp_tools_async(client_session=session)
            return [tool.mcp_tool_name for tool in tools]


print(asyncio.run(list_tools()))
```
