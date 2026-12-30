# Connect an MCP Server

An MCP server offers tools to any program that speaks the Model Context Protocol. `fetch_mcp_tools` and `fetch_mcp_tools_async` turn each of them into a typed tool class, so you call it like any other tool from the [Tools guide](tools.md).

A server without a login only needs its address:

```python
from atomic_agents.connectors.mcp import fetch_mcp_tools

tools = fetch_mcp_tools("http://localhost:6969")
```

This page is about the servers that want a key.

## A server on the web that wants a key

Open the session yourself, with the key in its headers, and hand it over as `client_session`. This one searches the web through [Tavily's hosted server](https://docs.tavily.com/documentation/mcp):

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

Four things to know:

- The tools use this one session, so call them inside the `async with` blocks. After that the connection is closed.
- Use `arun` there. `run` can't work on a session that lives in the same event loop.
- The address is used exactly as you write it, so give the complete one, `/mcp` included.
- Most servers read the key from `Authorization: Bearer ...`. Some want another header, such as `X-API-Key`. Their own documentation says which.

Put the key in a header and not in the address, even when the server allows both. Addresses end up in logs.

## How you notice a wrong key

That depends on the server.

**It refuses you when you connect.** You get an `ExceptionGroup` that says `unhandled errors in a TaskGroup (1 sub-exception)`. The cause is at the bottom of the traceback: `httpx.HTTPStatusError: Client error '401 Unauthorized' for url ...`. A 401 means the server wants a login or doesn't accept yours, a 403 means that your key isn't allowed to do this. You can catch it with `except*`:

```python
import httpx

try:
    print(asyncio.run(search("What is the Model Context Protocol?")))
except* httpx.HTTPStatusError:
    print("The server refused the key")
```

**It lets you in and refuses the call.** Tavily's server does this: with a wrong key you still get the list of tools, and only the answer to a call holds the 401. `arun` raises nothing, because the server doesn't mark that answer as an error. You see this instead of search results:

```json
{
  "error": "Search failed",
  "status": 401,
  "detail": {"error": "Unauthorized: missing or invalid API key."}
}
```

A server that does mark it gives you a `RuntimeError` with the server's own text. So a list of tools is no proof that your key works. Make one small call and read what comes back.

## A server on your own computer that wants a key

A server that you start with a command doesn't see your environment variables. The MCP package passes on a short list only, such as `PATH`. Give it the key by name in `env`:

```python
import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from atomic_agents.connectors.mcp import fetch_mcp_tools_async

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

What the server prints about a missing key goes to its error output, so you see it in your own terminal.

## Resources and prompts

`fetch_mcp_resources_async` and `fetch_mcp_prompts_async` take the same `client_session`. You read a resource with `aread` and get a prompt with `agenerate`, inside the same block.
