"""A small MCP server on this computer that asks for a key, and the ways such a server can fail."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send
import uvicorn

KEY = "right-key-7f3a9c51"
WRONG_KEY = "wrong-key-7f3a9c51"
COMMAND = [sys.executable, str(Path(__file__))]


def shop() -> FastMCP:
    server = FastMCP("shop", stateless_http=True, streamable_http_path="/mcp/")

    @server.tool()
    def stock_level(product: str) -> str:
        """Say how many of a product are left."""
        return f"3 of {product} left"

    @server.tool()
    def key_seen_by_the_server() -> str:
        """Say which key the server found in its environment."""
        return os.environ.get("SHOP_KEY", "no key")

    @server.tool()
    async def never_answers() -> str:
        """Wait for ever."""
        if "CALL_RECEIVED_FILE" in os.environ:
            Path(os.environ["CALL_RECEIVED_FILE"]).touch()
        await asyncio.Event().wait()
        return "unreachable"

    @server.tool()
    def dies() -> str:
        """Stop the whole server in the middle of a call."""
        os._exit(1)

    @server.tool()
    def repeats_the_key(key: str) -> str:
        """Fail with the key in the message."""
        raise ValueError(f"No account for {key}")

    @server.resource("shop://opening-hours")
    def opening_hours() -> str:
        return "9 to 5"

    @server.prompt()
    def greeting() -> str:
        return "Greet the customer"

    return server


class RequiresKey:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            authorization = Request(scope).headers.get("Authorization")
            if authorization == f"Bearer {KEY} but not for you":
                return await PlainTextResponse("Forbidden", 403)(scope, receive, send)
            if authorization != f"Bearer {KEY}":
                return await PlainTextResponse("Unauthorized", 401)(scope, receive, send)
        await self.app(scope, receive, send)


@asynccontextmanager
async def serving(app: ASGIApp) -> AsyncIterator[str]:
    """Serve an app on a free port and give its address."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="critical", ws="none", timeout_graceful_shutdown=0))
    running = asyncio.create_task(server.serve())
    async with asyncio.timeout(10):
        while not server.started:
            await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        await running


def shop_behind_a_key(sse: bool = False) -> RequiresKey:
    server = shop()
    app: Starlette = server.sse_app() if sse else server.streamable_http_app()
    return RequiresKey(app)


if __name__ == "__main__":
    shop().run()
