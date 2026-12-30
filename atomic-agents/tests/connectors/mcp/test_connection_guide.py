"""The code in the MCP connection guide, against servers on this computer that want a key."""

import asyncio
import json

from document_examples import REPOSITORY, python_blocks
import httpx
from key_server import COMMAND, KEY, WRONG_KEY, serving, shop_behind_a_key
import pytest

GUIDE = REPOSITORY / "docs" / "guides" / "mcp-servers.md"


def functions_from(section: str, replacements: dict[str, str]) -> dict:
    """Load the first block of a section without the last line, which connects right away."""
    code = python_blocks(GUIDE, section)[0]
    for written, local in replacements.items():
        assert written in code
        code = code.replace(written, local)
    names: dict = {}
    exec(compile(code.rpartition("print(")[0], str(GUIDE), "exec"), names)
    return names


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [KEY, WRONG_KEY])
async def test_the_server_on_the_web_gets_the_key(key, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", key)
    async with serving(shop_behind_a_key()) as address:
        guide = functions_from(
            "A server on the web that wants a key",
            {"https://mcp.tavily.com": address, "tavily_search": "stock_level", "query=": "product="},
        )
        if key == KEY:
            assert json.loads(await guide["search"]("bolts")) == {"result": "3 of bolts left"}
        else:
            with pytest.raises(ExceptionGroup) as refused:
                await guide["search"]("bolts")
            assert refused.group_contains(httpx.HTTPStatusError, match="401 Unauthorized")


def test_the_local_server_gets_the_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", KEY)
    program, script = COMMAND
    guide = functions_from(
        "A server on your own computer that wants a key",
        {'"npx"': repr(program), '["-y", "tavily-mcp"]': repr([script])},
    )

    assert guide["SERVER"].env == {"TAVILY_API_KEY": KEY}
    assert "stock_level" in asyncio.run(guide["list_tools"]())
