"""The code in the MCP connection guide, against servers on this computer that want a key."""

import asyncio
import json
import os

from document_examples import REPOSITORY, python_blocks
import httpx
from key_server import COMMAND, KEY, WRONG_KEY, serving, shop_behind_a_key
from mcp import ClientSession
import pytest

from atomic_agents.connectors.mcp import fetch_mcp_tools_async

GUIDE = REPOSITORY / "docs" / "guides" / "mcp-servers.md"
PROGRAM, SCRIPT = COMMAND


def run_block(section: str, position: int, replacements: dict[str, str], names: dict | None = None) -> dict:
    """Run one block of a section, with the hosted server replaced by a local one."""
    code = python_blocks(GUIDE, section)[position]
    for written, local in replacements.items():
        assert written in code
        code = code.replace(written, local)
    names = {} if names is None else names
    exec(compile(code, str(GUIDE), "exec"), names)
    return names


def shop_at(address: str) -> dict[str, str]:
    return {"https://mcp.tavily.com": address, "tavily_search": "stock_level", "query=": "product="}


@pytest.mark.asyncio
async def test_a_connection_signs_in_on_the_web(monkeypatch, capsys):
    monkeypatch.setenv("TAVILY_API_KEY", KEY)
    async with serving(shop_behind_a_key()) as address:
        await asyncio.to_thread(run_block, "A server on the web that wants a key", 0, shop_at(address))
    assert json.loads(capsys.readouterr().out) == {"result": "3 of What is the Model Context Protocol? left"}


def test_a_connection_gives_a_local_server_its_key(monkeypatch, capsys):
    monkeypatch.setenv("TAVILY_API_KEY", KEY)
    run_block("A server on your own computer that wants a key", 0, {'["npx", "-y", "tavily-mcp"]': repr(COMMAND)})
    assert "stock_level" in capsys.readouterr().out


def test_a_failure_is_printed_in_words(capsys):
    run_block("When it goes wrong", 0, {})
    assert "isn't there" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_session_of_your_own_signs_in_on_the_web(monkeypatch, capsys):
    async with serving(shop_behind_a_key()) as address:
        monkeypatch.setenv("TAVILY_API_KEY", KEY)
        names = await asyncio.to_thread(run_block, "Open the session yourself", 0, shop_at(address))
        assert json.loads(capsys.readouterr().out) == {"result": "3 of What is the Model Context Protocol? left"}

        monkeypatch.setenv("TAVILY_API_KEY", WRONG_KEY)
        with pytest.raises(ExceptionGroup) as refused:
            await names["search"]("bolts")
        assert refused.group_contains(httpx.HTTPStatusError, match="401 Unauthorized")
        await asyncio.to_thread(run_block, "Open the session yourself", 1, {}, names)
        assert capsys.readouterr().out == "The server refused the key\n"


def test_a_session_of_your_own_gives_a_local_server_its_key(monkeypatch, capsys):
    monkeypatch.setenv("TAVILY_API_KEY", KEY)
    names = {"asyncio": asyncio, "os": os, "ClientSession": ClientSession, "fetch_mcp_tools_async": fetch_mcp_tools_async}
    run_block("Open the session yourself", 2, {'"npx"': repr(PROGRAM), '["-y", "tavily-mcp"]': repr([SCRIPT])}, names)
    assert names["SERVER"].env == {"TAVILY_API_KEY": KEY}
    assert "stock_level" in capsys.readouterr().out
