import asyncio
import hashlib
import os
import sys
import threading

import pytest
from aiohttp import web
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.nano_account import (  # noqa: E402
    MAX_RAW,
    RAW_PER_XNO,
    NanoAccountTool,
    NanoAccountToolConfig,
    NanoAccountToolInputSchema,
    NanoAccountToolOutputSchema,
    parse_raw,
    raw_to_xno,
    validate_nano_address,
)


# The burn account (public key of 32 zero bytes) and the genesis account, both public and well known.
BURN = "nano_1111111111111111111111111111111111111111111111111111hifc8npp"
GENESIS = "nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"
ALPHABET = "13456789abcdefghijkmnopqrstuwxyz"


def encode_account(public_key: bytes, prefix: str = "nano_") -> str:
    """Independent encoder used to build test addresses: 4 zero bits + key, then the reversed Blake2b-40 checksum."""
    key_bits = int.from_bytes(public_key, "big")
    checksum = int.from_bytes(hashlib.blake2b(public_key, digest_size=5).digest()[::-1], "big")
    body = "".join(ALPHABET[(key_bits >> (5 * i)) & 31] for i in reversed(range(52)))
    body += "".join(ALPHABET[(checksum >> (5 * i)) & 31] for i in reversed(range(8)))
    return prefix + body


class NodeStub:
    """A local HTTP server that answers Nano JSON-RPC requests from a table, and records what it was sent."""

    def __init__(self, answers):
        self.answers = answers
        self.requests = []
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    async def _handle(self, request):
        body = await request.json()
        self.requests.append(body)
        answer = self.answers.get(body.get("account"), {"error": "Account not found"})
        if isinstance(answer, web.StreamResponse):
            return answer
        if isinstance(answer, str):
            return web.Response(text=answer, content_type="application/json")
        return web.json_response(answer)

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        app = web.Application()
        app.router.add_post("/", self._handle)
        self.runner = web.AppRunner(app)
        self.loop.run_until_complete(self.runner.setup())
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        self.loop.run_until_complete(site.start())
        self.port = site._server.sockets[0].getsockname()[1]
        self.ready.set()
        self.loop.run_forever()

    def __enter__(self):
        self.thread.start()
        self.ready.wait(5)
        return f"http://127.0.0.1:{self.port}/"

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


def run_tool(url, accounts):
    tool = NanoAccountTool(NanoAccountToolConfig(node_url=url))
    return tool.run(NanoAccountToolInputSchema(accounts=accounts))


# --- addresses ---


def test_known_addresses_are_valid():
    assert validate_nano_address(BURN) == BURN
    assert validate_nano_address(GENESIS) == GENESIS
    assert validate_nano_address("xrb_" + GENESIS[len("nano_") :]).startswith("xrb_")


def test_encoder_round_trips_known_addresses():
    assert encode_account(bytes(32)) == BURN
    for seed in (b"\x01", b"\x02", b"\xff"):
        assert validate_nano_address(encode_account(seed * 32))


@pytest.mark.parametrize(
    "address",
    [
        "",
        GENESIS.replace("nano_", "xno_"),
        GENESIS[:-1],  # too short
        GENESIS + "1",  # too long
        GENESIS[:-1] + ("1" if GENESIS[-1] != "1" else "3"),  # checksum typo
        GENESIS[:10] + ("1" if GENESIS[10] != "1" else "3") + GENESIS[11:],  # key typo
        GENESIS[:-1] + "0",  # 0 is not in the alphabet
        GENESIS.upper(),
        "nano_" + "z" + BURN[6:],  # first character sets padding bits above the 256-bit key
    ],
)
def test_invalid_addresses_are_refused(address):
    with pytest.raises(ValueError):
        validate_nano_address(address)


def test_input_schema_refuses_a_bad_address_before_any_request():
    with pytest.raises(ValidationError):
        NanoAccountToolInputSchema(accounts=[BURN, GENESIS[:-1] + "x"])
    with pytest.raises(ValidationError):
        NanoAccountToolInputSchema(accounts=[])


# --- amounts ---


def test_raw_to_xno_is_exact():
    assert RAW_PER_XNO == 10**30
    assert raw_to_xno(0) == "0"
    assert raw_to_xno(RAW_PER_XNO) == "1"
    assert raw_to_xno(RAW_PER_XNO * 3 // 2) == "1.5"
    assert raw_to_xno(10**24) == "0.000001"
    assert raw_to_xno(1) == "0." + "0" * 29 + "1"
    assert raw_to_xno(MAX_RAW) == "340282366.920938463463374607431768211455"
    assert raw_to_xno(133248297 * RAW_PER_XNO + 1) == "133248297." + "0" * 29 + "1"
    with pytest.raises(ValueError):
        raw_to_xno(-1)


@pytest.mark.parametrize("value", [None, 5, 1.5, "", "-1", "1.5", "1e30", " 1", "١٢", str(MAX_RAW + 1)])
def test_parse_raw_refuses_malformed_amounts(value):
    with pytest.raises(ValueError):
        parse_raw(value)


def test_parse_raw_accepts_the_full_range():
    assert parse_raw("0") == 0
    assert parse_raw(str(MAX_RAW)) == MAX_RAW


# --- node calls ---


def test_reads_balance_and_receivable_from_the_node():
    answers = {
        GENESIS: {"balance": str(2 * RAW_PER_XNO), "pending": "0", "receivable": str(10**24)},
        BURN: {"balance": "0", "pending": str(RAW_PER_XNO // 2), "receivable": str(RAW_PER_XNO // 2)},
    }
    with NodeStub(answers) as url:
        output = run_tool(url, [GENESIS, BURN])

    assert isinstance(output, NanoAccountToolOutputSchema)
    assert output.failures == []
    genesis, burn = output.balances
    assert (genesis.account, genesis.balance_raw, genesis.balance_xno) == (GENESIS, str(2 * RAW_PER_XNO), "2")
    assert (genesis.receivable_raw, genesis.receivable_xno) == (str(10**24), "0.000001")
    assert (burn.balance_xno, burn.receivable_xno) == ("0", "0.5")


def test_sends_one_account_balance_action_per_account():
    stub = NodeStub({BURN: {"balance": "0", "receivable": "0"}})
    with stub as url:
        run_tool(url, [BURN])
    assert stub.requests == [{"action": "account_balance", "account": BURN}]


def test_older_nodes_pending_field_is_read():
    with NodeStub({BURN: {"balance": "7", "pending": "3"}}) as url:
        (balance,) = run_tool(url, [BURN]).balances
    assert (balance.balance_raw, balance.receivable_raw) == ("7", "3")


def test_a_failed_account_is_reported_while_others_succeed():
    with NodeStub({GENESIS: {"balance": "1", "receivable": "0"}}) as url:
        output = run_tool(url, [GENESIS, BURN])
    assert [b.account for b in output.balances] == [GENESIS]
    assert len(output.failures) == 1
    assert output.failures[0].account == BURN
    assert "Account not found" in output.failures[0].error


@pytest.mark.parametrize(
    "answer, reason",
    [
        ({"balance": "1.5", "receivable": "0"}, "decimal string"),
        ({"balance": 10, "receivable": "0"}, "decimal string"),
        ({"balance": "1"}, "decimal string"),
        ({"balance": str(MAX_RAW + 1), "receivable": "0"}, "128-bit"),
        ("[1, 2]", "not a JSON object"),
        ("not json", ""),
        (web.Response(status=503, reason="Service Unavailable"), "HTTP 503"),
    ],
)
def test_malformed_node_answers_are_failures_not_zero(answer, reason):
    with NodeStub({BURN: answer, GENESIS: {"balance": "0", "receivable": "0"}}) as url:
        output = run_tool(url, [GENESIS, BURN])
    assert [b.account for b in output.balances] == [GENESIS]
    assert output.failures[0].account == BURN
    assert reason in output.failures[0].error


def test_raises_when_every_lookup_fails():
    with NodeStub({}) as url:
        with pytest.raises(Exception, match="Account not found"):
            run_tool(url, [BURN])


def test_unreachable_node_raises():
    with NodeStub({}) as url:
        pass  # the server is stopped, so the port is closed
    with pytest.raises(Exception, match="request failed"):
        run_tool(url, [BURN])


# --- configuration ---


def test_no_default_node(monkeypatch):
    monkeypatch.delenv("NANO_NODE_URL", raising=False)
    tool = NanoAccountTool(NanoAccountToolConfig())
    with pytest.raises(ValueError, match="No Nano node configured"):
        tool.run(NanoAccountToolInputSchema(accounts=[BURN]))


def test_node_url_from_environment(monkeypatch):
    with NodeStub({BURN: {"balance": "0", "receivable": "0"}}) as url:
        monkeypatch.setenv("NANO_NODE_URL", url)
        output = NanoAccountTool().run(NanoAccountToolInputSchema(accounts=[BURN]))
    assert output.balances[0].balance_raw == "0"


@pytest.mark.parametrize("url", ["127.0.0.1:7076", "ftp://node.example", "http://", "http://host:0/"])
def test_bad_node_url_is_refused(url, monkeypatch):
    with pytest.raises(ValidationError):
        NanoAccountToolConfig(node_url=url)
    monkeypatch.setenv("NANO_NODE_URL", url)
    with pytest.raises(ValueError, match="node_url must be"):
        NanoAccountTool().run(NanoAccountToolInputSchema(accounts=[BURN]))
