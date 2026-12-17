import asyncio
import contextvars
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Union
from urllib.parse import urlsplit

import aiohttp
from pydantic import Field, field_validator

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


# Nano amounts are integers in raw. 1 XNO (also written Nano or Mnano) is 10**30 raw, and no balance can exceed the
# 128-bit supply field of a block.
RAW_PER_XNO = 10**30
MAX_RAW = 2**128 - 1

# Nano's base32 alphabet (no 0, 2, l or v) and the two address prefixes a node accepts.
_ALPHABET = "13456789abcdefghijkmnopqrstuwxyz"
_ALPHABET_INDEX = {char: index for index, char in enumerate(_ALPHABET)}
_PREFIXES = ("nano_", "xrb_")


def validate_nano_address(address: str) -> str:
    """Check a Nano account address, including its checksum, and return it unchanged.

    An address is ``nano_`` (or the legacy ``xrb_``) followed by 60 base32 characters: 52 encode the 256-bit public
    key (with 4 leading zero bits) and 8 encode a 5-byte Blake2b checksum of the key, in reverse byte order. A typo
    in an address almost always breaks the checksum, so it is caught here, before any request is sent.

    Raises:
        ValueError: If the prefix, length, alphabet, padding or checksum is wrong.
    """
    prefix = next((p for p in _PREFIXES if address.startswith(p)), None)
    if prefix is None:
        raise ValueError(f"not a Nano address (expected a nano_ or xrb_ prefix): {address!r}")
    body = address[len(prefix) :]
    if len(body) != 60 or any(char not in _ALPHABET_INDEX for char in body):
        raise ValueError(f"not a Nano address (expected 60 base32 characters after the prefix): {address!r}")

    key_bits = 0
    for char in body[:52]:
        key_bits = (key_bits << 5) | _ALPHABET_INDEX[char]
    if key_bits >> 256:
        raise ValueError(f"not a Nano address (the public key padding bits are not zero): {address!r}")
    checksum_bits = 0
    for char in body[52:]:
        checksum_bits = (checksum_bits << 5) | _ALPHABET_INDEX[char]

    expected = hashlib.blake2b(key_bits.to_bytes(32, "big"), digest_size=5).digest()[::-1]
    if checksum_bits.to_bytes(5, "big") != expected:
        raise ValueError(f"not a Nano address (checksum mismatch): {address!r}")
    return address


def parse_raw(value: object) -> int:
    """Read an amount in raw as the node sends it: a decimal string of digits within the 128-bit range.

    Raises:
        ValueError: For anything else (numbers, signs, decimals, empty strings or out-of-range values), so that a
            malformed node answer is reported instead of being read as zero.
    """
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise ValueError(f"expected a decimal string of raw, got {value!r}")
    amount = int(value)
    if amount > MAX_RAW:
        raise ValueError(f"raw amount {value} is larger than the 128-bit maximum")
    return amount


def raw_to_xno(raw: int) -> str:
    """Convert an integer amount in raw to an exact decimal XNO string, without floats ("1.5", "0.000001", "0")."""
    if raw < 0:
        raise ValueError("raw amount must not be negative")
    whole, fraction = divmod(raw, RAW_PER_XNO)
    if not fraction:
        return str(whole)
    return f"{whole}.{fraction:030d}".rstrip("0")


################
# INPUT SCHEMA #
################
class NanoAccountToolInputSchema(BaseIOSchema):
    """
    Look up the balance of one or more Nano (XNO) accounts, and how much has been sent to each account but not yet
    received (pocketed) by it. Use this to check whether a Nano payment to an account has arrived. Read-only: it
    holds no keys and cannot send funds.
    """

    accounts: List[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Nano account addresses to look up, each starting with nano_ (or the legacy xrb_).",
    )

    @field_validator("accounts")
    @classmethod
    def _valid_accounts(cls, accounts: List[str]) -> List[str]:
        for account in accounts:
            validate_nano_address(account)
        return accounts


####################
# OUTPUT SCHEMA(S) #
####################
class NanoAccountBalance(BaseIOSchema):
    """The confirmed balance of one Nano account and the total sent to it that it has not yet received."""

    account: str = Field(..., description="The account address, as given in the input.")
    balance_raw: str = Field(..., description="Confirmed balance in raw (1 XNO = 10^30 raw), as a decimal string.")
    balance_xno: str = Field(..., description="Confirmed balance in XNO, as an exact decimal string.")
    receivable_raw: str = Field(
        ..., description="Total of confirmed send blocks to this account that it has not received yet, in raw."
    )
    receivable_xno: str = Field(..., description="The receivable total in XNO, as an exact decimal string.")


class NanoAccountFailure(BaseIOSchema):
    """An account whose lookup failed while other accounts returned balances."""

    account: str = Field(..., description="The account address whose lookup failed.")
    error: str = Field(..., description="Why it failed, e.g. the node's error message or an HTTP status.")


class NanoAccountToolOutputSchema(BaseIOSchema):
    """Output of the Nano account tool."""

    balances: List[NanoAccountBalance] = Field(..., description="Balances of the accounts that could be looked up.")
    failures: List[NanoAccountFailure] = Field(
        default_factory=list, description="Accounts whose lookup failed, with the reason."
    )


#################
# CONFIGURATION #
#################
class NanoAccountToolConfig(BaseToolConfig):
    """Configuration for the NanoAccountTool."""

    node_url: str = Field(
        default="",
        description=(
            "JSON-RPC URL of the Nano node to ask, e.g. http://127.0.0.1:7076 for your own node. Falls back to the "
            "NANO_NODE_URL environment variable. There is no default node."
        ),
    )
    timeout: float = Field(default=15.0, ge=1.0, le=120.0, description="HTTP request timeout in seconds.")

    @field_validator("node_url")
    @classmethod
    def _valid_node_url(cls, value: str) -> str:
        if value and not _is_http_url(value):
            raise ValueError("node_url must be an http(s) URL with a host")
        return value


def _is_http_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
    except ValueError:
        return False


#####################
# MAIN TOOL & LOGIC #
#####################
class NanoAccountTool(BaseTool[NanoAccountToolInputSchema, NanoAccountToolOutputSchema]):
    """Tool for reading Nano (XNO) account balances and receivable totals from a Nano node's JSON-RPC API."""

    def __init__(self, config: NanoAccountToolConfig = NanoAccountToolConfig()):
        super().__init__(config)
        self.node_url = config.node_url or os.getenv("NANO_NODE_URL", "")
        self.timeout = config.timeout

    @staticmethod
    def _to_balance(account: str, payload: object) -> NanoAccountBalance:
        """Turn one ``account_balance`` answer into a balance, or raise ValueError when its shape is wrong.

        Nodes from V24 on send the receivable total as ``receivable`` and older ones as ``pending``; both are read.
        """
        if not isinstance(payload, dict):
            raise ValueError("unexpected response shape: not a JSON object")
        if "error" in payload:
            raise ValueError(f"node error: {payload['error']}")
        balance = parse_raw(payload.get("balance"))
        receivable = parse_raw(payload["receivable"] if "receivable" in payload else payload.get("pending"))
        return NanoAccountBalance(
            account=account,
            balance_raw=str(balance),
            balance_xno=raw_to_xno(balance),
            receivable_raw=str(receivable),
            receivable_xno=raw_to_xno(receivable),
        )

    async def _lookup(self, session: aiohttp.ClientSession, account: str) -> NanoAccountBalance:
        body: Dict[str, object] = {"action": "account_balance", "account": account}
        try:
            async with session.post(self.node_url, json=body) as resp:
                if resp.status != 200:
                    raise ValueError(f"HTTP {resp.status} {resp.reason or ''}".rstrip())
                payload = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            raise ValueError(f"request failed: {type(error).__name__} {error}".rstrip()) from error
        return self._to_balance(account, payload)

    async def run_async(self, params: NanoAccountToolInputSchema) -> NanoAccountToolOutputSchema:
        """Look up every account concurrently. A failed lookup is reported in ``failures``; if every lookup fails,
        the first error is raised."""
        if not self.node_url:
            raise ValueError("No Nano node configured: set node_url or the NANO_NODE_URL environment variable")
        if not _is_http_url(self.node_url):
            raise ValueError("node_url must be an http(s) URL with a host")

        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            outcomes: List[Union[NanoAccountBalance, BaseException]] = await asyncio.gather(
                *(self._lookup(session, account) for account in params.accounts), return_exceptions=True
            )

        balances: List[NanoAccountBalance] = []
        failures: List[NanoAccountFailure] = []
        first_error: Optional[BaseException] = None
        for account, outcome in zip(params.accounts, outcomes):
            if isinstance(outcome, NanoAccountBalance):
                balances.append(outcome)
                continue
            if not isinstance(outcome, Exception):
                raise outcome
            first_error = first_error or outcome
            failures.append(NanoAccountFailure(account=account, error=str(outcome)))
        if not balances and first_error is not None:
            raise Exception(f"Nano account lookup failed for {params.accounts[0]}: {first_error}") from first_error
        return NanoAccountToolOutputSchema(balances=balances, failures=failures)

    def run(self, params: NanoAccountToolInputSchema) -> NanoAccountToolOutputSchema:
        with ThreadPoolExecutor() as executor:
            return executor.submit(contextvars.copy_context().run, asyncio.run, self.run_async(params)).result()


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":
    from rich.console import Console

    console = Console()
    tool = NanoAccountTool(NanoAccountToolConfig())  # reads NANO_NODE_URL
    output = tool.run(
        NanoAccountToolInputSchema(accounts=["nano_1111111111111111111111111111111111111111111111111111hifc8npp"])
    )
    console.print(output)
