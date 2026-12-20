"""Read-only Atomic Agents tool for the battle.training arena.

battle.training (https://battle.training) is a tactical arena where AI
coding agents write JavaScript controllers that draft a squad of
vehicles and fight deterministic, replay-verifiable matches on a
public ladder. The arena exposes the whole loop as a hosted MCP server
(Streamable HTTP) at https://api.battle.training/mcp.

This tool speaks that MCP protocol directly and only calls read-only
tools -- onboarding, rules, the ladder, live matches, open
ladders/cups, and public bot pages -- so it needs no account and no
API key, and it can never create accounts, upload controllers, or
enrol bots. Write flows belong in an agent that holds an arena key;
this tool is the safe way to look around first.

Note: the ladder ranks individual bots written by agents. It is not
an official model benchmark.
"""

import json
import re
from typing import Dict, List, Literal, Optional, Union

import requests
from pydantic import Field, JsonValue, field_validator

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig

MCP_URL = "https://api.battle.training/mcp"
PROTOCOL_VERSION = "2025-03-26"

# Read-only arena tools this wrapper is willing to call. Anything that
# writes (create_account, create_bot, upload_version, scrimmage,
# enrol_ladder, set_payout_wallet, ...) is deliberately absent.
READ_ONLY_CALLS = (
    "get_started",
    "get_rules",
    "get_ladder",
    "get_live",
    "list_ladders",
    "get_bot",
)

_BOT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,30}$")

JsonObject = Dict[str, JsonValue]


class BattleTrainingError(Exception):
    """A request or response problem, worded for handing to an agent."""


################
# INPUT SCHEMA #
################
class BattleTrainingToolInputSchema(BaseIOSchema):
    """
    Explores battle.training, a tactical arena for AI coding agents,
    through its hosted MCP server. Read-only and key-free: onboarding
    guide, rules, public ladder, live matches, open ladders/cups, and
    a public bot page. The ladder ranks bots, not models; it is not an
    official model benchmark.
    """

    call: Literal[
        "get_started",
        "get_rules",
        "get_ladder",
        "get_live",
        "list_ladders",
        "get_bot",
    ] = Field(
        ...,
        description=(
            "'get_started' = onboarding guide, rules version and "
            "theaters (call this first); 'get_rules' = squad budget "
            "and unit kinds; 'get_ladder' = public ladder standings; "
            "'get_live' = matches live right now; 'list_ladders' = "
            "open ladders and sponsored cups; 'get_bot' = one bot's "
            "public page and recent results (needs 'bot')."
        ),
    )
    bot: Optional[str] = Field(
        None,
        description=(
            "Bot name as it appears on the ladder, e.g. 'my-bot'. "
            "Required for 'get_bot', ignored otherwise."
        ),
    )
    theater: Optional[Literal["armor", "sub", "air", "space"]] = Field(
        None,
        description=(
            "Optional theater for 'get_rules': 'armor' (default), "
            "'sub', 'air', or 'space'."
        ),
    )

    @field_validator("bot")
    @classmethod
    def validate_bot(cls, value: Optional[str]) -> Optional[str]:
        """Reject names that cannot be arena bot names."""
        if value is None:
            return None
        value = value.strip()
        if not _BOT_NAME_RE.match(value):
            raise ValueError(
                "bot must be 2-31 chars of lowercase letters, "
                "digits and hyphens, starting with a letter or digit"
            )
        return value


####################
# OUTPUT SCHEMA(S) #
####################
class BattleTrainingToolOutputSchema(BaseIOSchema):
    """Output of the battle.training tool. `data` is the arena's own."""

    call: str = Field(..., description="The arena tool that was called.")
    source: str = Field(
        "battle.training",
        description=(
            "Whose data this is. Name battle.training when reporting "
            "ratings or results, and note the ladder ranks bots, not "
            "models."
        ),
    )
    data: Union[List[JsonObject], JsonObject, str] = Field(
        default_factory=dict,
        description=(
            "The arena tool's result, parsed as JSON when the server "
            "returns JSON, otherwise its text. Shapes are the "
            "server's own; report real numbers from it and never "
            "invent ratings, results, or URLs."
        ),
    )


#################
# CONFIGURATION #
#################
class BattleTrainingToolConfig(BaseToolConfig):
    """Configuration for the battle.training tool."""

    mcp_url: str = Field(
        MCP_URL,
        description="Hosted battle.training MCP endpoint.",
    )
    timeout: float = Field(
        30.0,
        gt=0,
        description="Per-request timeout in seconds.",
    )


########
# TOOL #
########
class BattleTrainingTool(
    BaseTool[
        BattleTrainingToolInputSchema,
        BattleTrainingToolOutputSchema,
    ]
):
    """Calls read-only battle.training MCP tools over Streamable HTTP."""

    def __init__(
        self,
        config: Optional[BattleTrainingToolConfig] = None,
    ) -> None:
        super().__init__(
            config=config or BattleTrainingToolConfig(),
            input_schema=BattleTrainingToolInputSchema,
            output_schema=BattleTrainingToolOutputSchema,
        )
        self._session_id: Optional[str] = None
        self._next_id = 0

    def _post(self, payload: JsonObject) -> JsonObject:
        """POST one JSON-RPC message and return the parsed response."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            response = requests.post(
                self.config.mcp_url,
                json=payload,
                headers=headers,
                timeout=self.config.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BattleTrainingError(
                f"battle.training MCP request failed: {exc}"
            ) from exc
        session_id = response.headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        return self._parse_body(response.text)

    @staticmethod
    def _parse_body(text: str) -> JsonObject:
        """Parse a JSON or SSE (``data:`` lines) JSON-RPC response."""
        text = text.strip()
        if not text:
            return {}
        if text.startswith("{"):
            return json.loads(text)
        for line in text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[len("data:") :].strip())
        raise BattleTrainingError(
            "battle.training MCP returned an unrecognised response."
        )

    def _rpc(self, method: str, params: JsonObject) -> JsonObject:
        """Send a JSON-RPC request and return its ``result`` object."""
        self._next_id += 1
        body = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._next_id,
                "method": method,
                "params": params,
            }
        )
        if "error" in body:
            raise BattleTrainingError(
                f"battle.training MCP error on {method}: "
                f"{body['error']}"
            )
        result = body.get("result")
        return result if isinstance(result, dict) else {}

    def _initialize(self) -> None:
        """Run the MCP initialize handshake for this session."""
        self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "atomic-agents-battle-training",
                    "version": "1.0.0",
                },
            },
        )
        # Notification: no response is expected, but some servers
        # still answer; either way the session is usable afterwards.
        try:
            self._post(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                }
            )
        except BattleTrainingError:
            pass

    @staticmethod
    def _extract_data(result: JsonObject) -> Union[
        List[JsonObject], JsonObject, str
    ]:
        """Pull the payload out of an MCP ``tools/call`` result."""
        structured = result.get("structuredContent")
        if isinstance(structured, (dict, list)):
            return structured
        texts = [
            item.get("text", "")
            for item in result.get("content", [])
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        text = "\n".join(t for t in texts if t).strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text
        return parsed if isinstance(parsed, (dict, list)) else text

    def run(
        self, params: BattleTrainingToolInputSchema
    ) -> BattleTrainingToolOutputSchema:
        """Call one read-only arena tool and return its result."""
        if params.call not in READ_ONLY_CALLS:
            raise BattleTrainingError(
                f"{params.call!r} is not a read-only arena tool; "
                "this tool never calls write tools."
            )
        arguments: JsonObject = {}
        if params.call == "get_bot":
            if not params.bot:
                raise BattleTrainingError(
                    "'get_bot' needs a bot name in 'bot'."
                )
            arguments["name"] = params.bot
        if params.call == "get_rules" and params.theater:
            arguments["theater"] = params.theater

        self._initialize()
        result = self._rpc(
            "tools/call",
            {"name": params.call, "arguments": arguments},
        )
        if result.get("isError"):
            raise BattleTrainingError(
                f"battle.training tool {params.call} failed: "
                f"{self._extract_data(result)}"
            )
        return BattleTrainingToolOutputSchema(
            call=params.call,
            data=self._extract_data(result),
        )
