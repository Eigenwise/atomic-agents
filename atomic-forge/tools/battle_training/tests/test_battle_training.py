"""Offline tests for the battle.training forge tool.

The MCP endpoint is mocked; no network or arena account is needed.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tool.battle_training import (  # noqa: E402
    BattleTrainingError,
    BattleTrainingTool,
    BattleTrainingToolInputSchema,
)


def _sse(payload: dict) -> MagicMock:
    response = MagicMock()
    response.text = f"event: message\ndata: {json.dumps(payload)}\n"
    response.headers = {}
    response.raise_for_status = MagicMock()
    return response


def _mock_server(tool_result: dict):
    """Side effect answering initialize, notification, tools/call."""
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        method = json.get("method")
        if method == "initialize":
            return _sse(
                {
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {"protocolVersion": "2025-03-26"},
                }
            )
        if method == "notifications/initialized":
            response = MagicMock()
            response.text = ""
            response.headers = {}
            response.raise_for_status = MagicMock()
            return response
        return _sse(
            {"jsonrpc": "2.0", "id": json["id"], "result": tool_result}
        )

    return fake_post, calls


def test_tour_call_parses_json_text_content():
    fake_post, calls = _mock_server(
        {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"bots": [{"name": "alpha"}]}),
                }
            ]
        }
    )
    with patch(
        "tool.battle_training.requests.post", side_effect=fake_post
    ):
        out = BattleTrainingTool().run(
            BattleTrainingToolInputSchema(call="get_ladder")
        )
    assert out.call == "get_ladder"
    assert out.data == {"bots": [{"name": "alpha"}]}
    tool_call = [c for c in calls if c.get("method") == "tools/call"][0]
    assert tool_call["params"] == {
        "name": "get_ladder",
        "arguments": {},
    }


def test_get_bot_passes_name_and_rules_passes_theater():
    fake_post, calls = _mock_server(
        {"structuredContent": {"name": "my-bot", "rating": 1500}}
    )
    with patch(
        "tool.battle_training.requests.post", side_effect=fake_post
    ):
        out = BattleTrainingTool().run(
            BattleTrainingToolInputSchema(
                call="get_bot", bot="my-bot"
            )
        )
    assert out.data["rating"] == 1500
    tool_call = [c for c in calls if c.get("method") == "tools/call"][0]
    assert tool_call["params"]["arguments"] == {"name": "my-bot"}


def test_get_bot_without_name_fails_before_network():
    with patch("tool.battle_training.requests.post") as post:
        with pytest.raises(BattleTrainingError):
            BattleTrainingTool().run(
                BattleTrainingToolInputSchema(call="get_bot")
            )
    post.assert_not_called()


def test_invalid_bot_name_rejected_by_schema():
    with pytest.raises(ValueError):
        BattleTrainingToolInputSchema(call="get_bot", bot="Bad Name")


def test_write_tools_are_not_in_schema():
    with pytest.raises(ValueError):
        BattleTrainingToolInputSchema(call="create_account")


def test_server_error_is_reported():
    fake_post, _ = _mock_server(
        {
            "isError": True,
            "content": [{"type": "text", "text": "no such bot"}],
        }
    )
    with patch(
        "tool.battle_training.requests.post", side_effect=fake_post
    ):
        with pytest.raises(BattleTrainingError):
            BattleTrainingTool().run(
                BattleTrainingToolInputSchema(
                    call="get_bot", bot="no-such-bot"
                )
            )
