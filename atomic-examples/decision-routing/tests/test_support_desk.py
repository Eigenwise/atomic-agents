"""The support desk on made-up vendor replies: no key, no network, no model."""

import io
import json
from pathlib import Path
import sys

import httpx
import instructor
import pytest
from rich.console import Console

from atomic_agents import DecisionAnswer, DecisionResult


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decision_routing import main as example  # noqa: E402
from decision_routing.triage import Triage, choose_next_step  # noqa: E402

# Per message, keyed by a phrase in it: team probabilities and confidence, urgency,
# frustration level probabilities and confidence, and what the writing agent answers.
REPLIES = {
    "charged twice": ({"billing": 0.97, "technical": 0.03}, 0.94, 0.18, [0.55, 0.41, 0.04], 0.41, "Refund [billing] queued."),
    "error 500": ({"billing": 0.02, "technical": 0.98}, 0.96, 0.94, [0.2, 0.7, 0.1], 0.6, "Try the export again now."),
    "changed my card": ({"billing": 0.58, "technical": 0.42}, 0.16, 0.71, [0.6, 0.38, 0.02], 0.45, "What do you see?"),
    "Third time": ({"billing": 0.88, "technical": 0.12}, 0.76, 0.35, [0.0, 0.08, 0.92], 0.89, "never used"),
}


def reply_for(request: httpx.Request) -> tuple:
    return next(reply for phrase, reply in REPLIES.items() if phrase in request.content.decode())


def typesafe_decision(request: httpx.Request) -> httpx.Response:
    team, team_confidence, urgent, levels, score_confidence, _ = reply_for(request)
    answers = {
        "team": {
            "type": "choice",
            "choice": max(team, key=team.get),
            "confidence": team_confidence,
            "probabilities": team,
        },
        "is_urgent": {"type": "noul", "noul": urgent},
        "frustration": {
            "type": "score",
            "score": sum(level * probability for level, probability in enumerate(levels)),
            "confidence": score_confidence,
            "probabilities": {str(level): probability for level, probability in enumerate(levels)},
        },
    }
    return httpx.Response(200, json={"model": "jev-1.14.0", "answers": answers})


def openai_decision(request: httpx.Request) -> httpx.Response:
    team, team_confidence, urgent, levels, score_confidence, _ = reply_for(request)
    answers = [
        {
            "name": "team",
            "type": "choice",
            "choice": max(team, key=team.get),
            "confidence": team_confidence,
            "probabilities": [{"value": value, "probability": probability} for value, probability in team.items()],
        },
        {"name": "is_urgent", "type": "predicate", "probability": urgent},
        {
            "name": "frustration",
            "type": "score",
            "score": sum(level * probability for level, probability in enumerate(levels)),
            "confidence": score_confidence,
            "probabilities": [
                {"value": level, "label": str(level), "probability": probability} for level, probability in enumerate(levels)
            ],
        },
    ]
    return httpx.Response(200, json={"id": "decision", "model": "gpt-6-luna", "answers": answers})


def written_answer(request: httpx.Request) -> httpx.Response:
    tool_name = json.loads(request.content)["tools"][0]["function"]["name"]
    arguments = json.dumps({"chat_message": reply_for(request)[-1]})
    tool_call = {"id": "call", "type": "function", "function": {"name": tool_name, "arguments": arguments}}
    choice = {"index": 0, "message": {"role": "assistant", "tool_calls": [tool_call]}, "finish_reason": "tool_calls"}
    return httpx.Response(
        200, json={"id": "chat", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
    )


@pytest.fixture
def requests_sent(monkeypatch):
    """Point every client the example builds at the fake replies and record what it sends."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "api.typesafe.ai":
            return typesafe_decision(request)
        if request.url.path == "/v1/decisions":
            return openai_decision(request)
        return written_answer(request)

    real_from_provider = instructor.from_provider

    def from_provider_on_fake_replies(model, **kwargs):
        http_client = httpx.Client(transport=httpx.MockTransport(respond))
        return real_from_provider(model, api_key="unused-test-key", http_client=http_client, **kwargs)

    monkeypatch.setattr(instructor, "from_provider", from_provider_on_fake_replies)
    monkeypatch.setattr(example, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    return requests


@pytest.mark.parametrize(
    "typesafe_key, decision_url",
    [
        ("unused-test-key", "https://api.typesafe.ai/v1/systemone"),
        (None, "https://api.openai.com/v1/decisions"),
    ],
)
def test_the_four_messages_each_take_their_next_step(monkeypatch, capsys, requests_sent, typesafe_key, decision_url):
    if typesafe_key:
        monkeypatch.setenv("TYPESAFE_API_KEY", typesafe_key)

    example.main()

    printed = capsys.readouterr().out
    double_charge, failed_export, changed_card, angry_customer = (
        printed.split(message.chat_message[:20])[1] for message in example.MESSAGES
    )
    assert "billing: Refund [billing] queued." in double_charge.split("Every export")[0]
    assert "technical: Try the export again now." in failed_export.split("My account")[0]
    assert "ask_the_customer: What do you see?" in changed_card.split("Third time")[0]
    assert "To a person" in angry_customer

    decision_urls = [str(request.url) for request in requests_sent if "chat/completions" not in request.url.path]
    assert decision_urls == [decision_url] * 4
    written = [request.content.decode() for request in requests_sent if "chat/completions" in request.url.path]
    assert len(written) == 3
    assert r"\"is_urgent\":true" in written[1]
    assert r"\"is_urgent\":false" in written[0]


def test_the_writing_agents_turn_reasoning_off(requests_sent):
    example.main()

    written = [json.loads(request.content) for request in requests_sent if "chat/completions" in request.url.path]
    assert [request["reasoning_effort"] for request in written] == ["none"] * 3


def test_as_likely_urgent_as_not_is_not_urgent(monkeypatch, requests_sent):
    team, team_confidence, _, *frustration_and_answer = REPLIES["charged twice"]
    monkeypatch.setitem(REPLIES, "charged twice", (team, team_confidence, 0.5, *frustration_and_answer))
    monkeypatch.setattr(example, "MESSAGES", example.MESSAGES[:1])

    example.main()

    assert r"\"is_urgent\":false" in requests_sent[-1].content.decode()


def test_an_answer_never_carries_an_earlier_customers_message(monkeypatch, requests_sent):
    first = example.MESSAGES[0]
    second = first.model_copy(update={"chat_message": "I was charged twice as well, for another account."})
    monkeypatch.setattr(example, "MESSAGES", [first, second])

    example.main()

    second_answer_request = requests_sent[-1].content.decode()
    assert "for another account" in second_answer_request
    assert first.chat_message not in second_answer_request


def test_a_message_with_square_brackets_is_printed_as_written(monkeypatch, capsys, requests_sent):
    message = example.MESSAGES[1].model_copy(update={"chat_message": "[/api/export] gives error 500."})
    monkeypatch.setattr(example, "MESSAGES", [message])

    example.main()

    assert "[/api/export] gives error 500." in capsys.readouterr().out


def test_every_option_is_printed_with_its_probability(capsys, requests_sent):
    example.main()

    double_charge = capsys.readouterr().out.split("Refund")[0]
    for option, probability in [
        ("billing", "0.97"),
        ("technical", "0.03"),
        ("true", "0.18"),
        ("false", "0.82"),
        ("Calm", "0.55"),
        ("Annoyed", "0.41"),
        ("Angry", "0.04"),
    ]:
        assert any(option in line and probability in line for line in double_charge.splitlines()), option
    assert "confidence 0.94" in double_charge
    assert "confidence 0.41" in double_charge
    assert double_charge.count("confidence") == 2


def test_the_printout_survives_a_console_without_block_characters(monkeypatch, requests_sent):
    redirected = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(example, "console", Console(file=redirected, width=100))

    example.main()

    redirected.flush()
    assert b"###" in redirected.buffer.getvalue()


@pytest.mark.parametrize(
    "team_probability, frustration, frustration_confidence, next_step",
    [
        (0.74, 0.0, 1.0, "ask_the_customer"),
        (0.75, 0.0, 1.0, "let_the_team_answer"),
        (0.99, 1.49, 1.0, "let_the_team_answer"),
        (0.99, 1.5, 0.49, "let_the_team_answer"),
        (0.99, 1.5, 0.50, "hand_to_a_person"),
        (0.74, 1.5, 0.49, "ask_the_customer"),
        (0.74, 1.5, 0.50, "hand_to_a_person"),
    ],
)
def test_next_step_on_both_sides_of_each_limit(team_probability, frustration, frustration_confidence, next_step):
    result = DecisionResult(
        output=Triage(team="billing", is_urgent=0.1, frustration=frustration),
        answers={
            "team": DecisionAnswer({"billing": team_probability, "technical": 1 - team_probability}, confidence=0.5),
            "frustration": DecisionAnswer({}, confidence=frustration_confidence),
        },
        raw={},
    )

    assert choose_next_step(result) == next_step


def test_a_missing_openai_key_stops_with_one_line_that_names_it(monkeypatch, requests_sent):
    monkeypatch.delenv("OPENAI_API_KEY")

    with pytest.raises(SystemExit) as stopped:
        example.main()

    assert "OPENAI_API_KEY" in str(stopped.value)
    assert "\n" not in str(stopped.value)
    assert requests_sent == []
