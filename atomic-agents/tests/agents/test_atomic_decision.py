import asyncio
import json
from collections.abc import Callable
from typing import Annotated, Any, Literal

import httpx
import instructor
import openai
import pytest
from instructor.decisions import Choice, Noul, Score
from instructor.decisions.client import AsyncDecisionsClient, DecisionsClient
from pydantic import BaseModel, Field

from atomic_agents import AtomicDecision, BaseIOSchema, DecisionAnswer, DecisionConfig, DecisionResult

VENDORS = ["typesafe", "openai"]
METHODS = ["run", "run_with_probabilities", "run_async", "run_with_probabilities_async"]


class Question(BaseIOSchema):
    """INPUT DOCSTRING"""

    chat_message: str = Field(..., description="INPUT FIELD DESCRIPTION")


class Route(BaseIOSchema):
    """DECISION DOCSTRING"""

    team: (
        Annotated[Literal["billing"], Choice("Invoices and refunds")]
        | Annotated[Literal["technical"], Choice("Errors and setup")]
    ) = Field(..., description="Which team should answer?")
    is_urgent: Annotated[float, Noul("The customer cannot work.")]
    frustration: Annotated[float, Score("How frustrated is the customer?", levels=["Calm", "Annoyed", "Angry"])]


class Router(AtomicDecision[Question, Route]):
    pass


QUESTION = Question(chat_message="I was charged twice.")


def typesafe_answers() -> dict[str, dict[str, Any]]:
    return {
        "team": {
            "type": "choice",
            "choice": "billing",
            "confidence": 0.82,
            "probabilities": {"billing": 0.91, "technical": 0.09},
        },
        "is_urgent": {"type": "noul", "noul": 0.25},
        "frustration": {
            "type": "score",
            "score": 1.0,
            "confidence": 0.4,
            "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
        },
    }


def openai_answers() -> dict[str, dict[str, Any]]:
    return {
        "team": {
            "name": "team",
            "type": "choice",
            "choice": "billing",
            "confidence": 0.82,
            "probabilities": [{"value": "billing", "probability": 0.91}, {"value": "technical", "probability": 0.09}],
        },
        "is_urgent": {"name": "is_urgent", "type": "predicate", "probability": 0.25},
        "frustration": {
            "name": "frustration",
            "type": "score",
            "score": 1.0,
            "confidence": 0.4,
            "probabilities": [
                {"value": 0, "label": "0", "probability": 0.2},
                {"value": 1, "label": "1", "probability": 0.6},
                {"value": 2, "label": "2", "probability": 0.2},
            ],
        },
    }


ANSWERS = {"typesafe": typesafe_answers, "openai": openai_answers}


def reply_body(vendor: str, answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"model": "test", "answers": answers if vendor == "typesafe" else list(answers.values())}


def replying(vendor: str, answers: dict[str, dict[str, Any]], requests: list[dict[str, Any]] | None = None):
    def handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx.Response(200, json=reply_body(vendor, answers))

    return httpx.MockTransport(handle)


def sync_client(vendor: str, transport: httpx.MockTransport) -> DecisionsClient:
    http_client = httpx.Client(transport=transport)
    if vendor == "typesafe":
        return instructor.from_provider(
            "typesafe/jev-1.14.0", mode=instructor.Mode.DECISIONS, api_key="test", http_client=http_client
        )
    return instructor.from_openai(openai.OpenAI(api_key="test", http_client=http_client), mode=instructor.Mode.DECISIONS)


def async_client(vendor: str, transport: httpx.MockTransport) -> AsyncDecisionsClient:
    http_client = httpx.AsyncClient(transport=transport)
    if vendor == "typesafe":
        return instructor.from_provider(
            "typesafe/jev-1.14.0",
            async_client=True,
            mode=instructor.Mode.DECISIONS,
            api_key="test",
            http_client=http_client,
        )
    return instructor.from_openai(openai.AsyncOpenAI(api_key="test", http_client=http_client), mode=instructor.Mode.DECISIONS)


def call(
    method: str,
    vendor: str,
    answers: dict[str, dict[str, Any]],
    user_input: object = QUESTION,
    requests: list[dict[str, Any]] | None = None,
) -> Route | DecisionResult[Route]:
    is_async = method.endswith("_async")
    build_client: Callable[[str, httpx.MockTransport], DecisionsClient | AsyncDecisionsClient] = (
        async_client if is_async else sync_client
    )
    router = Router(DecisionConfig(client=build_client(vendor, replying(vendor, answers, requests))))
    outcome = getattr(router, method)(user_input)
    return asyncio.run(outcome) if is_async else outcome


@pytest.mark.parametrize("vendor", VENDORS)
def test_pick_and_numbers_read_the_same_from_both_vendors(vendor: str) -> None:
    decision = AtomicDecision[Question, Route](DecisionConfig(client=sync_client(vendor, replying(vendor, ANSWERS[vendor]()))))

    assert decision.run(QUESTION).team == "billing"
    result = decision.run_with_probabilities(QUESTION)

    assert result.output == decision.run(QUESTION)
    assert result.answers == {
        "team": DecisionAnswer({"billing": 0.91, "technical": 0.09}, 0.82),
        "is_urgent": DecisionAnswer({"true": 0.25, "false": 0.75}, None),
        "frustration": DecisionAnswer({"0": 0.2, "1": 0.6, "2": 0.2}, 0.4),
    }
    assert result.raw == reply_body(vendor, ANSWERS[vendor]())


@pytest.mark.parametrize("vendor", VENDORS)
def test_async_methods_give_what_the_sync_ones_give(vendor: str) -> None:
    assert call("run_async", vendor, ANSWERS[vendor]()) == call("run", vendor, ANSWERS[vendor]())
    assert call("run_with_probabilities_async", vendor, ANSWERS[vendor]()) == call(
        "run_with_probabilities", vendor, ANSWERS[vendor]()
    )


@pytest.mark.parametrize("method", METHODS)
def test_a_client_of_the_wrong_kind_names_the_method_to_use(method: str) -> None:
    is_async = method.endswith("_async")
    build_client = sync_client if is_async else async_client
    router = Router(DecisionConfig(client=build_client("typesafe", replying("typesafe", typesafe_answers()))))
    expected = "Use run or run_with_probabilities " if is_async else "Use run_async or run_with_probabilities_async "

    with pytest.raises(TypeError, match=expected) as raised:
        outcome = getattr(router, method)(QUESTION)
        if is_async:
            asyncio.run(outcome)
    assert isinstance(raised.value, AssertionError), "2.17.0 raised an AssertionError"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("wrong_input", ["I was charged twice.", None])
def test_a_wrong_input_says_what_to_pass(method: str, wrong_input: object) -> None:
    with pytest.raises(TypeError, match="Pass a Question, or a dict with its fields: chat_message."):
        call(method, "typesafe", typesafe_answers(), wrong_input)


@pytest.mark.parametrize("method", METHODS)
def test_a_dict_is_the_same_as_its_schema(method: str) -> None:
    from_dict, from_schema = [], []
    call(method, "typesafe", typesafe_answers(), {"chat_message": "I was charged twice."}, from_dict)
    call(method, "typesafe", typesafe_answers(), QUESTION, from_schema)

    assert from_dict == from_schema


@pytest.mark.parametrize("method", METHODS)
def test_an_ordinary_pydantic_model_still_runs_and_warns(method: str) -> None:
    class Complaint(BaseModel):
        chat_message: str

    from_model, from_schema = [], []
    with pytest.warns(FutureWarning, match="Got Complaint. Pass a Question, or a dict with its fields: chat_message."):
        call(method, "typesafe", typesafe_answers(), Complaint(chat_message="I was charged twice."), from_model)
    call(method, "typesafe", typesafe_answers(), QUESTION, from_schema)

    assert from_model == from_schema


@pytest.mark.parametrize("method", METHODS)
def test_a_refused_question_raises(method: str) -> None:
    answers = openai_answers()
    answers["team"] = {"name": "team", "type": "refusal"}

    with pytest.raises(ValueError, match="team: OpenAI refused"):
        call(method, "openai", answers)


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("method", METHODS)
def test_a_missing_answer_raises(method: str, vendor: str) -> None:
    answers = ANSWERS[vendor]()
    del answers["frustration"]

    with pytest.raises(ValueError, match="frustration|answer count"):
        call(method, vendor, answers)


@pytest.mark.parametrize("missing", ["probabilities", "confidence"])
@pytest.mark.parametrize("vendor", VENDORS)
def test_missing_numbers_only_stop_the_methods_that_read_them(vendor: str, missing: str) -> None:
    answers = ANSWERS[vendor]()
    del answers["frustration"][missing]

    for method in ("run", "run_async"):
        assert call(method, vendor, answers).team == "billing"
    for method in ("run_with_probabilities", "run_with_probabilities_async"):
        with pytest.raises(ValueError, match="^frustration: "):
            call(method, vendor, answers)


def test_the_client_carries_the_model_and_the_config_the_name() -> None:
    client = sync_client("typesafe", replying("typesafe", typesafe_answers()))
    router = Router(DecisionConfig(client=client, name="triage"))

    assert (router.client, router.model, router.name) == (client, "jev-1.14.0", "triage")
    assert (router.input_schema, router.output_schema) == (Question, Route)


def test_a_decision_without_schemas_says_how_to_write_them() -> None:
    decision = AtomicDecision(DecisionConfig(client=sync_client("typesafe", replying("typesafe", typesafe_answers()))))
    expected = r"AtomicDecision\[InputSchema, DecisionSchema\]\(config\)"

    with pytest.raises(TypeError, match=expected):
        decision.run(QUESTION)
    with pytest.raises(TypeError, match=expected):
        decision.input_schema
    with pytest.raises(TypeError, match=expected):
        decision.output_schema


@pytest.mark.parametrize("vendor", VENDORS)
def test_the_request_holds_the_input_values_and_no_docstrings(vendor: str) -> None:
    requests: list[dict[str, Any]] = []
    router = Router(DecisionConfig(client=sync_client(vendor, replying(vendor, ANSWERS[vendor](), requests))))

    router.run(QUESTION)

    sent = json.dumps(requests[0])
    for expected in ("I was charged twice.", "Which team should answer?", "Invoices and refunds", "The customer cannot work."):
        assert expected in sent
    for unsent in ("INPUT DOCSTRING", "INPUT FIELD DESCRIPTION", "DECISION DOCSTRING"):
        assert unsent not in sent
