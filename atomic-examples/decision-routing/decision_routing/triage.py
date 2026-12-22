"""The decision: which team answers, how urgent it is, how frustrated the customer is."""

from typing import Annotated, Literal

import instructor
from instructor.decisions import Choice, Noul, Score
from pydantic import Field

from atomic_agents import AtomicDecision, BaseIOSchema, DecisionConfig, DecisionResult

TEAM_LIMIT = 0.75
ANGRY = 1.5
CLEAR_SCORE = 0.5
URGENT = 0.5
FRUSTRATION_LEVELS = ["Calm", "Annoyed", "Angry"]


class SupportMessage(BaseIOSchema):
    """A customer's message, with what we already know about their account."""

    chat_message: str = Field(..., description="What the customer wrote")
    account_notes: str = Field(..., description="Recent payments, incidents and open tickets")


class Triage(BaseIOSchema):
    """Where a support message goes."""

    team: (
        Annotated[Literal["billing"], Choice("Invoices, payments and refunds")]
        | Annotated[Literal["technical"], Choice("Errors, setup and integrations")]
    ) = Field(..., description="Which team should answer this message?")
    is_urgent: Annotated[float, Noul("The customer cannot work until this is solved.")]
    frustration: Annotated[float, Score("How frustrated is the customer?", levels=[*FRUSTRATION_LEVELS])]


NextStep = Literal["hand_to_a_person", "ask_the_customer", "let_the_team_answer"]


def build_triage(model: str) -> AtomicDecision[SupportMessage, Triage]:
    client = instructor.from_provider(model, mode=instructor.Mode.DECISIONS)
    return AtomicDecision[SupportMessage, Triage](DecisionConfig(client=client, name="support triage"))


def choose_next_step(triage: DecisionResult[Triage]) -> NextStep:
    team = triage.answers["team"]
    frustration = triage.answers["frustration"]
    if triage.output.frustration >= ANGRY and (frustration.confidence or 0) >= CLEAR_SCORE:
        return "hand_to_a_person"
    if team.probabilities[triage.output.team] < TEAM_LIMIT:
        return "ask_the_customer"
    return "let_the_team_answer"
