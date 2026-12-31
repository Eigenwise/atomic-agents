"""Decisions: a model picks from the answers a schema offers and gives a probability for each."""

from dataclasses import dataclass
from typing import Annotated, Any

from instructor.decisions.client import AsyncDecisionsClient, DecisionsClient
from pydantic import BaseModel, ConfigDict, Field

from atomic_agents.agents._wrong_client import WrongClientError
from atomic_agents.base._checked_config import CheckedConfig
from atomic_agents.base._checked_input import checked_input
from atomic_agents.base._instructor_client import client_of_type, how_to_make_for_a_decision
from atomic_agents.base._schema_types import resolve_schema_types, schema_property
from atomic_agents.base.base_io_schema import BaseIOSchema

# A yes or no is called "noul" by TypeSafe and "predicate" by OpenAI, and each names its probability differently.
_YES_PROBABILITY_KEYS = {"noul": "noul", "predicate": "probability"}


class DecisionConfig(CheckedConfig):
    """Configuration for an AtomicDecision."""

    client: Annotated[
        DecisionsClient | AsyncDecisionsClient,
        client_of_type(DecisionsClient, AsyncDecisionsClient, or_else=how_to_make_for_a_decision),
    ] = Field(..., description="Instructor client in decisions mode. It carries the model name.")
    name: str | None = Field(default=None, description="Stable name for this decision in logs and traces.")
    model_config = ConfigDict(arbitrary_types_allowed=True)


@dataclass(frozen=True)
class DecisionAnswer:
    """
    The numbers behind one field of a decision.

    `probabilities` holds one per option. Score levels are keyed "0", "1", ... and a yes or no "true" and "false".
    `confidence` is what the vendor sends for a choice or a score, and None for a yes or no, which has none.
    """

    probabilities: dict[str, float]
    confidence: float | None


@dataclass(frozen=True)
class DecisionResult[DecisionSchema: BaseIOSchema]:
    """
    A decision together with its numbers.

    `output` is the decision schema filled in, `answers` the numbers per field name and `raw` the vendor's reply.
    """

    output: DecisionSchema
    answers: dict[str, DecisionAnswer]
    raw: dict[str, Any]


class AtomicDecision[InputSchema: BaseIOSchema, DecisionSchema: BaseIOSchema]:
    """
    Picks from the answers a schema offers, through an Instructor client in decisions mode.

    Type Parameters:
        InputSchema: Schema for the input. The model sees its values.
        DecisionSchema: Schema for the decision, one question per field.

    Example:
        ```python
        client = instructor.from_provider("openai/gpt-6-luna", mode=instructor.Mode.DECISIONS)
        router = AtomicDecision[Question, Route](DecisionConfig(client=client))
        route = router.run(Question(chat_message="I was charged twice."))
        ```

    Nothing is retried. A refused or missing answer raises a ValueError.
    """

    def __init__(self, config: DecisionConfig) -> None:
        self._client = config.client
        self._name = config.name

    @property
    def client(self) -> DecisionsClient | AsyncDecisionsClient:
        return self._client

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def model(self) -> str:
        return self._client.model

    @schema_property
    def input_schema(self) -> type[InputSchema]:
        """The input schema this decision was declared with. The class gives it too."""
        return _decision_schemas(self)[0]

    @schema_property
    def output_schema(self) -> type[DecisionSchema]:
        """The decision schema this decision was declared with. The class gives it too."""
        return _decision_schemas(self)[1]

    def run(self, user_input: InputSchema | dict[str, Any]) -> DecisionSchema:
        """Decide on the input and return the filled-in decision schema."""
        output, _ = self._decide(user_input)
        return output

    def run_with_probabilities(self, user_input: InputSchema | dict[str, Any]) -> DecisionResult[DecisionSchema]:
        """Decide on the input and also return the probabilities behind each field."""
        return _read_result(*self._decide(user_input))

    async def run_async(self, user_input: InputSchema | dict[str, Any]) -> DecisionSchema:
        """The async version of `run`."""
        output, _ = await self._decide_async(user_input)
        return output

    async def run_with_probabilities_async(self, user_input: InputSchema | dict[str, Any]) -> DecisionResult[DecisionSchema]:
        """The async version of `run_with_probabilities`."""
        return _read_result(*await self._decide_async(user_input))

    def _context(self, user_input: InputSchema | dict[str, Any]) -> dict[str, Any]:
        return checked_input(user_input, self.input_schema, tolerated=BaseModel).model_dump(mode="json")

    def _decide(self, user_input: InputSchema | dict[str, Any]) -> tuple[DecisionSchema, dict[str, Any]]:
        if not isinstance(self._client, DecisionsClient):
            raise WrongClientError("This decision has an async client. Use run_async or run_with_probabilities_async instead.")
        return self._client.create_with_completion(response_model=self.output_schema, context=self._context(user_input))

    async def _decide_async(self, user_input: InputSchema | dict[str, Any]) -> tuple[DecisionSchema, dict[str, Any]]:
        if not isinstance(self._client, AsyncDecisionsClient):
            raise WrongClientError("This decision has a sync client. Use run or run_with_probabilities instead.")
        return await self._client.create_with_completion(response_model=self.output_schema, context=self._context(user_input))


def _decision_schemas(decision: object) -> tuple[type[Any], type[Any]]:
    schemas = resolve_schema_types(decision, AtomicDecision)
    if schemas is None:
        raise TypeError("Name both schemas: AtomicDecision[InputSchema, DecisionSchema](config)")
    return schemas


def _read_result[DecisionSchema: BaseIOSchema](output: DecisionSchema, raw: dict[str, Any]) -> DecisionResult[DecisionSchema]:
    answers = raw["answers"]
    # TypeSafe sends an object keyed by field name, OpenAI a list of named answers.
    answers_by_field = answers if isinstance(answers, dict) else {answer["name"]: answer for answer in answers}
    return DecisionResult(
        output=output,
        answers={field_name: _read_answer(field_name, answer) for field_name, answer in answers_by_field.items()},
        raw=raw,
    )


def _read_answer(field_name: str, answer: dict[str, Any]) -> DecisionAnswer:
    yes_probability_key = _YES_PROBABILITY_KEYS.get(answer["type"])
    if yes_probability_key is not None:
        yes_probability = answer[yes_probability_key]
        return DecisionAnswer({"true": yes_probability, "false": 1 - yes_probability}, confidence=None)

    probabilities = answer.get("probabilities")
    confidence = answer.get("confidence")
    if probabilities is None or confidence is None:
        raise ValueError(f"{field_name}: the reply has no probabilities or no confidence for this field")
    if isinstance(probabilities, list):
        probabilities = {str(option["value"]): option["probability"] for option in probabilities}
    return DecisionAnswer(probabilities, confidence)
