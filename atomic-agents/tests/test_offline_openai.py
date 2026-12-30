"""The offline model that runs the guides answers and refuses as OpenAI does."""

from typing import Literal

from document_examples import OfflineOpenAI
import instructor
from instructor.core import InstructorRetryException
import pytest

from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BaseIOSchema


class Verdict(BaseIOSchema):
    """A verdict."""

    choice: Literal["yes", "no"]
    reasons: list[str]


def agent(model: str, mode: instructor.Mode, **model_api_parameters) -> AtomicAgent[BasicChatInputSchema, Verdict]:
    return AtomicAgent[BasicChatInputSchema, Verdict](
        AgentConfig(
            client=instructor.from_openai(OfflineOpenAI(), mode=mode),
            model=model,
            model_api_parameters=model_api_parameters,
        )
    )


QUESTION = BasicChatInputSchema(chat_message="Ready?")
ANSWER = {"choice": "yes", "reasons": ["text"]}


def test_a_json_schema_request_is_answered_in_that_schema():
    assert agent("gpt-6.2-sol", instructor.Mode.JSON_SCHEMA).run(QUESTION).model_dump() == ANSWER


def test_a_streamed_json_schema_request_is_answered_in_that_schema():
    *_, last_part = agent("gpt-6.2-sol", instructor.Mode.JSON_SCHEMA).run_stream(QUESTION)

    assert last_part.model_dump() == ANSWER


@pytest.mark.parametrize(
    ("model", "mode", "model_api_parameters", "refused_because_of"),
    [
        ("gpt-5.6-terra", instructor.Mode.TOOLS, {}, "function tools"),
        ("gpt-6.2-sol", instructor.Mode.TOOLS, {}, "function tools"),
        ("gpt-6.2-sol", instructor.Mode.TOOLS, {"reasoning_effort": "none"}, "does not support 'none'"),
        ("gpt-6.2-sol", instructor.Mode.JSON_SCHEMA, {"reasoning_effort": "none"}, "does not support 'none'"),
        ("gpt-6.2-sol", instructor.Mode.JSON_SCHEMA, {"max_tokens": 100}, "max_completion_tokens"),
        ("gpt-5.6-terra", instructor.Mode.JSON_SCHEMA, {"temperature": 0.7}, "does not support 0.7"),
    ],
)
def test_what_openai_refuses_is_refused(model, mode, model_api_parameters, refused_because_of):
    with pytest.raises(InstructorRetryException, match=refused_because_of):
        agent(model, mode, **model_api_parameters).run(QUESTION)
