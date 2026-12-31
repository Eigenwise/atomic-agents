"""
Say under an error of the provider or of Instructor which of your calls it came from.

The error stays the same object with the same text, and gets a note. A note names fields and gives Pydantic's reason,
and never holds text of the user or of the model: those can be private, and tracing can be told to hide them.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, get_args

from instructor.core.exceptions import InstructorRetryException
from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails
from pydantic_core.core_schema import ErrorType

# Pydantic's message for these repeats a part of what it was given, or is whatever a validator of your own wrote.
_REASONS_WITH_THE_VALUE_IN_THEM = frozenset(
    {
        "assertion_error",
        "bytes_invalid_encoding",
        "get_attribute_error",
        "iteration_error",
        "mapping_type",
        "no_such_attribute",
        "union_tag_invalid",
        "uuid_parsing",
        "value_error",
    }
)


@dataclass(frozen=True)
class _Call:
    agent_name: str | None
    model: str
    output_schema: Any


@contextmanager
def notes_on_errors(agent_name: str | None, model: str, output_schema: Any) -> Iterator[None]:
    """Put the notes that fit under an error that passes through, and let it go on."""
    try:
        yield
    except Exception as error:
        call = _Call(agent_name, model, output_schema)
        for write_note in _NOTE_WRITERS:
            note = write_note(error, call)
            if note is not None:
                error.add_note(note)
        raise


def _refused_by_the_provider(error: Exception, call: _Call) -> str | None:
    if not isinstance(error, InstructorRetryException):
        return None
    status = getattr(error.__cause__, "status_code", None)
    if not (isinstance(status, int) and 400 <= status < 500) or status == HTTPStatus.REQUEST_TIMEOUT:
        return None
    agent = f"agent {call.agent_name!r}" if call.agent_name else "this agent"
    return f"The provider refused the request of {agent}, for model {call.model!r}."


def _never_fit_the_schema(error: Exception, call: _Call) -> str | None:
    # An agent can also answer in a union or a list of schemas, which has no name or fields of its own.
    if not (isinstance(call.output_schema, type) and issubclass(call.output_schema, BaseModel)):
        return None
    schema_name = call.output_schema.__name__
    match error:
        case InstructorRetryException(failed_attempts=[_, *_] as attempts) if isinstance(error.__cause__, ValidationError):
            answers, misfit = len(attempts), error.__cause__
        # A stream that has begun isn't asked again. While it comes in, Instructor validates a Partial of the schema.
        case ValidationError() if error.title in (schema_name, f"Partial{schema_name}"):
            answers, misfit = 1, error
        case _:
            return None

    times = "1 time and didn't fit" if answers == 1 else f"{answers} times and never fit"
    field_names = _field_names(call.output_schema)
    errors = misfit.errors(include_url=False, include_context=False, include_input=False)
    problems = dict.fromkeys(_problem(details, field_names) for details in errors)
    names_a_field = any(field_names.intersection(details["loc"]) for details in errors)
    advice = (
        "Make those fields easier to fill (a clearer description, or optional)."
        if names_a_field
        else "The error above shows what came back."
    )
    return f"{call.model} answered {times} {schema_name}. The last answer: {'; '.join(problems)}. {advice}"


def _field_names(schema: type[BaseModel]) -> set[str]:
    """Every field name of a schema and of the schemas inside it."""
    json_schema = schema.model_json_schema()
    inner_schemas = json_schema.get("$defs", {}).values()
    return {name for part in (json_schema, *inner_schemas) for name in part.get("properties", {})}


def _problem(details: ErrorDetails, field_names: set[str]) -> str:
    # A place in the answer can also be a key the model made up, so only the schema's own names are kept.
    place = ".".join(part for part in details["loc"] if part in field_names)
    kind = details["type"]
    hides_the_reason = kind in _REASONS_WITH_THE_VALUE_IN_THEM or kind not in get_args(ErrorType)
    reason = "it didn't pass a check" if hides_the_reason else details["msg"].rstrip(".")
    return f"{place}: {reason}" if place else reason


_NOTE_WRITERS = (_refused_by_the_provider, _never_fit_the_schema)
