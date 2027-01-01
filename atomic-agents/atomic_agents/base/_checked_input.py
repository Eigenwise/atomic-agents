"""Check what somebody passes as input against the schema that was declared for it."""

from collections.abc import Mapping, Sequence
from typing import cast

from pydantic import BaseModel, ValidationError

from atomic_agents.base._caller_warning import warn_caller
from atomic_agents.base.base_io_schema import BaseIOSchema


def counts_as_no_input(user_input: object) -> bool:
    """
    Say whether a run goes on without new input.

    That is for None. In 2.x anything else that is empty still counts too, with a FutureWarning.
    """
    if user_input is None:
        return True
    if isinstance(user_input, BaseModel) or user_input:
        return False
    warn_caller(
        f"An empty {type(user_input).__name__} counts as no input. Leave the input out to run without one. "
        "This becomes an error in 3.0."
    )
    return True


def checked_input[Schema: BaseIOSchema](user_input: object, schema: type[Schema], tolerated: type = BaseIOSchema) -> Schema:
    """
    Return the input as the declared schema.

    An instance of the schema passes as it is and a dict, or another mapping, is validated against it. Another instance
    of `tolerated` still passes in 2.x, with a FutureWarning. Anything else raises a TypeError.
    """
    if not _says_which_fields(schema):
        if isinstance(user_input, tolerated):
            return cast(Schema, user_input)
        raise TypeError(f"Got {type(user_input).__name__}. {_what_to_pass(schema)}")
    if isinstance(user_input, schema):
        return user_input

    if isinstance(user_input, Mapping):
        try:
            return schema.model_validate(dict(user_input), by_name=True)
        except ValidationError as error:
            error.add_note(_what_to_pass(schema))
            raise

    passed = type(user_input).__name__
    problem = f"Got {passed}. {_what_to_pass(schema)}"
    if not isinstance(user_input, tolerated):
        raise TypeError(problem)
    warn_caller(f"{problem} Or name {passed} as the input schema, in the square brackets. This becomes an error in 3.0.")
    return cast(Schema, user_input)


def checked_agent_input[Schema: BaseIOSchema](user_input: object, schema: type[Schema]) -> Schema:
    """
    Return the input of an agent's run as the declared schema.

    In 2.x a dict that doesn't fit still runs, with a FutureWarning. The history makes an empty message
    of it, as it did with every dict in 2.17.
    """
    try:
        return checked_input(user_input, schema)
    # A validator of the schema can raise anything, and no dict reached one in 2.17.
    except Exception as error:
        if not isinstance(user_input, Mapping):
            raise
        misfit = _misfit(error, schema)
    # Outside the except: as an error, the warning would bring Pydantic's message along, with the values in it.
    warn_caller(
        f"This dict doesn't fit the input schema ({misfit}), so the model gets an empty input. "
        f"{_what_to_pass(schema)} This becomes an error in 3.0."
    )
    return cast(Schema, user_input)


def _misfit(error: Exception, schema: type[BaseIOSchema]) -> str:
    """
    Name the fields and what is wrong with them.

    A warning ends up in logs, so nothing of the dict itself is shown, no value and no key the schema doesn't name.
    """
    if not isinstance(error, ValidationError):
        return type(error).__name__
    names = [*schema.model_fields, *(field.validation_alias for field in schema.model_fields.values())]
    problems = error.errors(include_url=False, include_context=False, include_input=False)
    return ", ".join(dict.fromkeys(f"{_field_name(problem['loc'], names)}: {problem['type']}" for problem in problems))


def _field_name(location: tuple[int | str, ...], names: Sequence[object]) -> str:
    if not location:
        return "the whole dict"
    return str(location[0]) if location[0] in names else "another key"


def _what_to_pass(schema: type[BaseIOSchema]) -> str:
    if not _says_which_fields(schema):
        return f"Pass an instance of a schema, the declared input is {schema}."
    return f"Pass a {schema.__name__}, or a dict with its fields: {', '.join(schema.model_fields)}."


def _says_which_fields(schema: object) -> bool:
    """A union, a type parameter nobody filled in and BaseIOSchema itself don't say which fields to expect."""
    return isinstance(schema, type) and schema is not BaseIOSchema
