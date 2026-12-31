"""Check what somebody passes as input against the schema that was declared for it."""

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

    An instance of the schema passes as it is and a dict is validated against it. Another instance
    of `tolerated` still passes in 2.x, with a FutureWarning. Anything else raises a TypeError.
    """
    if not _says_which_fields(schema):
        if isinstance(user_input, tolerated):
            return cast(Schema, user_input)
        raise TypeError(f"Got {type(user_input).__name__}. {_what_to_pass(schema)}")
    if isinstance(user_input, schema):
        return user_input

    if isinstance(user_input, dict):
        try:
            return schema.model_validate(user_input, by_name=True)
        except ValidationError as error:
            error.add_note(_what_to_pass(schema))
            raise

    passed = type(user_input).__name__
    problem = f"Got {passed}. {_what_to_pass(schema)}"
    if not isinstance(user_input, tolerated):
        raise TypeError(problem)
    warn_caller(f"{problem} Or name {passed} as the input schema, in the square brackets. This becomes an error in 3.0.")
    return cast(Schema, user_input)


def _what_to_pass(schema: type[BaseIOSchema]) -> str:
    if not _says_which_fields(schema):
        return f"Pass an instance of a schema, the declared input is {schema}."
    return f"Pass a {schema.__name__}, or a dict with its fields: {', '.join(schema.model_fields)}."


def _says_which_fields(schema: object) -> bool:
    """A union, a type parameter nobody filled in and BaseIOSchema itself don't say which fields to expect."""
    return isinstance(schema, type) and schema is not BaseIOSchema
