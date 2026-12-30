"""Check what somebody passes as input against the schema that was declared for it."""

from pathlib import Path
from typing import cast
import warnings

from pydantic import ValidationError

from atomic_agents.base.base_io_schema import BaseIOSchema

_FRAMEWORK_FOLDER = str(Path(__file__).parents[1])


def checked_input[Schema: BaseIOSchema](user_input: Schema | dict[str, object], schema: type[Schema]) -> Schema:
    """
    Return the input as the declared schema.

    An instance of the schema passes as it is and a dict is validated against it. Another schema
    still passes in 2.x, with a FutureWarning. Anything else raises a TypeError.
    """
    if not _says_which_fields(schema):
        if isinstance(user_input, BaseIOSchema):
            return user_input
        raise TypeError(f"Got {type(user_input).__name__}. Pass an instance of a schema, the declared input is {schema}.")
    if isinstance(user_input, schema):
        return user_input

    what_to_pass = f"Pass a {schema.__name__}, or a dict with its fields: {', '.join(schema.model_fields)}."
    if isinstance(user_input, dict):
        try:
            return schema.model_validate(user_input, by_name=True)
        except ValidationError as error:
            error.add_note(what_to_pass)
            raise

    problem = f"Got {type(user_input).__name__}. {what_to_pass}"
    if isinstance(user_input, BaseIOSchema):
        warnings.warn(f"{problem} This becomes an error in 3.0.", FutureWarning, skip_file_prefixes=(_FRAMEWORK_FOLDER,))
        return cast(Schema, user_input)
    raise TypeError(problem)


def _says_which_fields(schema: object) -> bool:
    """A union, a type parameter nobody filled in and BaseIOSchema itself don't say which fields to expect."""
    return isinstance(schema, type) and schema is not BaseIOSchema
