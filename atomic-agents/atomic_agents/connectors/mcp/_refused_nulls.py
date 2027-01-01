"""Leaving out the nulls that a model writes for nested fields it doesn't use."""

import logging
import re
from copy import deepcopy
from typing import Any, Dict, Iterable, Iterator, List

from jsonschema import Draft202012Validator, ValidationError
from jsonschema.exceptions import SchemaError
from jsonschema.validators import extend, validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable

logger = logging.getLogger(__name__)


def _with_tuples_as_arrays(validator_class: Any) -> Any:
    type_checker = validator_class.TYPE_CHECKER.redefine("array", lambda _checker, value: isinstance(value, (list, tuple)))
    return extend(validator_class, type_checker=type_checker)


def _holds_null(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_holds_null(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_null(item) for item in value)
    return value is None


def _paths_to_refused_nulls(errors: Iterable[ValidationError]) -> Iterator[List[Any]]:
    for error in errors:
        if error.instance is None:
            yield list(error.absolute_path)
        yield from _paths_to_refused_nulls(error.context or ())


def _without_keys(arguments: Dict[str, Any], paths: Iterable[List[Any]]) -> Dict[str, Any]:
    trimmed = deepcopy(arguments)
    for *parents, key in paths:
        owner = trimmed
        for parent in parents:
            owner = owner[parent]
        if isinstance(owner, dict):
            owner.pop(key, None)
    return trimmed


def without_refused_nulls(arguments: Dict[str, Any], input_schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Leave out the nulls that the server's schema refuses, if the arguments fit that schema without them.

    The model may write null for any optional field, also where the server only lets you leave the field out.
    """
    if not _holds_null(arguments):
        return arguments

    validator_class = _with_tuples_as_arrays(validator_for(input_schema, default=Draft202012Validator))
    try:
        validator_class.check_schema(input_schema)
        # An empty registry never retrieves remote schemas.
        validator = validator_class(input_schema, registry=Registry())
        trimmed = _without_keys(arguments, _paths_to_refused_nulls(validator.iter_errors(arguments)))
        return trimmed if validator.is_valid(trimmed) else arguments
    except (SchemaError, Unresolvable, re.error) as error:
        logger.debug("Sending the nulls in the arguments as they are, the input schema can't be used: %s", error)
        return arguments
