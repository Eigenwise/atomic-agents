"""Leaving out the nulls that a model writes for nested fields it doesn't use."""

import logging
from copy import deepcopy
from itertools import groupby
from typing import Any, Dict, Iterable, List, Optional

from jsonschema import Draft202012Validator, ValidationError
from jsonschema.validators import extend, validator_for
from referencing import Registry

logger = logging.getLogger(__name__)

Path = List[Any]

# Python's regex engine can hang on a pattern, so a server's patterns may not reach it. The keywords beside `patternProperties`
# run its patterns as well, and a `$schema` inside the schema makes jsonschema go on with its own class, which runs `pattern`.
_KEYWORDS_THAT_RUN_PATTERNS = ("patternProperties", "$schema")


def _accept_any_pattern(_validator: Any, _pattern: Any, _value: Any, _schema: Any) -> None:
    """Leave the pattern of a text to the server, it says nothing about nulls."""


def _null_checker(validator_class: Any) -> Any:
    type_checker = validator_class.TYPE_CHECKER.redefine("array", lambda _checker, value: isinstance(value, (list, tuple)))
    return extend(validator_class, {"pattern": _accept_any_pattern}, type_checker=type_checker)


def _holds_null(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_holds_null(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_null(item) for item in value)
    return value is None


def _nulls_behind(error: ValidationError) -> Optional[List[Path]]:
    """Find the nulls that cause an error, or return None when something else causes it."""
    if error.instance is None:
        return [list(error.absolute_path)]
    # The errors of a union stand per variant. The value only has to fit one of them.
    variants = groupby(error.context or (), key=lambda cause: cause.schema_path[0])
    nulls_per_variant = [_nulls_behind_all(causes) for _, causes in variants]
    return min((nulls for nulls in nulls_per_variant if nulls is not None), key=len, default=None)


def _nulls_behind_all(errors: Iterable[ValidationError]) -> Optional[List[Path]]:
    nulls_per_error = [_nulls_behind(error) for error in errors]
    if None in nulls_per_error:
        return None
    return [path for nulls in nulls_per_error for path in nulls or ()]


def _without_keys(arguments: Dict[str, Any], paths: Iterable[Path]) -> Dict[str, Any]:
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

    try:
        validator_class = _null_checker(validator_for(input_schema, default=Draft202012Validator))
        validator_class.check_schema(input_schema)
        schema = {keyword: value for keyword, value in input_schema.items() if keyword != "$schema"}
        if any(keyword in str(schema) for keyword in _KEYWORDS_THAT_RUN_PATTERNS):
            return arguments
        # An empty registry never retrieves remote schemas.
        validator = validator_class(schema, registry=Registry())
        refused = [path for error in validator.iter_errors(arguments) for path in _nulls_behind(error) or ()]
        trimmed = _without_keys(arguments, refused)
        return trimmed if validator.is_valid(trimmed) else arguments
    except Exception as error:
        # The server judges the arguments itself, so a schema that can't be used here must never stop the call.
        logger.debug("Sending the nulls in the arguments as they are, the input schema can't be used: %s", error)
        return arguments
