"""Leaving out the nulls that a model writes for nested fields it doesn't use."""

import logging
from copy import deepcopy
from typing import Any, Dict, Iterator, List, Tuple

from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from atomic_agents.connectors.mcp.schema_transformer import JSON_TYPE_MAP

logger = logging.getLogger(__name__)


def _rules_out_type(schema: Dict[str, Any], json_type: str) -> bool:
    declared = schema.get("type")
    types = declared if isinstance(declared, list) else [declared]
    # A type that JSON Schema doesn't know, such as "any", says nothing for certain.
    return json_type not in types and JSON_TYPE_MAP.keys() >= set(types)


def _rules_out_choice(schema: Any, value: Any) -> bool:
    # Only these are sure to reach the server as they are. A date or an enum still becomes something else.
    if not isinstance(schema, dict) or not isinstance(value, (str, int, float, type(None))):
        return False
    return ("const" in schema and schema["const"] != value) or ("enum" in schema and value not in schema["enum"])


class _ServerSchema:
    """
    What a server's schema says for certain about a part of the arguments.

    It doesn't validate: a whole validation runs the server's patterns and can take very long. What isn't certain is left to
    the server, so a null only counts as refused when the server would refuse the call for it.
    """

    def __init__(self, root_schema: Dict[str, Any]) -> None:
        resource = Resource.from_contents(root_schema, default_specification=DRAFT202012)
        # An empty registry never retrieves remote schemas.
        self._resolver = Registry().resolver_with_root(resource)
        self._root_schema = root_schema
        self._referenced: Dict[str, Any] = {}
        self._null_refusals: Dict[int, bool] = {}

    def _look_up(self, reference: str) -> Any:
        if reference not in self._referenced:
            try:
                self._referenced[reference] = self._resolver.lookup(reference).contents
            except Unresolvable:
                self._referenced[reference] = True
        return self._referenced[reference]

    def follow_references(self, schema: Any) -> Any:
        """Find the schema that a reference stands for, or True, which allows anything, when only the server can tell."""
        followed = set()
        while isinstance(schema, dict) and "$ref" in schema and schema["$ref"] not in followed:
            followed.add(schema["$ref"])
            schema = self._look_up(schema["$ref"])
        # Inside a schema with an address of its own, references mean something else.
        has_own_address = isinstance(schema, dict) and "$id" in schema and schema is not self._root_schema
        return True if has_own_address else schema

    def refuses_null(self, schema: Any) -> bool:
        schema = self.follow_references(schema)
        # OpenAPI allows a null with `nullable`, which JSON Schema doesn't know.
        if not isinstance(schema, dict) or schema.get("nullable"):
            return False
        if id(schema) not in self._null_refusals:
            # The answer for a schema that leads back to itself.
            self._null_refusals[id(schema)] = False
            self._null_refusals[id(schema)] = (
                _rules_out_type(schema, "null")
                or _rules_out_choice(schema, None)
                or any(self.refuses_null(part) for part in schema.get("allOf", []))
                or any(
                    all(self.refuses_null(variant) for variant in schema[union])
                    for union in ("anyOf", "oneOf")
                    if schema.get(union)
                )
            )
        return self._null_refusals[id(schema)]

    def parts_for(self, schema: Dict[str, Any], value: Any) -> Iterator[Any]:
        """Find the schemas inside this one that the whole value has to fit as well."""
        yield from schema.get("allOf", [])
        for union in ("anyOf", "oneOf"):
            variants = [self.follow_references(variant) for variant in schema.get(union, [])]
            possible = [variant for variant in variants if self._can_describe(variant, value)]
            if len(possible) == 1:
                yield possible[0]

    @staticmethod
    def _can_describe(variant: Any, value: Any) -> bool:
        if not isinstance(variant, dict):
            return bool(variant)
        if not isinstance(value, dict):
            return not _rules_out_type(variant, "array")
        fields = variant.get("properties", {})
        # A null can be left out itself, so it doesn't rule out a variant.
        given = {name: item for name, item in value.items() if item is not None}
        return not (
            _rules_out_type(variant, "object")
            or any(_rules_out_choice(fields.get(name), item) for name, item in given.items())
        )


def _nested_values(schema: Dict[str, Any], value: Any) -> Iterator[Tuple[Any, Any]]:
    """Pair the values one level deeper with their schemas."""
    if isinstance(value, dict):
        # Patterns for keys decide about the undeclared ones too.
        undeclared = True if "patternProperties" in schema else schema.get("additionalProperties", True)
        for name, item in value.items():
            yield item, schema.get("properties", {}).get(name, undeclared)
    else:
        items = schema.get("items", True)
        # Before `prefixItems` existed, a list in `items` held the schema of each position.
        positions, others = (items, schema.get("additionalItems", True)) if isinstance(items, list) else ([], items)
        positions = schema.get("prefixItems", positions)
        for index, item in enumerate(value):
            yield item, positions[index] if index < len(positions) else others


def _leave_out_refused_nulls(arguments: Dict[str, Any], server_schema: _ServerSchema, input_schema: Dict[str, Any]) -> None:
    waiting: List[Tuple[Any, Any]] = [(arguments, input_schema)]
    seen = set()
    while waiting:
        value, schema = waiting.pop()
        schema = server_schema.follow_references(schema)
        if not isinstance(value, (dict, list, tuple)) or not isinstance(schema, dict) or (id(value), id(schema)) in seen:
            continue
        seen.add((id(value), id(schema)))
        if isinstance(value, dict):
            optional_fields = schema.get("properties", {}).keys() - set(schema.get("required", []))
            for name in optional_fields & value.keys():
                if value[name] is None and server_schema.refuses_null(schema["properties"][name]):
                    del value[name]
        waiting.extend((value, part) for part in server_schema.parts_for(schema, value))
        waiting.extend(_nested_values(schema, value))


def without_refused_nulls(arguments: Dict[str, Any], input_schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Leave out the nulls in optional fields that the server's schema refuses.

    The model may write null for any optional field, also where the server only lets you leave the field out.
    """
    try:
        trimmed = deepcopy(arguments)
        _leave_out_refused_nulls(trimmed, _ServerSchema(input_schema), input_schema)
        return trimmed
    except Exception as error:
        # The server judges the arguments itself, so a schema that can't be used here must never stop the call.
        logger.debug("Sending the nulls in the arguments as they are, the input schema can't be used: %s", error)
        return arguments
