import json
import logging

import pytest
from instructor.dsl.partial import Partial
from jsonschema import Draft202012Validator
from typing import Any, Dict, List, Optional, Union

from pydantic import ValidationError

from atomic_agents import BaseIOSchema
from atomic_agents.connectors.mcp import SchemaTransformer


class TestSchemaTransformer:
    def test_string_type_required(self):
        prop_schema = {"type": "string", "description": "A string field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == str
        assert result[1].description == "A string field"
        assert result[1].is_required() is True

    def test_number_type_optional(self):
        prop_schema = {"type": "number", "description": "A number field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, False)
        assert result[0] == Optional[float]
        assert result[1].description == "A number field"
        assert result[1].default is None

    def test_integer_type_with_default(self):
        prop_schema = {"type": "integer", "description": "An integer field", "default": 42}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, False)
        assert result[0] == int
        assert result[1].description == "An integer field"
        assert result[1].default == 42

    def test_boolean_type(self):
        prop_schema = {"type": "boolean", "description": "A boolean field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == bool
        assert result[1].description == "A boolean field"
        assert result[1].is_required() is True

    def test_array_type_with_string_items(self):
        prop_schema = {"type": "array", "description": "An array of strings", "items": {"type": "string"}}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == List[str]
        assert result[1].description == "An array of strings"
        assert result[1].is_required() is True

    def test_array_type_with_untyped_items(self):
        prop_schema = {"type": "array", "description": "An array of unknown types", "items": {}}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == List[Any]
        assert result[1].description == "An array of unknown types"
        assert result[1].is_required() is True

    def test_object_type(self):
        prop_schema = {"type": "object", "description": "An object field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == Dict[str, Any]
        assert result[1].description == "An object field"
        assert result[1].is_required() is True

    def test_unknown_type(self):
        prop_schema = {"type": "unknown", "description": "An unknown field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == Any
        assert result[1].description == "An unknown field"
        assert result[1].is_required() is True

    def test_no_type(self):
        prop_schema = {"description": "A field without type"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        assert result[0] == Any
        assert result[1].description == "A field without type"
        assert result[1].is_required() is True


class TestCreateModelFromSchema:
    @pytest.mark.parametrize("required", [True, False])
    @pytest.mark.parametrize(
        "prop_schema",
        [
            {"enum": [1, "bad"], "anyOf": [{"type": "integer"}]},
            {"enum": [1, 2.5, "bad"], "oneOf": [{"type": "integer"}, {"type": "number"}]},
            {"enum": [1, 2, 3, "bad"], "allOf": [{"type": "number"}, {"minimum": 2}]},
            {"const": 1, "anyOf": [{"type": "integer"}]},
            {"const": 2.5, "oneOf": [{"type": "integer"}, {"type": "number"}]},
            {"const": 3, "allOf": [{"type": "number"}, {"minimum": 2}]},
            {"enum": [True, 1, "bad"], "anyOf": [{"type": "boolean"}, {"type": "integer"}]},
            {"enum": [1, 2], "const": 2},
            {"enum": [1, "bad"], "anyOf": [{"$ref": "#/$defs/Integer"}]},
            {
                "enum": [0, 1, 2, 3],
                "anyOf": [{"type": "integer"}, {"type": "string"}],
                "oneOf": [{"const": 1}, {"const": 2}],
                "allOf": [{"minimum": 2}],
            },
            {"enum": [1, "bad"], "anyOf": [False, {"type": "integer"}]},
            {"enum": ["brief", None, 1], "anyOf": [{"type": "string"}, {"type": "null"}]},
            {"const": None, "anyOf": [{"type": "string"}, {"type": "null"}]},
        ],
    )
    def test_scalar_choices_intersect_compositions_in_validation_and_emitted_schema(self, prop_schema, required):
        schema = {
            "type": "object",
            "properties": {"value": prop_schema},
            "required": ["value"] if required else [],
            "$defs": {"Integer": {"type": "integer"}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ComposedChoiceInput", "choose")
        advertised = Draft202012Validator(schema)
        emitted = Draft202012Validator(model.model_json_schema())
        for value in [None, True, False, 0, 1, 1.0, 2, 2.5, 3, "brief", "bad", "unknown", [], {}]:
            payload = {"tool_name": "choose", "value": value}
            # Optional fields retain the transformer's existing local None allowance.
            allowed = advertised.is_valid(payload) or (not required and value is None)
            assert emitted.is_valid(payload) == allowed
            if allowed:
                assert model.model_validate(payload).value == value
            else:
                with pytest.raises(ValidationError):
                    model.model_validate(payload)

    @pytest.mark.parametrize(
        "prop_schema",
        [
            {"const": "bad", "anyOf": [{"type": "integer"}]},
            {"const": 1, "oneOf": [{"type": "integer"}, {"type": "number"}]},
            {"enum": [1], "allOf": [{"minimum": 2}]},
        ],
    )
    def test_composition_with_no_admissible_scalar_choice_rejects_definition(self, prop_schema):
        schema = {"type": "object", "properties": {"value": prop_schema}, "required": ["value"]}
        with pytest.raises(ValueError, match="choices"):
            SchemaTransformer.create_model_from_schema(schema, "ImpossibleChoiceInput", "choose")

    @pytest.mark.parametrize("ref_first", [True, False])
    def test_scalar_choice_composition_unresolved_reference_keeps_known_sibling_constraint(self, ref_first):
        branch = {"$ref": "https://example.invalid/schema.json", "type": "integer"}
        if not ref_first:
            branch = dict(reversed(branch.items()))
        schema = {
            "type": "object",
            "properties": {"value": {"enum": [1, "bad"], "anyOf": [branch]}},
            "required": ["value"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "UnresolvedChoiceInput", "choose")
        assert model(tool_name="choose", value=1).value == 1
        with pytest.raises(ValidationError):
            model(tool_name="choose", value="bad")
        assert not Draft202012Validator(model.model_json_schema()).is_valid({"tool_name": "choose", "value": "bad"})

    def test_scalar_choice_composition_unresolved_reference_alone_preserves_fallback(self):
        schema = {
            "type": "object",
            "properties": {"value": {"enum": [1, "brief"], "anyOf": [{"$ref": "#/$defs/Missing"}]}},
            "required": ["value"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "UnresolvedChoiceInput", "choose")
        assert model(tool_name="choose", value=1).value == 1
        assert model(tool_name="choose", value="brief").value == "brief"
        with pytest.raises(ValidationError):
            model(tool_name="choose", value="other")

    @pytest.mark.parametrize(
        "prop_schema, invalid",
        [
            ({"type": ["boolean", "integer"], "enum": [True]}, 1),
            ({"type": ["boolean", "integer"], "enum": [1]}, True),
            ({"type": ["boolean", "number"], "const": False}, 0.0),
            ({"type": ["boolean", "number"], "const": 0}, False),
            ({"enum": [True]}, 1.0),
            ({"enum": [0]}, False),
            ({"const": True}, 1),
            ({"const": 1}, True),
        ],
    )
    def test_scalar_choices_preserve_json_identity(self, prop_schema, invalid):
        schema = {"type": "object", "properties": {"value": prop_schema}, "required": ["value"]}
        model = SchemaTransformer.create_model_from_schema(schema, "ChoiceInput", "choose")
        payload = {"tool_name": "choose", "value": invalid}

        assert not Draft202012Validator(schema).is_valid(payload)
        with pytest.raises(ValidationError):
            model.model_validate(payload)
        assert not Draft202012Validator(model.model_json_schema()).is_valid(payload)

    @pytest.mark.parametrize("choices", [[True, 1], [1, True], [False, 0], [0, False]])
    def test_mixed_boolean_and_numeric_choices_keep_the_matching_choice(self, choices):
        schema = {"type": "object", "properties": {"value": {"enum": choices}}, "required": ["value"]}
        model = SchemaTransformer.create_model_from_schema(schema, "MixedChoiceInput", "choose")
        numeric = next(value for value in choices if not isinstance(value, bool))

        assert type(model(tool_name="choose", value=float(numeric)).value) is int
        boolean = next(value for value in choices if isinstance(value, bool))
        assert model(tool_name="choose", value=boolean).value is boolean

    @pytest.mark.parametrize("prop_schema", [{"type": "number", "enum": [1]}, {"const": 1.0}, {"enum": [0, 1]}])
    def test_scalar_choices_retain_json_numeric_equality(self, prop_schema):
        schema = {"type": "object", "properties": {"value": prop_schema}, "required": ["value"]}
        model = SchemaTransformer.create_model_from_schema(schema, "NumericChoiceInput", "choose")
        for value in (1, 1.0):
            payload = {"tool_name": "choose", "value": value}
            assert Draft202012Validator(schema).is_valid(payload)
            assert model.model_validate(payload).value == value
            assert Draft202012Validator(model.model_json_schema()).is_valid(payload)

    @pytest.mark.parametrize(
        "prop_schema",
        [
            {"type": "string", "enum": ["brief", "detailed"]},
            {"type": "string", "const": "brief"},
            {"type": ["string", "null"], "enum": ["brief", None]},
            {"type": "number", "enum": [1, 2]},
        ],
    )
    def test_optional_scalar_choice_schema_matches_none_validation(self, prop_schema):
        schema = {"type": "object", "properties": {"value": prop_schema}}
        model = SchemaTransformer.create_model_from_schema(schema, "OptionalChoiceInput", "choose")
        payload = {"tool_name": "choose", "value": None}

        assert model.model_validate(payload).value is None
        emitted = model.model_json_schema()
        assert Draft202012Validator(emitted).is_valid(payload)
        assert Draft202012Validator(emitted).is_valid({"tool_name": "choose"})
        assert not Draft202012Validator(emitted).is_valid({"tool_name": "choose", "value": "unknown"})

    @pytest.mark.parametrize(
        "prop_schema, valid, invalid, emitted_type, choices",
        [
            ({"type": "string", "enum": ["brief", None]}, "brief", None, "string", ["brief"]),
            ({"type": "integer", "enum": [1, "two"]}, 1, "two", "integer", [1]),
            ({"type": "integer", "enum": [1, True, 2.5]}, 1, True, "integer", [1]),
            ({"type": "number", "enum": [1, 2.5, False]}, 2.5, False, "number", [1, 2.5]),
            ({"type": "boolean", "enum": [False, 0, "false"]}, False, 0, "boolean", [False]),
            ({"type": "integer", "enum": [1.0, 2.5]}, 1, 2.5, "integer", [1.0]),
            ({"type": "boolean", "const": False}, False, 0, "boolean", [False]),
        ],
    )
    def test_typed_scalar_choices(self, prop_schema, valid, invalid, emitted_type, choices):
        """Choice constraints intersect the declared JSON type, including bool/number boundaries."""
        schema = {"type": "object", "properties": {"mode": prop_schema}, "required": ["mode"]}
        model = SchemaTransformer.create_model_from_schema(schema, "TypedModeInput", "configure")
        assert model(tool_name="configure", mode=valid).mode == valid
        with pytest.raises(ValueError):
            model(tool_name="configure", mode=invalid)
        emitted = model.model_json_schema()["properties"]["mode"]
        assert emitted["type"] == emitted_type
        assert emitted.get("enum", [emitted.get("const")]) == choices

    @pytest.mark.parametrize("prop_schema", [{"type": "string", "const": None}, {"type": "integer", "enum": ["two"]}])
    def test_incompatible_scalar_choices_reject_definition(self, prop_schema):
        """An impossible type/choice combination never becomes an unrestricted input field."""
        schema = {"type": "object", "properties": {"mode": prop_schema}, "required": ["mode"]}
        with pytest.raises(ValueError, match="choices.*declared"):
            SchemaTransformer.create_model_from_schema(schema, "InvalidModeInput", "configure")

    def test_nullable_type_array_with_mixed_enum(self):
        schema = {
            "type": "object",
            "properties": {"mode": {"type": ["string", "null"], "enum": ["brief", None, 1]}},
            "required": ["mode"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "NullableModeInput", "configure")
        assert model(tool_name="configure", mode="brief").mode == "brief"
        assert model(tool_name="configure", mode=None).mode is None
        with pytest.raises(ValueError):
            model(tool_name="configure", mode=1)
        assert model.model_json_schema()["properties"]["mode"]["enum"] == ["brief", None]

    @pytest.mark.parametrize(
        "prop_schema, valid, invalid",
        [
            ({"type": "string", "enum": ["brief", "detailed"]}, "brief", "unknown"),
            ({"type": "integer", "enum": [1, 2]}, 1, 3),
            ({"enum": ["brief", None]}, None, "unknown"),
            ({"type": "string", "const": "brief"}, "brief", "detailed"),
            ({"type": "integer", "const": 0}, 0, 1),
            ({"type": "boolean", "const": False}, False, True),
            ({"const": None}, None, "unknown"),
        ],
    )
    def test_scalar_value_constraints(self, prop_schema, valid, invalid):
        """MCP parameter choices constrain both validation and the model-facing schema."""
        schema = {"type": "object", "properties": {"mode": prop_schema}, "required": ["mode"]}
        model = SchemaTransformer.create_model_from_schema(schema, "ModeInput", "configure")

        assert model(tool_name="configure", mode=valid).mode == valid
        with pytest.raises(ValueError):
            model(tool_name="configure", mode=invalid)
        emitted = model.model_json_schema()["properties"]["mode"]
        choices = prop_schema.get("enum", [prop_schema.get("const")])
        if len(choices) == 1:
            assert emitted["const"] == choices[0]
        else:
            assert emitted["enum"] == choices

    def test_array_item_enum(self):
        """Enum constraints survive recursive conversion of tool parameter arrays."""
        schema = {
            "type": "object",
            "properties": {"modes": {"type": "array", "items": {"type": "string", "enum": ["brief", "detailed"]}}},
            "required": ["modes"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ModesInput", "configure")

        assert model(tool_name="configure", modes=["brief", "detailed"]).modes == ["brief", "detailed"]
        with pytest.raises(ValueError):
            model(tool_name="configure", modes=["unknown"])
        assert model.model_json_schema()["properties"]["modes"]["items"]["enum"] == ["brief", "detailed"]

    @pytest.mark.parametrize("definitions_key", ["$defs", "definitions"])
    def test_referenced_enum(self, definitions_key):
        """Enum definitions emitted by MCP servers remain scalar parameter choices."""
        schema = {
            "type": "object",
            "properties": {"mode": {"$ref": f"#/{definitions_key}/Mode"}},
            "required": ["mode"],
            definitions_key: {"Mode": {"type": "string", "enum": ["brief", "detailed"]}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ModeInput", "configure")

        assert model(tool_name="configure", mode="brief").mode == "brief"
        with pytest.raises(ValueError):
            model(tool_name="configure", mode="unknown")
        assert model.model_json_schema()["properties"]["mode"]["enum"] == ["brief", "detailed"]

    def test_nullable_enum_with_default(self):
        schema = {
            "type": "object",
            "properties": {
                "mode": {"anyOf": [{"type": "string", "enum": ["brief", "detailed"]}, {"type": "null"}], "default": "brief"}
            },
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ModeInput", "configure")

        assert model(tool_name="configure").mode == "brief"
        assert model(tool_name="configure", mode=None).mode is None
        with pytest.raises(ValueError):
            model(tool_name="configure", mode="unknown")

    @pytest.mark.parametrize("invalid_field", ["first", "second"])
    def test_repeated_reference_reuses_model_and_validates_both_fields(self, invalid_field: str) -> None:
        reference = {"$ref": "#/$defs/Item"}
        schema = {
            "type": "object",
            "properties": {"first": reference, "second": reference},
            "required": ["first", "second"],
            "$defs": {"Item": {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ItemPairInput", "load_pair")

        instance = model.model_validate({"tool_name": "load_pair", "first": {"count": 42}, "second": {"count": 7}})
        assert model.model_fields["first"].annotation is model.model_fields["second"].annotation
        assert instance.model_dump() == {"tool_name": "load_pair", "first": {"count": 42}, "second": {"count": 7}}
        values: dict[str, str | dict[str, int | str]] = {
            "tool_name": "load_pair",
            "first": {"count": 42},
            "second": {"count": 7},
        }
        values[invalid_field] = {"count": "invalid"}
        with pytest.raises(ValidationError) as error:
            model.model_validate(values)
        assert error.value.errors()[0]["loc"] == (invalid_field, "count")

    def test_inline_object_properties_reach_the_model(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "options": {
                    "type": "object",
                    "properties": {"mode": {"type": "string", "enum": ["fast", "safe"]}, "retries": {"type": "integer"}},
                    "required": ["mode"],
                },
                "items": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]},
                },
            },
            "required": ["options", "items"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "InlineObjectInput", "run")

        values = {"tool_name": "run", "options": {"mode": "fast", "retries": 2}, "items": [{"count": 1}]}
        assert model.model_validate(values).model_dump() == values
        advertised = Draft202012Validator(model.model_json_schema())
        assert advertised.is_valid(values)
        for invalid in ({"options": {"mode": "other"}}, {"options": {"retries": 2}}, {"items": [{"count": "x"}]}):
            assert not advertised.is_valid({**values, **invalid})

    def test_unresolved_reference_warns_and_preserves_value(self, caplog: pytest.LogCaptureFixture) -> None:
        schema = {
            "type": "object",
            "properties": {"payload": {"$ref": "#/$defs/MissingPayload"}},
            "required": ["payload"],
        }
        with caplog.at_level(logging.WARNING, logger="atomic_agents.connectors.mcp.schema_transformer"):
            model = SchemaTransformer.create_model_from_schema(schema, "PayloadInput", "load_payload")

        assert (
            "atomic_agents.connectors.mcp.schema_transformer",
            logging.WARNING,
            "Could not resolve $ref: #/$defs/MissingPayload",
        ) in caplog.record_tuples
        payload = {"count": "untyped", "items": [7, None]}
        assert model.model_validate({"tool_name": "load_payload", "payload": payload}).model_dump()["payload"] == payload

    @pytest.mark.parametrize("union_keyword", ["oneOf", "anyOf"])
    def test_single_member_union_validates_integer(self, union_keyword: str) -> None:
        schema = {
            "type": "object",
            "properties": {"count": {union_keyword: [{"type": "integer"}]}},
            "required": ["count"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "CountInput", "count_items")

        assert model.model_validate({"tool_name": "count_items", "count": 42}).model_dump()["count"] == 42
        with pytest.raises(ValidationError):
            model.model_validate({"tool_name": "count_items", "count": "invalid"})

    def test_single_member_allof_shows_the_model_what_it_refers_to(self) -> None:
        # Pydantic v1 wraps the $ref of a described or defaulted model field in allOf.
        schema = {
            "type": "object",
            "properties": {
                "address": {"title": "Address", "description": "Where to ship", "allOf": [{"$ref": "#/definitions/Address"}]}
            },
            "required": ["address"],
            "definitions": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ShipInput", "ship")

        instance = model.model_validate({"tool_name": "ship", "address": {"city": "Ghent"}})
        assert instance.model_dump()["address"] == {"city": "Ghent"}
        assert "city" in model.model_json_schema()["$defs"]["Address"]["properties"]
        assert model.model_fields["address"].description == "Where to ship"

    def test_single_member_allof_keeps_the_field_type(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "allOf": [{"pattern": "^a"}]},
                "options": {"type": "object", "allOf": [{"if": {"required": ["a"]}, "then": {"required": ["b"]}}]},
            },
            "required": ["code", "options"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "CodeInput", "check")

        instance = model.model_validate({"tool_name": "check", "code": "abc", "options": {"x": 1}})
        assert instance.code == "abc"
        properties = model.model_json_schema()["properties"]
        assert properties["code"]["type"] == "string"
        assert properties["options"]["type"] == "object"
        for code, options in [(5, {}), ("abc", 5)]:
            with pytest.raises(ValidationError):
                model.model_validate({"tool_name": "check", "code": code, "options": options})

    def test_single_member_allof_keeps_the_fields_own_limit_and_name(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "maxLength": 5, "allOf": [{"maxLength": 10}]},
                "address": {"allOf": [{"type": "object", "properties": {"city": {"type": "string"}}}]},
            },
            "required": ["code", "address"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "CodeInput", "check")

        with pytest.raises(ValidationError):
            model.model_validate({"tool_name": "check", "code": "abcdefgh", "address": {}})
        assert "Address" in model.model_json_schema()["$defs"]

    @pytest.mark.parametrize("definitions_key", ["$defs", "definitions"])
    @pytest.mark.parametrize(
        "name, reference_token",
        [("Item", "Item"), ("ns/Item", "ns~1Item"), ("ns~Item", "ns~0Item"), ("ns~1Item", "ns~01Item")],
    )
    def test_ref_names_with_json_pointer_escapes(self, definitions_key, name, reference_token):
        """Escaped definition names retain nested types and validation for MCP tools."""
        reference = {"$ref": f"#/{definitions_key}/{reference_token}"}
        schema = {
            "type": "object",
            "properties": {"item": reference, "items": {"type": "array", "items": reference}},
            "required": ["item", "items"],
            definitions_key: {name: {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ItemsInput", "load_items")

        instance = model(tool_name="load_items", item={"count": 42}, items=[{"count": 7}])
        assert instance.item.count == 42
        assert instance.items[0].count == 7
        with pytest.raises(ValueError):
            model(tool_name="load_items", item={"count": "invalid"}, items=[])
        with pytest.raises(ValueError):
            model(tool_name="load_items", item={"count": 42}, items=[{}])

    @pytest.mark.parametrize(
        "prop_schema, valid_value",
        [
            ({"type": "null"}, None),
            ({"type": ["string", "null"]}, "query"),
            ({"type": ["null", "string"]}, "query"),
            ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "query"),
            ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "query"),
        ],
    )
    def test_required_nullable_field(self, prop_schema, valid_value):
        """A nullable MCP parameter still rejects other types and must be present."""
        schema = {"type": "object", "properties": {"query": prop_schema}, "required": ["query"]}
        model = SchemaTransformer.create_model_from_schema(schema, "SearchInput", "search")

        assert model(tool_name="search", query=valid_value).query == valid_value
        assert model(tool_name="search", query=None).query is None
        with pytest.raises(ValueError):
            model(tool_name="search", query={"unexpected": "object"})
        with pytest.raises(ValueError):
            model(tool_name="search")

    @pytest.mark.parametrize("types", [["string"], ["string", "integer"]])
    def test_type_array_without_null(self, types):
        """Type arrays preserve the allowed types without implicitly allowing null."""
        schema = {"type": "object", "properties": {"value": {"type": types}}, "required": ["value"]}
        model = SchemaTransformer.create_model_from_schema(schema, "ValueOutput", "value", is_output_schema=True)

        assert model(value="text").value == "text"
        if "integer" in types:
            assert model(value=42).value == 42
        with pytest.raises(ValueError):
            model(value=None)
        with pytest.raises(ValueError):
            model(value={})

    @pytest.mark.parametrize("default", [None, "fallback"])
    def test_optional_nullable_field_default(self, default):
        """Converting a type array retains the property's default and description."""
        schema = {
            "type": "object",
            "properties": {"query": {"type": ["string", "null"], "default": default, "description": "Search query"}},
        }
        model = SchemaTransformer.create_model_from_schema(schema, "SearchInput", "search")

        assert model(tool_name="search").query == default
        assert model.model_fields["query"].description == "Search query"
        assert model(tool_name="search", query=None).query is None

    @pytest.mark.parametrize(
        "items, valid, invalid",
        [
            ({"type": ["string", "null"]}, ["text", None], [{}]),
            ({"type": "null"}, [None], ["text"]),
            ({"type": "array", "items": {"type": ["string", "null"]}}, [["text", None]], [[{}]]),
        ],
    )
    def test_nullable_array_items(self, items, valid, invalid):
        """Nullable array types retain their item types at each array depth."""
        schema = {
            "type": "object",
            "properties": {"values": {"type": ["array", "null"], "items": items}},
            "required": ["values"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "ValuesOutput", "values", is_output_schema=True)

        assert model(values=valid).values == valid
        assert model(values=None).values is None
        with pytest.raises(ValueError):
            model(values=invalid)

    def test_basic_model_creation(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "A name"},
                "age": {"type": "integer", "description": "An age"},
            },
            "required": ["name"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "TestModel", "test_tool")

        # Check the model structure
        assert issubclass(model, BaseIOSchema)
        assert model.__name__ == "TestModel"
        assert "tool_name" in model.model_fields
        assert "name" in model.model_fields
        assert "age" in model.model_fields

        # Test required vs optional fields
        assert model.model_fields["name"].is_required() is True
        assert model.model_fields["age"].is_required() is False

        # Test type annotations
        assert model.model_fields["name"].annotation == str
        assert model.model_fields["age"].annotation == Optional[int]

        # Test docstring
        assert model.__doc__ == "Dynamically generated Pydantic model for TestModel"

    def test_model_with_custom_docstring(self):
        schema = {"type": "object", "properties": {}}
        model = SchemaTransformer.create_model_from_schema(schema, "TestModel", "test_tool", docstring="Custom docstring")
        assert model.__doc__ == "Custom docstring"

    def test_empty_object_schema(self):
        schema = {"type": "object"}
        model = SchemaTransformer.create_model_from_schema(schema, "EmptyModel", "empty_tool")
        assert issubclass(model, BaseIOSchema)
        assert model.__name__ == "EmptyModel"
        assert "tool_name" in model.model_fields
        assert len(model.model_fields) == 1  # Only the tool_name field

    def test_non_object_schema(self, caplog):
        schema = {"type": "string"}
        model = SchemaTransformer.create_model_from_schema(schema, "StringModel", "string_tool")
        assert issubclass(model, BaseIOSchema)
        assert model.__name__ == "StringModel"
        assert "tool_name" in model.model_fields
        assert len(model.model_fields) == 1  # Only the tool_name field
        assert "Schema for StringModel is not a typical object with properties" in caplog.text

    def test_tool_name_field(self):
        schema = {"type": "object", "properties": {}}
        model = SchemaTransformer.create_model_from_schema(schema, "ToolModel", "specific_tool")

        # Test that tool_name is a Literal type with the correct value
        assert "tool_name" in model.model_fields
        tool_instance = model(tool_name="specific_tool")
        assert tool_instance.tool_name == "specific_tool"

        # Test that an invalid tool_name raises an error
        with pytest.raises(ValueError):
            model(tool_name="wrong_tool")

    def test_union_type_oneof(self):
        """Test oneOf creates Union types."""
        prop_schema = {"oneOf": [{"type": "string"}, {"type": "integer"}], "description": "A union field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        # Should create Union[str, int]
        assert result[0] == Union[str, int]
        assert result[1].description == "A union field"

    def test_union_type_anyof(self):
        """Test anyOf creates Union types."""
        prop_schema = {"anyOf": [{"type": "boolean"}, {"type": "number"}], "description": "Another union field"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        # Should create Union[bool, float]
        assert result[0] == Union[bool, float]

    def test_array_with_ref_items(self):
        """Test arrays with $ref items are resolved."""
        root_schema = {
            "$defs": {"MyObject": {"type": "object", "properties": {"name": {"type": "string"}}, "title": "MyObject"}}
        }
        prop_schema = {"type": "array", "items": {"$ref": "#/$defs/MyObject"}, "description": "Array of MyObject"}
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True, root_schema)
        # Should be List[MyObject] not List[Any]
        assert hasattr(result[0], "__origin__") and result[0].__origin__ is list
        # The inner type should be the created model, not Any
        inner_type = result[0].__args__[0]
        assert inner_type != Any
        assert hasattr(inner_type, "model_fields")

    def test_array_with_union_items(self):
        """Test arrays with oneOf items."""
        prop_schema = {
            "type": "array",
            "items": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "description": "Array of union items",
        }
        result = SchemaTransformer.json_to_pydantic_field(prop_schema, True)
        # Should be List[Union[str, int]]
        assert hasattr(result[0], "__origin__") and result[0].__origin__ is list
        inner_type = result[0].__args__[0]
        assert inner_type == Union[str, int]

    def test_model_with_complex_types(self):
        """Test create_model_from_schema with complex types."""
        schema = {
            "type": "object",
            "properties": {
                "expr": {"oneOf": [{"$ref": "#/$defs/ANode"}, {"$ref": "#/$defs/BNode"}], "description": "Expression node"},
                "objects": {"type": "array", "items": {"$ref": "#/$defs/MyObject"}, "description": "List of objects"},
            },
            "required": ["expr", "objects"],
            "$defs": {
                "ANode": {"type": "object", "properties": {"a_value": {"type": "string"}}, "title": "ANode"},
                "BNode": {"type": "object", "properties": {"b_value": {"type": "integer"}}, "title": "BNode"},
                "MyObject": {"type": "object", "properties": {"name": {"type": "string"}}, "title": "MyObject"},
            },
        }

        model = SchemaTransformer.create_model_from_schema(schema, "ComplexModel", "complex_tool")

        # Check that expr is a Union, not Any
        expr_field = model.model_fields["expr"]
        assert expr_field.annotation != Any
        # Should be Union[ANode, BNode]
        assert hasattr(expr_field.annotation, "__origin__") and expr_field.annotation.__origin__ is Union

        # Check that objects is List[MyObject], not List[Any]
        objects_field = model.model_fields["objects"]
        assert objects_field.annotation != List[Any]
        assert hasattr(objects_field.annotation, "__origin__") and objects_field.annotation.__origin__ is list
        inner_type = objects_field.annotation.__args__[0]
        assert inner_type != Any

    def test_output_schema_no_tool_name_field(self):
        """Test that output schemas don't include tool_name field when is_output_schema=True."""
        schema = {
            "type": "object",
            "properties": {
                "results": {"type": "array", "items": {"type": "string"}, "description": "Search results"},
                "count": {"type": "integer", "description": "Number of results"},
            },
            "required": ["results", "count"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "OutputModel", "my_tool", is_output_schema=True)

        # Output schema should NOT have tool_name field
        assert "tool_name" not in model.model_fields
        # But should have the defined fields
        assert "results" in model.model_fields
        assert "count" in model.model_fields
        assert len(model.model_fields) == 2  # Only results and count, no tool_name

        # Should be instantiable without tool_name
        instance = model(results=["a", "b"], count=2)
        assert instance.results == ["a", "b"]
        assert instance.count == 2

    def test_input_schema_has_tool_name_field(self):
        """Test that input schemas include tool_name field when is_output_schema=False (default)."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        }
        model = SchemaTransformer.create_model_from_schema(schema, "InputModel", "my_tool", is_output_schema=False)

        # Input schema SHOULD have tool_name field
        assert "tool_name" in model.model_fields
        assert "query" in model.model_fields
        assert len(model.model_fields) == 2  # query and tool_name

        # Should require tool_name for instantiation
        instance = model(tool_name="my_tool", query="test")
        assert instance.tool_name == "my_tool"
        assert instance.query == "test"

    def test_output_schema_with_resource_attribute_type(self):
        """Test that output schemas work with different attribute types."""
        from atomic_agents.connectors.mcp.mcp_definition_service import MCPAttributeType

        schema = {
            "type": "object",
            "properties": {
                "data": {"type": "string", "description": "Some data"},
            },
            "required": ["data"],
        }

        # Output schema for resource - should not have resource_name
        model = SchemaTransformer.create_model_from_schema(
            schema, "ResourceOutput", "my_resource", attribute_type=MCPAttributeType.RESOURCE, is_output_schema=True
        )

        assert "resource_name" not in model.model_fields
        assert "data" in model.model_fields


@pytest.mark.parametrize("policy", [True, {}, {"type": "integer"}, False], ids=["true", "empty", "typed", "closed"])
def test_inline_declared_properties_and_extension_policy(policy):
    nested = {
        "type": "object",
        "properties": {"_id": {"type": "integer", "minimum": 1}},
        "required": ["_id"],
        "additionalProperties": policy,
    }
    model = SchemaTransformer.create_model_from_schema({"properties": {"record": nested}}, "Input", "run")
    value = {"_id": 2, "extra": 7}
    assert model(tool_name="run", record=value).model_dump()["record"] == value
    advertised = Draft202012Validator(model.model_json_schema())
    for invalid in ({}, {"_id": 0}):
        assert not advertised.is_valid({"tool_name": "run", "record": invalid})
    if policy == {"type": "integer"}:
        assert not advertised.is_valid({"tool_name": "run", "record": {"_id": 2, "extra": "invalid"}})


@pytest.mark.parametrize("referenced", [False, True], ids=["inline", "referenced"])
def test_object_without_policy_keeps_undeclared_keys_on_both_paths(referenced):
    record = {"type": "object", "properties": {"_id": {"type": "integer"}}, "required": ["_id"]}
    schema = {"properties": {"record": record}, "required": ["record"]}
    if referenced:
        schema = {"properties": {"record": {"$ref": "#/$defs/Record"}}, "required": ["record"], "$defs": {"Record": record}}
    model = SchemaTransformer.create_model_from_schema(schema, "Input", "run")
    value = {"_id": 5, "extra": 7}
    assert model(tool_name="run", record=value).model_dump()["record"] == value
    (definition,) = model.model_json_schema()["$defs"].values()
    assert "_id" in definition["properties"] and "additionalProperties" not in definition


def test_inline_object_cardinality_counts_input_keys():
    record = {"type": "object", "properties": {"name": {"type": "string"}}, "minProperties": 1, "maxProperties": 1}
    model = SchemaTransformer.create_model_from_schema({"properties": {"record": record}}, "Input", "run")
    assert model(tool_name="run", record={"external": 7}).model_dump()["record"]["external"] == 7
    for invalid in ({}, {"name": "a", "external": 7}):
        with pytest.raises(ValidationError):
            model(tool_name="run", record=invalid)
    emitted = model.model_json_schema()["properties"]["record"]
    assert (emitted["anyOf"][0]["minProperties"], emitted["anyOf"][0]["maxProperties"]) == (1, 1)


def test_empty_closed_inline_object_keeps_what_the_server_sent():
    schema = {"properties": {"item": {"type": "object", "properties": {}, "additionalProperties": False}}}
    model = SchemaTransformer.create_model_from_schema(schema, "Output", "run", is_output_schema=True)
    assert model(item={"extra": 7}).model_dump() == {"item": {"extra": 7}}


def test_inline_properties_without_explicit_type_reach_the_model():
    nested = {"properties": {"count": {"type": "integer", "minimum": 1}}, "required": ["count"]}
    model = SchemaTransformer.create_model_from_schema(
        {"properties": {"item": nested}}, "Output", "run", is_output_schema=True
    )
    assert model(item={"count": 2, "extra": 7}).model_dump() == {"item": {"count": 2, "extra": 7}}
    advertised = Draft202012Validator(model.model_json_schema())
    for invalid in ({}, {"count": 0}):
        assert not advertised.is_valid({"item": invalid})


ADDRESS = {"type": "object", "properties": {"street": {"type": "string"}}, "required": ["street"]}


@pytest.mark.parametrize(
    ("prop_name", "prop_schema", "expected_name"),
    [
        ("address", ADDRESS, "Address"),
        ("shipping_address", ADDRESS, "ShippingAddress"),
        ("shippingAddress", ADDRESS, "ShippingAddress"),
        ("address", {**ADDRESS, "title": "Postal"}, "Postal"),
        ("address", {**ADDRESS, "type": ["object", "null"]}, "Address"),
        ("address", {"anyOf": [ADDRESS, {"type": "null"}]}, "Address"),
        ("addresses", {"type": "array", "items": ADDRESS}, "Addresses"),
        ("addresses", {"type": "array", "prefixItems": [ADDRESS], "minItems": 1, "maxItems": 1}, "Addresses"),
        ("addresses", {"type": "object", "additionalProperties": ADDRESS}, "Addresses"),
    ],
    ids=["plain", "snake", "camel", "own-title", "type-array", "union", "list", "tuple", "mapping"],
)
def test_untitled_nested_objects_are_named_after_their_property(prop_name, prop_schema, expected_name):
    owner = {"type": "object", "properties": {"name": {"type": "string"}}}
    model = SchemaTransformer.create_model_from_schema(
        {"properties": {prop_name: prop_schema, "owner": owner}}, "Input", "run"
    )
    assert set(model.model_json_schema()["$defs"]) == {expected_name, "Owner"}


PLACE = {"type": "object", "properties": {"city": {"type": "string"}, "floor": {"type": "integer"}}, "required": ["city"]}
IN_GHENT = {"city": "Ghent", "floor": 2}


def place_model(place_schema, **create_options):
    schema = {"properties": {"place": place_schema}, "required": ["place"], "$defs": {"Place": PLACE}}
    return SchemaTransformer.create_model_from_schema(schema, "Book", "book", **create_options)


@pytest.mark.parametrize(
    ("place_schema", "value"),
    [
        (PLACE, IN_GHENT),
        ({**PLACE, "additionalProperties": False}, IN_GHENT),
        ({"properties": PLACE["properties"]}, IN_GHENT),
        ({**PLACE, "type": ["object", "null"]}, IN_GHENT),
        ({"anyOf": [PLACE, {"type": "null"}]}, IN_GHENT),
        ({"allOf": [PLACE]}, IN_GHENT),
        ({"description": "Where", "allOf": [{"$ref": "#/$defs/Place"}]}, IN_GHENT),
        ({"type": "array", "items": PLACE}, [IN_GHENT]),
        ({"type": "object", "additionalProperties": PLACE}, {"home": IN_GHENT}),
        ({"type": "object", "properties": {"address": PLACE}}, {"address": IN_GHENT}),
    ],
    ids=["plain", "closed", "no-type", "type-array", "union", "all-of", "all-of-ref", "list", "mapping", "nested"],
)
@pytest.mark.parametrize("is_output_schema", [False, True], ids=["input", "output"])
def test_object_described_in_place_stays_a_dictionary(place_schema, value, is_output_schema):
    model = place_model(place_schema, is_output_schema=is_output_schema)

    place = model.model_validate({"tool_name": "book", "place": value}).place

    assert place == value
    assert "city" in json.dumps(model.model_json_schema())


@pytest.mark.parametrize("place_schema", [PLACE, {**PLACE, "additionalProperties": False}], ids=["open", "closed"])
@pytest.mark.parametrize("value", [{"floor": "second"}, {}, {"city": "Ghent", "door": None}])
@pytest.mark.filterwarnings("error")
def test_server_gets_an_inline_object_as_it_was_given(place_schema, value):
    call = place_model(place_schema)(tool_name="book", place=value)

    assert call.model_dump(exclude_none=True)["place"] == value
    assert json.loads(call.model_dump_json())["place"] == value


def test_inline_object_refuses_a_value_that_is_no_object():
    with pytest.raises(ValidationError, match="valid dictionary"):
        place_model(PLACE)(tool_name="book", place="Ghent")


UNUSABLE_OBJECTS = {
    "required-true": {"type": "object", "properties": {"city": {"type": "string"}}, "required": True},
    "enum-of-another-type": {"type": "object", "properties": {"floor": {"type": "integer", "enum": ["1"]}}},
    "fraction-as-length": {"type": "object", "properties": {"city": {"type": "string", "minLength": 1.5}}},
    "property-without-schema": {"type": "object", "properties": {"city": None}},
}


@pytest.mark.parametrize("unusable", UNUSABLE_OBJECTS.values(), ids=UNUSABLE_OBJECTS)
@pytest.mark.parametrize(
    ("wrap", "value"),
    [
        (lambda part: part, IN_GHENT),
        (lambda part: {"allOf": [part]}, IN_GHENT),
        (lambda part: {"type": "array", "prefixItems": [part]}, [IN_GHENT]),
        (lambda part: {"type": "object", "properties": {"address": part}}, {"address": IN_GHENT}),
    ],
    ids=["plain", "all-of", "open-tuple", "nested"],
)
def test_object_with_an_unusable_schema_goes_without_a_description(unusable, wrap, value, caplog):
    call = place_model(wrap(unusable))(tool_name="book", place=value)

    assert call.place == value
    assert "Can't describe" in caplog.text


def test_unusable_scalar_behind_allof_goes_without_a_description():
    assert place_model({"allOf": [{"type": "string", "minLength": 1.5}]})(tool_name="book", place="Ghent").place == "Ghent"


def test_unusable_definition_leaves_recursive_ones_working():
    node = {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}
    broken_inside = {"type": "object", "properties": {"broken": {"$ref": "#/$defs/Broken"}}}
    schema = {
        "properties": {"place": broken_inside, "node": {"$ref": "#/$defs/Node"}},
        "$defs": {"Broken": UNUSABLE_OBJECTS["required-true"], "Node": node},
    }
    model = SchemaTransformer.create_model_from_schema(schema, "Walk", "walk")

    assert model(tool_name="walk", node={"next": {"next": {}}}).node.next.next is not None


def test_unusable_length_beside_a_recursive_reference_costs_only_the_description():
    person = {"$ref": "#/$defs/Person"}
    home = {"type": "object", "properties": {"owner": person, "city": {"type": "string", "minLength": 1.5}}}
    schema = {"properties": {"who": person}, "$defs": {"Person": {"type": "object", "properties": {"home": home}}}}
    model = SchemaTransformer.create_model_from_schema(schema, "Invite", "invite")

    assert model(tool_name="invite", who={"home": IN_GHENT}).who.home == IN_GHENT


def test_big_tool_describes_only_its_upper_levels():
    size = 60
    steps = {
        f"Step{number}": {
            "type": "object",
            "properties": {
                "after": {
                    "type": "object",
                    "properties": {
                        "next": {"$ref": f"#/$defs/Step{(number + 1) % size}"},
                        "other": {"$ref": f"#/$defs/Step{(number * 7 + 3) % size}"},
                    },
                }
            },
        }
        for number in range(size)
    }
    schema = {"properties": {"start": {"$ref": "#/$defs/Step0"}}, "$defs": steps}
    after = {"next": {"after": {}}}

    model = SchemaTransformer.create_model_from_schema(schema, "Plan", "plan")

    assert model(tool_name="plan", start={"after": after}).start.after == after
    assert "other" in json.dumps(model.model_json_schema())


def test_long_line_of_references_can_be_used_from_deep_inside_a_program():
    length, frames = 35, 250
    steps = {
        f"Step{number}": {"type": "object", "properties": {"next": {"allOf": [{"$ref": f"#/$defs/Step{number + 1}"}]}}}
        for number in range(length)
    }
    steps[f"Step{length}"] = PLACE
    schema = {"properties": {"start": {"$ref": "#/$defs/Step0"}}, "$defs": steps}
    model = SchemaTransformer.create_model_from_schema(schema, "Plan", "plan")

    def deeper(frames_left):
        return deeper(frames_left - 1) if frames_left else model.model_json_schema()

    assert "Step5" in deeper(frames)["$defs"]


def test_unusable_bound_on_a_recursive_list_costs_only_the_descriptions():
    people = {"type": "array", "items": {"$ref": "#/$defs/Person"}, "minItems": 1.0}
    person = {"type": "object", "properties": {"family": {"type": "object", "properties": {"kids": people}}}}
    schema = {"properties": {"who": {"$ref": "#/$defs/Person"}}, "$defs": {"Person": person}}

    model = SchemaTransformer.create_model_from_schema(schema, "Invite", "invite")

    assert model(tool_name="invite", who={"family": {"kids": [{}]}}).who.family == {"kids": [{}]}


@pytest.mark.parametrize(
    ("way_back", "value"),
    [
        ({"type": "object", "properties": {"person": {"$ref": "#/$defs/Person"}}}, {"person": {"name": "Bo"}}),
        ({"description": "Who", "allOf": [{"$ref": "#/$defs/Person"}]}, {"name": "Bo"}),
        ({"type": "array", "prefixItems": [{"$ref": "#/$defs/Person"}]}, [{"name": "Bo"}]),
        (
            {
                "type": "object",
                "properties": {"since": {"type": "string"}},
                "additionalProperties": {"$ref": "#/$defs/Person"},
            },
            {"sister": {"name": "Bo"}},
        ),
    ],
    ids=["inline-object", "all-of", "open-tuple", "undeclared-keys"],
)
def test_recursive_tool_works_while_its_arguments_stream_in(way_back, value):
    person = {"type": "object", "properties": {"name": {"type": "string"}, "friend": way_back}}
    schema = {"properties": {"who": {"$ref": "#/$defs/Person"}}, "$defs": {"Person": person}}
    model = SchemaTransformer.create_model_from_schema(schema, "Invite", "invite")

    streamed = Partial[model].get_partial_model().model_validate({"who": {"friend": value}})

    assert streamed.model_dump(exclude_none=True) == {"who": {"friend": value}}


def test_reference_first_met_inside_an_inline_object_works_elsewhere_too():
    family = {"type": "object", "properties": {"children": {"$ref": "#/$defs/People"}}}
    person = {"type": "object", "properties": {"name": {"type": "string"}, "family": family}, "required": ["name"]}
    schema = {
        "properties": {"parent": {"$ref": "#/$defs/Person"}, "guests": {"$ref": "#/$defs/People"}},
        "$defs": {"Person": person, "People": {"type": "array", "items": {"$ref": "#/$defs/Person"}}},
    }
    model = SchemaTransformer.create_model_from_schema(schema, "Invite", "invite")
    values = {"parent": {"name": "An", "family": {"children": [{"name": "Bo"}]}}, "guests": [{"name": "Cy"}]}

    invitation = model(tool_name="invite", **values)

    assert invitation.guests[0].name == "Cy"
    assert invitation.model_dump(exclude={"tool_name"}, exclude_none=True) == values
    assert "children" in json.dumps(model.model_json_schema())


@pytest.mark.parametrize("more_items", [{}, {"items": {"type": "object"}}], ids=["any", "objects"])
def test_objects_in_an_open_tuple_stay_dictionaries(more_items):
    model = place_model({"type": "array", "prefixItems": [{"$ref": "#/$defs/Place"}], **more_items})

    assert model(tool_name="book", place=[IN_GHENT, {"floor": 5}]).place == [IN_GHENT, {"floor": 5}]
    assert "city" in json.dumps(model.model_json_schema()["properties"]["place"]) + json.dumps(
        model.model_json_schema()["$defs"]
    )


def test_undeclared_keys_get_the_type_the_server_states():
    def place_with(value_schema):
        return place_model(
            {"type": "object", "properties": {"city": {"type": "string"}}, "additionalProperties": value_schema}
        )

    assert place_with({"$ref": "#/$defs/Place"})(tool_name="book", place={"home": IN_GHENT}).place["home"].city == "Ghent"
    assert isinstance(place_with({"type": "number"})(tool_name="book", place={"floor": 1}).place["floor"], float)
    assert place_with({"type": "number"})(tool_name="book", place=IN_GHENT).place == IN_GHENT


def test_definitions_that_all_refer_to_each_other_make_a_tool():
    kinds, size = ("Object", "List", "Choice"), 6
    any_definition = {"anyOf": [{"$ref": f"#/$defs/{kind}{number}"} for kind in kinds for number in range(size)]}
    definitions = {}
    for number in range(size):
        side = {"type": "object", "properties": {"any": any_definition}}
        definitions[f"Object{number}"] = {"type": "object", "properties": {"name": {"type": "string"}, "side": side}}
        definitions[f"List{number}"] = {"type": "array", "items": any_definition}
        definitions[f"Choice{number}"] = any_definition
    schema = {"properties": {"start": {"$ref": "#/$defs/Object0"}, "rest": {"$ref": "#/$defs/List0"}}, "$defs": definitions}

    model = SchemaTransformer.create_model_from_schema(schema, "Tangle", "tangle")

    assert model(tool_name="tangle", start={"name": "a", "side": {"any": {"name": "b"}}}).start.side == {"any": {"name": "b"}}
    assert "Side" in model.model_json_schema()["$defs"]
