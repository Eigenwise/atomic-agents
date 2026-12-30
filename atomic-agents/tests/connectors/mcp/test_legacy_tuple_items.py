"""Draft-07 tuple validation: an array-form `items` with an optional `additionalItems`."""

import json
from typing import Union

import pytest
from jsonschema import Draft7Validator, Draft202012Validator
from pydantic import ValidationError, create_model

from atomic_agents.connectors.mcp import MCPFactory, MCPToolDefinition, SchemaTransformer


def legacy_tuple_schema(**overrides):
    schema = {
        "type": "array",
        "items": [{"type": "integer"}, {"type": "string", "enum": ["east", "north"]}],
        "minItems": 2,
        "maxItems": 2,
    }
    schema.update(overrides)
    return schema


def make_model(field_schema, output=False):
    schema = {"type": "object", "properties": {"point": field_schema}, "required": ["point"]}
    model = SchemaTransformer.create_model_from_schema(schema, "LegacyLocation", "locate", is_output_schema=output)
    return schema, model


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [["invalid", "east"], [7, "west"], [7], [7, "east", 3]])
def test_pinned_legacy_tuple_rejects_wrong_positions_and_lengths(output, point):
    schema, model = make_model(legacy_tuple_schema(), output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    assert not Draft7Validator(schema).is_valid(payload)
    with pytest.raises(ValidationError):
        model.model_validate(payload)


@pytest.mark.parametrize("output", [False, True])
def test_pinned_legacy_tuple_accepts_valid_point_and_advertises_positions(output):
    schema, model = make_model(legacy_tuple_schema(), output)
    payload = {"point": [7, "east"]}
    if not output:
        payload["tool_name"] = "locate"

    assert Draft7Validator(schema).is_valid(payload)
    assert json.loads(model.model_validate(payload).model_dump_json()) == payload

    emitted = model.model_json_schema()
    assert Draft202012Validator(emitted).is_valid(payload)
    assert emitted["properties"]["point"]["prefixItems"][0]["type"] == "integer"
    assert emitted["properties"]["point"]["prefixItems"][1]["enum"] == ["east", "north"]


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [[], [7], [7, "east"]])
def test_closed_legacy_tuple_without_pinned_length_accepts_short_arrays(output, point):
    field_schema = legacy_tuple_schema(additionalItems=False)
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    assert Draft7Validator(schema).is_valid(payload)
    assert json.loads(model.model_validate(payload).model_dump_json()) == payload
    assert Draft202012Validator(model.model_json_schema()).is_valid(payload)


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [[7, "east", 3], ["invalid", "east"], [7, "east", 3, 4]])
def test_closed_legacy_tuple_without_pinned_length_rejects_extras_and_wrong_positions(output, point):
    field_schema = legacy_tuple_schema(additionalItems=False)
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    assert not Draft7Validator(schema).is_valid(payload)
    with pytest.raises(ValidationError):
        model.model_validate(payload)


@pytest.mark.parametrize("output", [False, True])
def test_open_legacy_tuple_keeps_extra_items(output):
    field_schema = legacy_tuple_schema()
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": [7, "east", {"extra": 1}]}
    if not output:
        payload["tool_name"] = "locate"

    assert Draft7Validator(schema).is_valid(payload)
    assert json.loads(model.model_validate(payload).model_dump_json()) == payload


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("overrides", [{"additionalItems": True}, {"items": []}])
def test_legacy_tuple_open_to_anything_is_generated(output, overrides):
    field_schema = legacy_tuple_schema(**overrides)
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": [7, "east", {"extra": 1}]}
    if not output:
        payload["tool_name"] = "locate"

    assert Draft7Validator(schema).is_valid(payload)
    assert json.loads(model.model_validate(payload).model_dump_json()) == payload


def test_tool_with_legacy_tuple_argument_is_generated():
    definition = MCPToolDefinition(
        name="select_range",
        description="Select a range",
        input_schema={
            "type": "object",
            "properties": {"point": legacy_tuple_schema()},
            "required": ["point"],
        },
    )
    factory = MCPFactory(mcp_endpoint="http://example.invalid/mcp")

    tools = factory._create_tool_classes([definition])

    assert [tool.mcp_tool_name for tool in tools] == ["select_range"]
    input_schema = tools[0].input_schema
    value = input_schema.model_validate({"point": [7, "east"], "tool_name": "select_range"})
    assert json.loads(value.model_dump_json()) == {"point": [7, "east"], "tool_name": "select_range"}


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [[7, "east"], [7, "east", 1.5], [7, "east", 1.5, 2.5], [7], []])
def test_open_legacy_tuple_with_additional_items_schema_accepts_prefix_and_typed_extras(output, point):
    field_schema = legacy_tuple_schema(additionalItems={"type": "number"})
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    assert Draft7Validator(schema).is_valid(payload)
    assert json.loads(model.model_validate(payload).model_dump_json()) == payload

    emitted = model.model_json_schema()
    assert Draft202012Validator(emitted).is_valid(payload)
    point_schema = emitted["properties"]["point"]
    assert point_schema["type"] == "array"
    assert {"type": "integer"} in point_schema["items"]["anyOf"]
    assert {"type": "number"} in point_schema["items"]["anyOf"]


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [[7, "east", {"extra": 1}], [[1], "east"], [7, "east", [1.5]]])
def test_open_legacy_tuple_with_additional_items_schema_rejects_values_no_position_accepts(output, point):
    field_schema = legacy_tuple_schema(additionalItems={"type": "number"})
    del field_schema["minItems"], field_schema["maxItems"]
    schema, model = make_model(field_schema, output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_tool_with_open_legacy_tuple_argument_is_generated():
    field_schema = legacy_tuple_schema(additionalItems={"type": "number"})
    del field_schema["minItems"], field_schema["maxItems"]
    definition = MCPToolDefinition(
        name="select_range",
        description="Select a range",
        input_schema={
            "type": "object",
            "properties": {"point": field_schema},
            "required": ["point"],
        },
    )
    factory = MCPFactory(mcp_endpoint="http://example.invalid/mcp")

    tools = factory._create_tool_classes([definition])

    assert [tool.mcp_tool_name for tool in tools] == ["select_range"]
    input_schema = tools[0].input_schema
    value = input_schema.model_validate({"point": [7, "east", 1.5], "tool_name": "select_range"})
    assert json.loads(value.model_dump_json()) == {"point": [7, "east", 1.5], "tool_name": "select_range"}
    with pytest.raises(ValidationError):
        input_schema.model_validate({"point": [7, "east", {"extra": 1}], "tool_name": "select_range"})


def resolve_ref(document, node):
    """Follow local `$ref` pointers in an emitted schema until a concrete schema is reached."""
    seen = set()
    while isinstance(node, dict) and "$ref" in node:
        ref = node["$ref"]
        assert ref not in seen, ref
        seen.add(ref)
        target = document
        for token in ref.lstrip("#/").split("/"):
            target = target[token]
        node = target
    return node


def reference_tuple_schema(spelling):
    """An open tuple whose first position is a `$ref` into the document's own definitions."""
    definitions_key = "$defs" if spelling == "2020-12" else "definitions"
    position = {"$ref": f"#/{definitions_key}/Point"}
    if spelling == "2020-12":
        field_schema = {"type": "array", "prefixItems": [position, {"type": "string"}], "items": {"type": "number"}}
    else:
        field_schema = {
            "type": "array",
            "items": [position, {"type": "string"}],
            "additionalItems": {"type": "number"},
        }
    return {
        "type": "object",
        "properties": {"point": field_schema},
        "required": ["point"],
        definitions_key: {"Point": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}},
    }


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("spelling", ["draft-07", "2020-12"])
def test_open_tuple_with_reference_position_advertises_the_resolved_schema(output, spelling):
    schema = reference_tuple_schema(spelling)
    model = SchemaTransformer.create_model_from_schema(schema, "ReferencedLocation", "locate", is_output_schema=output)
    payload = {"point": [{"x": 1}, "e", 1.5]}
    if not output:
        payload["tool_name"] = "locate"

    assert json.loads(model.model_validate(payload).model_dump_json()) == payload

    emitted = model.model_json_schema()
    point_schema = emitted["properties"]["point"]
    assert point_schema["type"] == "array"
    position_schema = resolve_ref(emitted, point_schema["items"]["anyOf"][0])
    assert position_schema["properties"]["x"]["type"] == "integer"
    assert {"type": "number"} in point_schema["items"]["anyOf"]

    advertised = Draft202012Validator(emitted)
    assert advertised.is_valid(payload)
    assert not advertised.is_valid({**payload, "point": [{"y": 1}, "e", 1.5]})


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("point", [[{"y": 1}, "e", 1.5], [{"x": "bad"}, "e", 1.5], [{"x": 1}, "e", [1]]])
def test_open_tuple_with_reference_position_still_rejects_values_no_position_accepts(output, point):
    schema = reference_tuple_schema("draft-07")
    model = SchemaTransformer.create_model_from_schema(schema, "ReferencedLocation", "locate", is_output_schema=output)
    payload = {"point": point}
    if not output:
        payload["tool_name"] = "locate"

    assert not Draft7Validator(schema).is_valid(payload)
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_union_containing_an_open_tuple_reference_tool_builds():
    referenced = SchemaTransformer.create_model_from_schema(reference_tuple_schema("draft-07"), "ReferencedLocation", "locate")
    plain = SchemaTransformer.create_model_from_schema(
        {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, "Search", "search"
    )
    combined = create_model("Combined", request=(Union[referenced, plain], ...))

    assert "anyOf" in json.dumps(combined.model_json_schema())


def test_open_tuple_with_recursive_reference_builds_and_validates():
    schema = {
        "type": "object",
        "properties": {
            "chain": {
                "type": "array",
                "prefixItems": [{"$ref": "#/$defs/Node"}],
                "items": {"type": "integer"},
            }
        },
        "required": ["chain"],
        "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
    }
    model = SchemaTransformer.create_model_from_schema(schema, "Chain", "chain")
    payload = {"tool_name": "chain", "chain": [{"next": {"next": None}}, 1]}

    assert json.loads(model.model_validate(payload).model_dump_json()) == payload

    emitted = model.model_json_schema()
    chain_schema = emitted["properties"]["chain"]
    assert {"type": "integer"} in chain_schema["items"]["anyOf"]
    assert {"$ref": "#/$defs/Node"} in chain_schema["items"]["anyOf"]
    assert "Node" in emitted["$defs"]
    advertised = Draft202012Validator(emitted)
    assert advertised.is_valid(payload)
    assert not advertised.is_valid({"tool_name": "chain", "chain": [{"next": 3}, 1]})


def test_open_tuple_with_shared_definitions_advertises_them_once():
    definitions = {
        f"T{level}": {
            "type": "object",
            "properties": {f"f{index}": {"$ref": f"#/$defs/T{level + 1}"} for index in range(8)},
        }
        for level in range(5)
    }
    definitions["T5"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": {"point": {"type": "array", "prefixItems": [{"$ref": "#/$defs/T0"}], "items": {"type": "number"}}},
        "required": ["point"],
        "$defs": definitions,
    }
    model = SchemaTransformer.create_model_from_schema(schema, "Nested", "nested")

    emitted = json.dumps(model.model_json_schema())
    assert len(emitted) < 20000
    for level in range(5):
        assert emitted.count(f'"T{level}": {{') == 1
