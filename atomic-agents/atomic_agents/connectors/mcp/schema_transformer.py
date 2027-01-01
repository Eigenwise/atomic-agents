"""Module for transforming JSON schemas to Pydantic models."""

import logging
from contextvars import ContextVar
from typing import Any, Dict, List, Optional, Type, Tuple, Literal, Union, Annotated, ForwardRef, cast, get_args

from atomic_agents.connectors.mcp.mcp_definition_service import MCPAttributeType
from jsonschema import Draft202012Validator, validators
from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    GetCoreSchemaHandler,
    GetPydanticSchema,
    TypeAdapter,
    WithJsonSchema,
    create_model,
)
from pydantic.alias_generators import to_pascal, to_snake
from pydantic.fields import FieldInfo
from pydantic_core import CoreSchema, SchemaError, core_schema
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from atomic_agents.base.base_io_schema import BaseIOSchema

logger = logging.getLogger(__name__)

# Off while a model is made for the second time, because describing its nested values to the model went wrong.
_describes_nested_values: ContextVar[bool] = ContextVar("describes_nested_values", default=True)

# Each level takes some 30 stack frames when Pydantic makes the JSON Schema, and a program can call that from deep inside.
_DEEPEST_DESCRIBED_LEVEL = 10


def _describes_this_level(model_cache: Dict[str, Type]) -> bool:
    # A referenced object that isn't finished yet stands in the cache as a forward reference.
    level = sum(isinstance(value, ForwardRef) for value in model_cache.values())
    return _describes_nested_values.get() and level <= _DEEPEST_DESCRIBED_LEVEL


def _leave_additional_properties_unstated(json_schema: Dict[str, Any]) -> None:
    json_schema.pop("additionalProperties", None)


def _reject_false_schema(value: Any) -> Any:
    raise ValueError("Value is forbidden by a false JSON Schema")


_FalseSchemaValue = Annotated[Any, BeforeValidator(_reject_false_schema), WithJsonSchema({"not": {}})]


def _validate_ref(validator: Any, reference: str, value: Any, schema: Any) -> Any:
    try:
        yield from Draft202012Validator.VALIDATORS["$ref"](validator, reference, value, schema)
    except Unresolvable:
        # Match the transformer's Any fallback only for the unresolved reference.
        return


_ScalarChoiceValidator = validators.extend(Draft202012Validator, {"$ref": _validate_ref})

# JSON type mapping
JSON_TYPE_MAP = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


_NUMERIC_CONSTRAINTS = {
    "minimum": "ge",
    "maximum": "le",
    "exclusiveMinimum": "gt",
    "exclusiveMaximum": "lt",
    "multipleOf": "multiple_of",
}
_STRING_CONSTRAINTS = {"minLength": "min_length", "maxLength": "max_length"}
_ARRAY_CONSTRAINTS = {"minItems": "min_length", "maxItems": "max_length"}
_OBJECT_CONSTRAINTS = {"minProperties": "min_length", "maxProperties": "max_length"}


def _constrained_value_type(python_type: Type, json_type: str, prop_schema: Dict[str, Any]) -> Type:
    """Attach supported constraints without changing the regex engine or accepting boolean bounds."""
    constraints = {}
    if json_type in {"integer", "number"}:
        for source, target in _NUMERIC_CONSTRAINTS.items():
            value = prop_schema.get(source)
            # Draft-04 boolean exclusive bounds are not numeric bounds.
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                constraints[target] = value
    else:
        keywords = {
            "string": _STRING_CONSTRAINTS,
            "array": _ARRAY_CONSTRAINTS,
            "object": _OBJECT_CONSTRAINTS,
        }.get(json_type, {})
        constraints.update({target: prop_schema[source] for source, target in keywords.items() if source in prop_schema})
    if json_type == "string" and isinstance(prop_schema.get("pattern"), str):
        pattern = prop_schema["pattern"]
        try:
            TypeAdapter(Annotated[str, Field(pattern=pattern)])
        except SchemaError:
            logger.warning("Unsupported JSON Schema pattern %r; skipping local pattern validation", pattern)
        else:
            constraints["pattern"] = pattern
    if constraints:
        # Recursive callers retain the value type but discard returned Field metadata.
        return Annotated[python_type, Field(**constraints)]
    return python_type


def _first_that_fits(preferred_type: Any, other_type: Any) -> Any:
    if preferred_type == other_type:
        return preferred_type
    return Annotated[Union[preferred_type, other_type], Field(union_mode="left_to_right")]


def _fill_in_references_later(model: Type[BaseModel], model_cache: Dict[str, Type]) -> None:
    """Cache a model that no $ref names, so its references to unfinished objects are filled in with those of the others."""
    model_cache[f"{model.__name__} {id(model)}"] = model


def _described_as(value_type: Any, described_type: Any, model_cache: Dict[str, Type]) -> Any:
    """Validate a value as one type, and describe it to the model with the JSON Schema of another."""
    # References are only filled in for the fields of a model, and streaming builds the JSON Schema again without them.
    description_holder = create_model("DescriptionHolder", descriptions=(List[described_type], ...))
    _fill_in_references_later(description_holder, model_cache)

    def describe_then_validate(source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        (described_type,) = get_args(description_holder.model_fields["descriptions"].annotation)
        # Pydantic takes the JSON Schema of a chain from its first step, which passes the value on as it is.
        description = core_schema.no_info_wrap_validator_function(
            lambda value, _validate_described_type: value, handler.generate_schema(described_type)
        )
        return core_schema.chain_schema([description, handler(source_type)])

    return Annotated[value_type, GetPydanticSchema(describe_then_validate)]


class SchemaTransformer:
    """Class for transforming JSON schemas to Pydantic models."""

    @staticmethod
    def _reference_type_name(ref_path: str) -> str:
        # Use the complete reference, not its final token or the schema title.
        # Encoding also keeps punctuation in a JSON Pointer out of Python expressions.
        return "_MCPRef_" + ref_path.encode("utf-8").hex()

    @staticmethod
    def _rebuild_reference_models(model_cache: Dict[str, Type]) -> None:
        if any(isinstance(value, ForwardRef) for value in model_cache.values()):
            return  # A mutually referenced object is still being constructed.
        namespace = {SchemaTransformer._reference_type_name(path): value for path, value in model_cache.items()}
        for value in model_cache.values():
            if isinstance(value, type) and issubclass(value, BaseModel) and not value.__pydantic_complete__:
                value.model_rebuild(_types_namespace=namespace)

    @staticmethod
    def _matches_scalar_type(value: Any, json_types: List[str]) -> bool:
        """Match JSON scalar types without treating Python bools as numbers."""
        if isinstance(value, bool):
            return "boolean" in json_types
        if isinstance(value, (int, float)):
            return "number" in json_types or ("integer" in json_types and (isinstance(value, int) or value.is_integer()))
        return (value is None and "null" in json_types) or (isinstance(value, str) and "string" in json_types)

    @staticmethod
    def _scalar_choice_type(prop_schema: Dict[str, Any], choices: List[Any], root_schema: Dict[str, Any]) -> Type:
        """Keep only choices satisfying all advertised constraints, including compositions."""
        declared_type = prop_schema.get("type")
        json_types = declared_type if isinstance(declared_type, list) else [declared_type]
        # The finite set can be intersected once, without coercing values through union types.
        # Bind local references to the original root, and never retrieve remote schemas.
        validator = _ScalarChoiceValidator(root_schema, registry=Registry()).evolve(schema=prop_schema)
        choices = [value for value in choices if validator.is_valid(value)]
        if not choices:
            raise ValueError("Scalar choices do not match the declared JSON Schema constraints")

        def validate_choice(value: Any) -> Any:
            if declared_type is not None and not SchemaTransformer._matches_scalar_type(value, json_types):
                raise ValueError("Value does not match the declared JSON Schema type")
            for choice in choices:
                if isinstance(value, bool) == isinstance(choice, bool) and value == choice:
                    # Give Literal the matching choice so 1.0 cannot resolve to True.
                    return choice
            raise ValueError("Value does not match the JSON Schema choices")

        choice_type = Annotated[Literal[tuple(choices)], BeforeValidator(validate_choice)]
        if declared_type is not None:
            # Keep type metadata inside the choice branch when Optional wraps it.
            choice_type = Annotated[choice_type, Field(json_schema_extra={"type": declared_type})]
        return choice_type

    @staticmethod
    def _builds_nested_model(schema: Dict[str, Any]) -> bool:
        """Decide for inline and referenced objects alike whether the schema becomes a nested model."""
        return bool(schema.get("properties")) or (
            schema.get("type") == "object" and schema.get("additionalProperties") is False
        )

    @staticmethod
    def _resolve_ref(ref_path: str, root_schema: Dict[str, Any], model_cache: Dict[str, Type]) -> Type:
        """Resolve a $ref to its Pydantic-compatible value type."""
        if ref_path in model_cache:
            return model_cache[ref_path]

        # Resolve the complete local pointer, including escaped tokens and array
        # indices. An empty registry never retrieves remote schemas.
        resource = Resource.from_contents(root_schema, default_specification=DRAFT202012)
        try:
            ref_schema = Registry().resolver_with_root(resource).lookup(ref_path).contents
        except Unresolvable:
            logger.warning(f"Could not resolve $ref: {ref_path}")
            return Any

        if isinstance(ref_schema, dict) and SchemaTransformer._builds_nested_model(ref_schema):
            # Recursive children must validate against the eventual object model.
            inner_cache = {**model_cache, ref_path: ForwardRef(SchemaTransformer._reference_type_name(ref_path))}
            ref_name = ref_path.split("/")[-1].replace("~1", "/").replace("~0", "~")
            model_name = ref_schema.get("title", ref_name)
            model = SchemaTransformer._create_nested_model(ref_schema, model_name, root_schema, inner_cache)
            # Other types from the inner cache can hold this forward reference, which means nothing outside the object.
            for path, value in inner_cache.items():
                if isinstance(value, type) and issubclass(value, BaseModel):
                    model_cache[path] = value
        else:
            # Keep the existing fallback for cyclic non-object aliases.
            model_cache[ref_path] = Any
            model, _ = SchemaTransformer.json_to_pydantic_field(ref_schema, True, root_schema, model_cache)
        model_cache[ref_path] = model
        SchemaTransformer._rebuild_reference_models(model_cache)
        return model

    @staticmethod
    def _create_nested_model(
        schema: Dict[str, Any], model_name: str, root_schema: Dict[str, Any], model_cache: Dict[str, Type]
    ) -> Type:
        """Create a nested Pydantic model from a schema."""
        fields = SchemaTransformer._model_fields(schema, root_schema, model_cache)
        config = SchemaTransformer._object_extra_policy(schema, root_schema, model_cache, fields)
        if "additionalProperties" not in schema:
            # JSON Schema leaves such an object open, so its undeclared keys are kept. The emitted schema stays as
            # silent as the server's: strict tool modes reject an object that states `additionalProperties: true`.
            config = {"extra": "allow", "json_schema_extra": _leave_additional_properties_unstated}
        return create_model(model_name, __config__={"serialize_by_alias": True, **config}, **fields)

    @staticmethod
    def _model_fields(schema: Dict[str, Any], root_schema: Dict[str, Any], model_cache: Dict[str, Type]) -> Dict[str, Any]:
        """Alias rejected field names while preserving attributes that Pydantic permits."""
        fields = {}
        required_fields = set(schema.get("required", []))
        properties = schema.get("properties") or {}

        for prop_name, prop_schema in properties.items():
            is_required = prop_name in required_fields
            value_type, field = SchemaTransformer.json_to_pydantic_field(
                prop_schema, is_required, root_schema, model_cache, untitled_model_name=to_pascal(to_snake(prop_name))
            )
            field_name = prop_name
            # Pydantic permits names such as `schema` with a warning. Only its
            # protected model_validate/model_dump methods and config name need aliases.
            if (
                prop_name.startswith("_")
                or prop_name == "model_config"
                or (prop_name.startswith(("model_validate", "model_dump")) and hasattr(BaseIOSchema, prop_name))
            ):
                index = len(fields)
                field_name = f"mcp_field_{index}"
                while field_name in properties or field_name in fields:
                    index += 1
                    field_name = f"mcp_field_{index}"
                field = FieldInfo.merge_field_infos(field, Field(alias=prop_name))
            fields[field_name] = (value_type, field)
        return fields

    @staticmethod
    def _object_extra_policy(
        schema: Dict[str, Any], root_schema: Dict[str, Any], model_cache: Dict[str, Type], fields: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Preserve explicitly allowed extensions without changing ignore behavior."""
        additional = schema.get("additionalProperties")
        if additional is True:
            return {"extra": "allow"}
        if isinstance(additional, dict):
            value_type, _ = SchemaTransformer.json_to_pydantic_field(additional, True, root_schema, model_cache)
            fields["__pydantic_extra__"] = (Dict[str, value_type], Field(init=False))
            return {"extra": "allow"}
        return {}

    @staticmethod
    def json_to_pydantic_field(
        prop_schema: Union[Dict[str, Any], bool],
        required: bool,
        root_schema: Optional[Dict[str, Any]] = None,
        model_cache: Optional[Dict[str, Type]] = None,
        untitled_model_name: str = "NestedObject",
    ) -> Tuple[Type, Field]:
        """
        Convert a JSON schema property to a Pydantic field.

        Args:
            prop_schema: JSON schema for the property
            required: Whether the field is required
            root_schema: Full root schema for resolving $refs
            model_cache: Cache for resolved models
            untitled_model_name: Name for the model of a nested object whose schema has no title

        Returns:
            Tuple of (type, Field)
        """
        if isinstance(prop_schema, bool):
            value_type = Any if prop_schema else _FalseSchemaValue
            return value_type, Field(default=... if required else None)

        if root_schema is None:
            root_schema = {}
        if model_cache is None:
            model_cache = {}

        description = prop_schema.get("description")
        default = prop_schema.get("default")
        python_type: Any = Any

        # Handle $ref
        if "$ref" in prop_schema:
            python_type = SchemaTransformer._resolve_ref(prop_schema["$ref"], root_schema, model_cache)
        # Scalar value constraints must also appear in the model-facing schema.
        elif "const" in prop_schema and isinstance(prop_schema["const"], (str, int, float, bool, type(None))):
            python_type = SchemaTransformer._scalar_choice_type(prop_schema, [prop_schema["const"]], root_schema)
        elif prop_schema.get("enum") and all(
            isinstance(value, (str, int, float, bool, type(None))) for value in prop_schema["enum"]
        ):
            python_type = SchemaTransformer._scalar_choice_type(prop_schema, prop_schema["enum"], root_schema)
        # Handle oneOf/anyOf (unions)
        elif "oneOf" in prop_schema or "anyOf" in prop_schema:
            union_schemas = prop_schema.get("oneOf", prop_schema.get("anyOf", []))
            if union_schemas:
                union_types = []
                for union_schema in union_schemas:
                    member_type, _ = SchemaTransformer.json_to_pydantic_field(
                        union_schema, True, root_schema, model_cache, untitled_model_name
                    )
                    union_types.append(member_type)

                if len(union_types) == 1:
                    python_type = union_types[0]
                else:
                    python_type = Union[tuple(union_types)]
        # A single-member allOf is that member together with the field's other keywords;
        # Pydantic v1 wraps a described $ref this way. Its value keeps the type of those other keywords.
        elif (
            isinstance(prop_schema.get("allOf"), list)
            and len(prop_schema["allOf"]) == 1
            and isinstance(prop_schema["allOf"][0], dict)
        ):
            siblings = {key: value for key, value in prop_schema.items() if key != "allOf"}
            python_type, _ = SchemaTransformer.json_to_pydantic_field(
                siblings, True, root_schema, model_cache, untitled_model_name
            )
            if _describes_this_level(model_cache):
                member = {**prop_schema["allOf"][0], **siblings}
                described_type, _ = SchemaTransformer.json_to_pydantic_field(
                    member, True, root_schema, model_cache, untitled_model_name
                )
                python_type = _described_as(python_type, described_type, model_cache)
        # A JSON Schema type array is a union of its listed types.
        elif isinstance(prop_schema.get("type"), list):
            union_types = [
                SchemaTransformer.json_to_pydantic_field(
                    {**prop_schema, "type": json_type}, True, root_schema, model_cache, untitled_model_name
                )[0]
                for json_type in prop_schema["type"]
            ]
            python_type = Union[tuple(union_types)]
        # Handle regular types
        else:
            json_type = prop_schema.get("type")
            if json_type in JSON_TYPE_MAP:
                python_type = JSON_TYPE_MAP[json_type]

                if json_type == "array":
                    prefix_items = prop_schema.get("prefixItems")
                    items_schema = prop_schema.get("items", {})
                    # Draft-07 tuple validation keeps the per-position schemas in an
                    # array-form `items` and the schema for further items in
                    # `additionalItems`; 2020-12 moved them to `prefixItems` and `items`.
                    if prefix_items is None and isinstance(items_schema, list):
                        prefix_items = items_schema
                        items_schema = prop_schema.get("additionalItems", {})
                    if (
                        isinstance(prefix_items, list)
                        and prefix_items
                        and prop_schema.get("minItems") == len(prefix_items)
                        and prop_schema.get("maxItems", len(prefix_items)) >= len(prefix_items)
                        and (prop_schema.get("maxItems") == len(prefix_items) or items_schema is False)
                    ):
                        # Fixed tuples, including schemas emitted by FastMCP/Pydantic,
                        # validate each position instead of applying items to the prefix.
                        item_types = [
                            SchemaTransformer.json_to_pydantic_field(
                                item, True, root_schema, model_cache, untitled_model_name
                            )[0]
                            for item in prefix_items
                        ]
                        python_type = Tuple[tuple(item_types)]
                    elif isinstance(prefix_items, list) and prefix_items and items_schema is False:
                        # A tuple closed by `additionalItems: false` without a pinned
                        # length may stop before its last position, so its positions
                        # stay a bounded list instead of requiring every one of them.
                        item_types = [
                            SchemaTransformer.json_to_pydantic_field(
                                item, True, root_schema, model_cache, untitled_model_name
                            )[0]
                            for item in prefix_items
                        ]
                        python_type = Annotated[List[Union[tuple(item_types)]], Field(max_length=len(prefix_items))]
                    elif isinstance(prefix_items, list) and prefix_items and isinstance(items_schema, dict):
                        # An open tuple: the positions and the items after them share one
                        # list, so a value may use any of their types. The server checks the
                        # order of the positions.
                        items_type, _ = SchemaTransformer.json_to_pydantic_field(
                            items_schema, True, root_schema, model_cache, untitled_model_name
                        )
                        python_type = List[items_type]
                        if _describes_this_level(model_cache):
                            item_types = [
                                SchemaTransformer.json_to_pydantic_field(
                                    item, True, root_schema, model_cache, untitled_model_name
                                )[0]
                                for item in prefix_items
                            ]
                            described_type = List[Union[tuple([*item_types, items_type])]]
                            python_type = _described_as(
                                _first_that_fits(python_type, described_type), described_type, model_cache
                            )
                    else:
                        item_type, _ = SchemaTransformer.json_to_pydantic_field(
                            items_schema, True, root_schema, model_cache, untitled_model_name
                        )
                        python_type = List[item_type]
                elif json_type == "object":
                    python_type = Dict[str, Any]
                    value_schema = prop_schema.get("additionalProperties", {})
                    if isinstance(value_schema, dict):
                        value_type, _ = SchemaTransformer.json_to_pydantic_field(
                            value_schema, True, root_schema, model_cache, untitled_model_name
                        )
                        python_type = Dict[str, value_type]
                        if SchemaTransformer._builds_nested_model(prop_schema):
                            # The declared properties can have other types than the keys beside them.
                            python_type = _first_that_fits(python_type, Dict[str, Any])

                python_type = _constrained_value_type(python_type, json_type, prop_schema)

            if (
                json_type in ("object", None)
                and SchemaTransformer._builds_nested_model(prop_schema)
                and _describes_this_level(model_cache)
            ):
                nested_model = SchemaTransformer._create_nested_model(
                    prop_schema, prop_schema.get("title", untitled_model_name), root_schema, model_cache
                )
                _fill_in_references_later(nested_model, model_cache)
                bounds = {keyword: prop_schema[keyword] for keyword in _OBJECT_CONSTRAINTS if keyword in prop_schema}
                described_type = Annotated[nested_model, Field(json_schema_extra=bounds)]
                python_type = _described_as(python_type, described_type, model_cache)

        field_kwargs = {"description": description}
        if required:
            field_kwargs["default"] = ...
        elif default is not None:
            field_kwargs["default"] = default
        else:
            if python_type is not _FalseSchemaValue:
                python_type = Optional[python_type]
            field_kwargs["default"] = None

        return (python_type, Field(**field_kwargs))

    @staticmethod
    def create_model_from_schema(
        schema: Dict[str, Any],
        model_name: str,
        tool_name_literal: str,
        docstring: Optional[str] = None,
        attribute_type: str = MCPAttributeType.TOOL,
        is_output_schema: bool = False,
    ) -> Type[BaseIOSchema]:
        """
        Dynamically create a Pydantic model from a JSON schema.

        Args:
            schema: JSON schema
            model_name: Name for the model
            tool_name_literal: Tool name to use for the Literal type
            docstring: Optional docstring for the model
            attribute_type: Type of MCP attribute (tool, resource, prompt)
            is_output_schema: If True, skip adding the tool_name/resource_name/prompt_name literal field.
                Output schemas represent tool responses and don't need an identifier field since
                the tool has already been selected and executed. Input schemas need the identifier
                for discriminated unions when selecting among multiple tools in an orchestrator.

        Returns:
            Pydantic model class
        """
        arguments = (schema, model_name, tool_name_literal, docstring, attribute_type, is_output_schema)
        try:
            model = SchemaTransformer._create_root_model(*arguments)
            # Some descriptions only turn out to be unusable here.
            model.model_json_schema()
            return model
        except Exception as error:
            # Without the descriptions the tool still works, and its values stay the same.
            describes_nested_values = _describes_nested_values.set(False)
            try:
                model = SchemaTransformer._create_root_model(*arguments)
            finally:
                _describes_nested_values.reset(describes_nested_values)
            logger.warning("Can't describe the nested values of %s to the model: %s", model_name, error)
            return model

    @staticmethod
    def _create_root_model(
        schema: Dict[str, Any],
        model_name: str,
        tool_name_literal: str,
        docstring: Optional[str],
        attribute_type: str,
        is_output_schema: bool,
    ) -> Type[BaseIOSchema]:
        properties = schema.get("properties")
        model_cache: Dict[str, Type] = {}
        fields = SchemaTransformer._model_fields(schema, schema, model_cache)
        identifier_name = f"{attribute_type}_name"
        argument_names = {}
        if not is_output_schema and identifier_name in fields:
            field_name = f"mcp_{identifier_name}"
            suffix = 0
            while field_name in fields:
                suffix += 1
                field_name = f"mcp_{identifier_name}_{suffix}"
            fields[field_name] = fields.pop(identifier_name)
            argument_names[field_name] = identifier_name

        if not properties and schema.get("type") != "object" and schema:
            logger.warning(
                f"Schema for {model_name} is not a typical object with properties. Fields might be empty beyond tool_name."
            )

        # Only add the attribute identifier field for input schemas
        if not is_output_schema:
            tool_name_type = cast(Type[str], Literal[tool_name_literal])
            fields[identifier_name] = (
                tool_name_type,
                Field(..., description=f"Required identifier for the {tool_name_literal} {attribute_type}."),
            )

        # Create the model
        config = SchemaTransformer._object_extra_policy(schema, schema, model_cache, fields)
        model = create_model(
            model_name,
            __base__=BaseIOSchema,
            __doc__=docstring or f"Dynamically generated Pydantic model for {model_name}",
            __config__={"title": tool_name_literal, "serialize_by_alias": True, **config},
            **fields,
        )

        # Keep model serialization aligned with its schema. Only the MCP call
        # boundary translates escaped argument names back to the server's keys.
        model.__mcp_argument_names__ = argument_names
        return model
