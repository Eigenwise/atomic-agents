"""Draw a Mermaid flowchart from the input and output schemas of agents and tools."""

import re
import types
from typing import Annotated, Any, Iterable, Literal, Mapping, NamedTuple, Union, get_args, get_origin

from pydantic import BaseModel

from atomic_agents import AtomicAgent, AtomicDecision, BaseTool

DIRECTIONS = ("LR", "RL", "TB", "TD", "BT")
MAX_DEFAULT_LENGTH = 24


class Step(NamedTuple):
    """A step that is neither an agent nor a tool, such as a plain function, and the schemas it takes and returns."""

    input_schema: type[BaseModel]
    output_schema: type[BaseModel]


class Link(NamedTuple):
    """Code that builds the input of `target` from the output of `source`, by their names in `components`."""

    source: str
    target: str
    label: str | None = None


def draw(components: Mapping[str, Any], links: Iterable[Link] = (), direction: str = "LR", nested: bool = True) -> str:
    """Return a Mermaid flowchart of the components, their schemas and the links between them.

    A component is anything with an `input_schema` and an `output_schema`: an `AtomicAgent`, an
    `AtomicDecision`, a `BaseTool` (MCP tools included) or a `Step`. A schema that two components
    share is drawn once, so passing one component's output straight to another shows up by itself.
    A `Link` draws a dotted arrow for code in between. Without a label it shows the fields that the
    two schemas have in common. With `nested`, models used in a schema's fields are drawn as well.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}, not {direction!r}")
    schemas = {name: _schemas_of(name, component) for name, component in components.items()}
    ids = _Ids()
    schema_ids = {schema: ids.new("s", schema.__name__) for schema in _all_schemas(schemas.values(), nested)}
    component_ids = {name: ids.new("c", name) for name in components}

    lines = [f"flowchart {direction}"]
    for schema, schema_id in schema_ids.items():
        lines.append(f'    {schema_id}["{_schema_label(schema)}"]')
    for name, component in components.items():
        lines.append(f"    {component_ids[name]}{_component_node(name, component)}")
    for name, (input_schema, output_schema) in schemas.items():
        lines.append(f"    {schema_ids[input_schema]} --> {component_ids[name]} --> {schema_ids[output_schema]}")
    for schema, schema_id in schema_ids.items():
        for field_name, model in _nested_schemas(schema) if nested else ():
            lines.append(f'    {schema_id} ---|"{_text(field_name)}"| {schema_ids[model]}')
    for link in links:
        lines.extend(_link_line(Link(*link), schemas, schema_ids))
    return "\n".join(lines) + "\n"


def type_name(annotation: Any) -> str:
    """Write a type the way it reads in Python, such as `list[str] | None`."""
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return type_name(arguments[0])
    if origin in (Union, types.UnionType):
        return " | ".join(type_name(argument) for argument in arguments)
    if origin is Literal:
        return f"Literal[{', '.join(repr(argument) for argument in arguments)}]"
    if origin is not None:
        return f"{getattr(origin, '__name__', repr(origin))}[{', '.join(type_name(argument) for argument in arguments)}]"
    if annotation is type(None):
        return "None"
    if annotation is Ellipsis:
        return "..."
    return getattr(annotation, "__name__", repr(annotation))


def _schemas_of(name: str, component: Any) -> tuple[type[BaseModel], type[BaseModel]]:
    schemas = (getattr(component, "input_schema", None), getattr(component, "output_schema", None))
    if not all(isinstance(schema, type) and issubclass(schema, BaseModel) for schema in schemas):
        raise TypeError(f"{name!r} has no input_schema and output_schema: pass an agent or tool instance, or a Step")
    return schemas


def _all_schemas(pairs: Iterable[tuple[type[BaseModel], type[BaseModel]]], nested: bool) -> list[type[BaseModel]]:
    found: list[type[BaseModel]] = []
    pending = [schema for pair in pairs for schema in pair]
    while pending:
        schema = pending.pop(0)
        if schema not in found:
            found.append(schema)
            if nested:
                pending.extend(model for _, model in _nested_schemas(schema))
    return found


def _nested_schemas(schema: type[BaseModel]) -> list[tuple[str, type[BaseModel]]]:
    found = []
    for field_name, field in schema.model_fields.items():
        for model in _models_in(field.annotation):
            if (field_name, model) not in found:
                found.append((field_name, model))
    return found


def _models_in(annotation: Any) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    if get_origin(annotation) is Literal:
        return []
    return [model for argument in get_args(annotation) for model in _models_in(argument)]


def _schema_label(schema: type[BaseModel]) -> str:
    rows = [f"<b>{_text(schema.__name__)}</b>"]
    for field_name, field in schema.model_fields.items():
        row = f"{field_name}: {type_name(field.annotation)}"
        if not field.is_required():
            row += f" = {_default(field)}"
        rows.append(_text(row))
    return "<br>".join(rows)


def _default(field: Any) -> str:
    if field.default_factory is not None:
        return f"{getattr(field.default_factory, '__name__', 'factory')}()"
    default = repr(field.default)
    return default if len(default) <= MAX_DEFAULT_LENGTH else default[: MAX_DEFAULT_LENGTH - 3] + "..."


def _component_node(name: str, component: Any) -> str:
    label = f'"<b>{_text(name)}</b><br><i>{_text(type(component).__name__)}</i>"'
    if isinstance(component, (AtomicAgent, AtomicDecision)):
        return f"([{label}])"
    if isinstance(component, BaseTool):
        return f"[[{label}]]"
    return f"({label})"


def _link_line(link: Link, schemas: dict, schema_ids: dict) -> list[str]:
    for name in (link.source, link.target):
        if name not in schemas:
            raise ValueError(f"Link names {name!r}, which is not one of the components: {', '.join(schemas)}")
    output_schema = schemas[link.source][1]
    input_schema = schemas[link.target][0]
    if output_schema is input_schema:
        return []
    label = link.label
    if label is None:
        label = ", ".join(field for field in output_schema.model_fields if field in input_schema.model_fields)
    arrow = f'-.->|"{_text(label)}"|' if label else "-.->"
    return [f"    {schema_ids[output_schema]} {arrow} {schema_ids[input_schema]}"]


def _text(text: str) -> str:
    """Escape text for a quoted Mermaid label, where these characters would end it or be read as markup."""
    text = " ".join(text.splitlines())
    for character, code in (("#", "#35;"), ('"', "#quot;"), ("<", "#lt;"), (">", "#gt;")):
        text = text.replace(character, code)
    return text


class _Ids:
    """Mermaid node ids made of ASCII letters, digits and underscores, so no name can break the syntax."""

    def __init__(self) -> None:
        self._used: set[str] = set()

    def new(self, prefix: str, name: str) -> str:
        base = f"{prefix}_{re.sub(r'[^0-9A-Za-z_]', '_', name)}"
        candidate, number = base, 2
        while candidate in self._used:
            candidate, number = f"{base}_{number}", number + 1
        self._used.add(candidate)
        return candidate
