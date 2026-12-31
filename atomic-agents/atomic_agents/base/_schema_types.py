"""Resolve schema parameters through reusable generic subclasses, for an instance and for its class."""

from collections.abc import Callable
from typing import Any, Never, Protocol, TypeVar, get_args, get_origin

from atomic_agents.base.base_io_schema import BaseIOSchema


class SchemaProperty[Schema: BaseIOSchema](Protocol):
    """
    What a type checker sees of a schema property.

    A protocol, because an ordinary property fits it: a subclass that gives its schema with @property has to pass.
    """

    def __get__(self, instance: Any, owner: type | None = None, /) -> type[Schema]:
        """Read the schema from an instance, or from the class."""
        ...


def schema_property[Schema: BaseIOSchema](read: Callable[[Any], type[Schema]]) -> SchemaProperty[Schema]:
    """
    Make a read-only property that a class answers too, with what its instances would give.

    The decorated function gets the instance, or the class when the schema is read from there.
    """
    return _SchemaOfInstanceAndClass(read)


class _SchemaOfInstanceAndClass[Schema: BaseIOSchema]:
    def __init__(self, read: Callable[[Any], type[Schema]]) -> None:
        self._read = read
        self.__doc__ = read.__doc__

    def __set_name__(self, owner: type, name: str) -> None:
        self._base = owner

    def __get__(self, instance: object | None, owner: Any = None, /) -> type[Schema]:
        if instance is not None:
            return self._read(instance)
        # Only an AttributeError lets hasattr, inspect and mock pass over a class without schemas.
        name = owner.__name__
        unnamed = AttributeError(f"{name} doesn't name its schemas. Do that first: class Yours({name}[YourInput, YourOutput])")
        try:
            schema = self._read(owner)
        except TypeError as error:
            raise unnamed from error
        # Python passes AtomicAgent[In, Out].input_schema on to AtomicAgent, without what stands in the brackets.
        if owner is self._base or isinstance(schema, TypeVar):
            raise unnamed
        return schema

    def __set__(self, instance: object, schema: Never) -> Never:
        raise AttributeError(f"{type(instance).__name__} takes its schemas from its type parameters, they can't be set.")


def resolve_schema_types(component: object, schema_base: type) -> tuple[type[BaseIOSchema], type[BaseIOSchema]] | None:
    """Find the first schema binding of an instance or a class, in left-to-right declared-base order.

    An inherited specialization takes precedence over a later redeclared base.
    Callers supply their own defaults when no schema-base binding is found.
    """

    def resolve(base: Any, bindings: dict[Any, Any]) -> tuple[Any, Any] | None:
        origin = get_origin(base) or base
        arguments = tuple(bindings.get(argument, argument) for argument in get_args(base))
        if origin is schema_base:
            return (arguments[0], arguments[1]) if len(arguments) == 2 else None

        bindings = {**bindings, **dict(zip(getattr(origin, "__parameters__", ()), arguments))}
        # Inherited __orig_bases__ can skip an intermediate specialization.
        for parent in origin.__dict__.get("__orig_bases__", origin.__bases__):
            schemas = resolve(parent, bindings)
            if schemas is not None:
                return schemas
        return None

    return resolve(component if isinstance(component, type) else _specialized_class(component), {})


def resolve_component_schemas(component: object, schema_base: type) -> tuple[type[Any], type[Any]]:
    """The schemas of a tool, resource or prompt, with BaseIOSchema for one that names none."""
    schemas = resolve_schema_types(component, schema_base)
    if schemas is not None:
        return schemas
    # Dynamic subclasses that do not forward the parameters of their base still carry them themselves.
    own_parameters = get_args(_specialized_class(component))
    return own_parameters if len(own_parameters) == 2 else (BaseIOSchema, BaseIOSchema)


def _specialized_class(instance: object) -> Any:
    return getattr(instance, "__orig_class__", type(instance))
