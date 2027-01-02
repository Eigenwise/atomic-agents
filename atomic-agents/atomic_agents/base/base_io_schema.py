import inspect
from typing import Any

from pydantic import BaseModel
from rich.json import JSON


class BaseIOSchema(BaseModel):
    """Base schema for input/output in the Atomic Agents framework."""

    def __str__(self) -> str:
        return self.model_dump_json()

    def __rich__(self) -> JSON:
        json_str = self.model_dump_json()
        return JSON(json_str)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        # Pydantic creates parametrized subclasses without copying the docstring.
        # An explicitly declared subclass has no generic origin and must document itself.
        origin = cls.__pydantic_generic_metadata__["origin"]
        if cls.__doc__ is None and origin is not None:
            cls.__doc__ = origin.__doc__
        cls._validate_description()

    @classmethod
    def _validate_description(cls):
        description = cls.__doc__

        if not description or not description.strip():
            if not cls._is_generated_by_instructor():
                schema_base = next(base for base in cls.__bases__ if issubclass(base, BaseIOSchema))
                raise ValueError(
                    f"{cls.__name__} must have a non-empty docstring to serve as its description. The model reads it to "
                    "know what this schema is for. Put one under the class line:\n\n"
                    f"    class {cls.__name__}({schema_base.__name__}):\n"
                    '        """What this holds, in one sentence."""'
                )

    @classmethod
    def _is_generated_by_instructor(cls) -> bool:
        return cls.__module__.startswith("instructor.") or hasattr(cls, "from_streaming_response")

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        schema = super().model_json_schema(*args, **kwargs)
        if "description" not in schema and cls.__doc__:
            schema["description"] = inspect.cleandoc(cls.__doc__)
        if "title" not in schema:
            schema["title"] = cls.__name__
        return schema
