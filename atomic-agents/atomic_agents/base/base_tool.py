from typing import Any, Optional, Type, get_args
from abc import ABC, abstractmethod
from pydantic import BaseModel

from atomic_agents.base.base_io_schema import BaseIOSchema
from atomic_agents.base._schema_types import resolve_schema_types


class BaseToolConfig(BaseModel):
    """
    Configuration for a tool.

    Attributes:
        title (Optional[str]): Overrides the default title of the tool.
        description (Optional[str]): Overrides the default description of the tool.
    """

    title: Optional[str] = None
    description: Optional[str] = None


class BaseTool[InputSchema: BaseIOSchema, OutputSchema: BaseIOSchema](ABC):
    """
    Base class for tools within the Atomic Agents framework.

    Tools enable agents to perform specific tasks by providing a standardized interface
    for input and output. Each tool is defined with specific input and output schemas
    that enforce type safety and provide documentation.

    Type Parameters:
        InputSchema: Schema defining the input data, must be a subclass of BaseIOSchema.
        OutputSchema: Schema defining the output data, must be a subclass of BaseIOSchema.

    Attributes:
        config (BaseToolConfig): Configuration for the tool, including optional title and description overrides.
        input_schema (Type[InputSchema]): Schema class defining the input data (derived from generic type parameter).
        output_schema (Type[OutputSchema]): Schema class defining the output data (derived from generic type parameter).
        tool_name (str): The name of the tool, derived from the input schema's title or overridden by the config.
        tool_description (str): Description of the tool, derived from the input schema's description
            or overridden by the config.
    """

    def __init__(self, config: Optional[BaseToolConfig] = None):
        """
        Initializes the BaseTool with an optional configuration override.

        Args:
            config (BaseToolConfig, optional): Configuration for the tool, including optional title and description overrides.
        """
        self.config = config if config is not None else BaseToolConfig()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Keep the cooperative hook used by tracing without caching schema types."""
        super().__init_subclass__(**kwargs)

    @property
    def input_schema(self) -> Type[InputSchema]:
        """Return the input schema resolved through this instance's specialized bases."""
        schemas = resolve_schema_types(self, BaseTool)
        if schemas is not None:
            return schemas[0]
        # Preserve legacy dynamic subclasses that do not forward base parameters.
        if hasattr(self, "__orig_class__"):
            input_schema, _ = get_args(self.__orig_class__)
            return input_schema
        return BaseIOSchema

    @property
    def output_schema(self) -> Type[OutputSchema]:
        """Return the output schema resolved through this instance's specialized bases."""
        schemas = resolve_schema_types(self, BaseTool)
        if schemas is not None:
            return schemas[1]
        # Preserve legacy dynamic subclasses that do not forward base parameters.
        if hasattr(self, "__orig_class__"):
            _, output_schema = get_args(self.__orig_class__)
            return output_schema
        return BaseIOSchema

    @property
    def tool_name(self) -> str:
        """
        Returns the name of the tool.

        Returns:
            str: The name of the tool.
        """
        return self.config.title or self.input_schema.model_json_schema()["title"]

    @property
    def tool_description(self) -> str:
        """
        Returns the description of the tool.

        Returns:
            str: The description of the tool.
        """
        return self.config.description or self.input_schema.model_json_schema()["description"]

    @abstractmethod
    def run(self, params: InputSchema) -> OutputSchema:
        """
        Executes the tool with the provided parameters.

        Args:
            params (InputSchema): Input parameters adhering to the input schema.

        Returns:
            OutputSchema: Output resulting from executing the tool, adhering to the output schema.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        pass
