from typing import Any, Optional, Type
from abc import ABC, abstractmethod

from atomic_agents.base._checked_config import CheckedConfig
from atomic_agents.base.base_io_schema import BaseIOSchema
from atomic_agents.base._schema_types import resolve_component_schemas, schema_property


class BaseResourceConfig(CheckedConfig):
    """
    Configuration for a resource.

    Attributes:
        title (Optional[str]): Overrides the default title of the resource.
        description (Optional[str]): Overrides the default description of the resource.
    """

    title: Optional[str] = None
    description: Optional[str] = None


class BaseResource[InputSchema: BaseIOSchema, OutputSchema: BaseIOSchema](ABC):
    """
    Base class for resources within the Atomic Agents framework.

    Resources enable agents to perform specific tasks by providing a standardized interface
    for input and output. Each resource is defined with specific input and output schemas
    that enforce type safety and provide documentation.

    Type Parameters:
        InputSchema: Schema defining the input data, must be a subclass of BaseIOSchema.
        OutputSchema: Schema defining the output data, must be a subclass of BaseIOSchema.

    Attributes:
        config (BaseResourceConfig): Configuration for the resource, including optional title and description overrides.
        input_schema (Type[InputSchema]): Schema class defining the input data (derived from generic type parameter).
        output_schema (Type[OutputSchema]): Schema class defining the output data (derived from generic type parameter).
        resource_name (str): The name of the resource, derived from the input schema's title or overridden by the config.
        resource_description (str): Description of the resource, derived from the input schema's description
            or overridden by the config.
    """

    def __init__(self, config: Optional[BaseResourceConfig] = None):
        """
        Initializes the BaseResource with an optional configuration override.

        Args:
            config (BaseResourceConfig, optional): Configuration for the resource, including optional title
                and description overrides. If omitted, a new configuration is created for this instance.
        """
        self.config = config if config is not None else BaseResourceConfig()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Cooperate with other subclass hooks without caching schema types."""
        super().__init_subclass__(**kwargs)

    @schema_property
    def input_schema(self) -> Type[InputSchema]:
        """The input schema this resource was declared with. The class gives it too."""
        return resolve_component_schemas(self, BaseResource)[0]

    @schema_property
    def output_schema(self) -> Type[OutputSchema]:
        """The output schema this resource was declared with. The class gives it too."""
        return resolve_component_schemas(self, BaseResource)[1]

    @property
    def resource_name(self) -> str:
        """
        Returns the name of the resource.

        Returns:
            str: The name of the resource.
        """
        return self.config.title or self.input_schema.model_json_schema()["title"]

    @property
    def resource_description(self) -> str:
        """
        Returns the description of the resource.

        Returns:
            str: The description of the resource.
        """
        return self.config.description or self.input_schema.model_json_schema()["description"]

    @abstractmethod
    def read(self, params: InputSchema) -> OutputSchema:
        """
        Executes the resource with the provided parameters.

        Args:
            params (InputSchema): Input parameters adhering to the input schema.

        Returns:
            OutputSchema: Output resulting from executing the resource, adhering to the output schema.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        pass
