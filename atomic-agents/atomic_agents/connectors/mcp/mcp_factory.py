import asyncio
import json
import logging
from typing import Any, Dict, List, Type, Optional, Union, Tuple, Protocol, Callable, Coroutine, TypeVar
from contextlib import AsyncExitStack
import shlex
import types

from jsonschema import Draft202012Validator
from referencing import Registry
from pydantic_core import to_jsonable_python
from pydantic import create_model, Field, BaseModel, JsonValue, ValidationError

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
import mcp.types

from atomic_agents.base.base_io_schema import BaseIOSchema
from atomic_agents.base import BaseTool, BaseResource, BasePrompt
from atomic_agents.connectors.mcp.schema_transformer import SchemaTransformer
from atomic_agents.connectors.mcp.mcp_definition_service import (
    _transport_endpoint,
    MCPAttributeType,
    MCPDefinitionService,
    MCPToolDefinition,
    MCPTransportType,
    MCPResourceDefinition,
    MCPPromptDefinition,
)

logger = logging.getLogger(__name__)

_Result = TypeVar("_Result")


class _MCPSessionLoopError(RuntimeError):
    """The borrowed session's loop cannot execute a synchronous operation."""


def _run_on_event_loop(
    loop: Optional[asyncio.AbstractEventLoop], operation: Callable[[], Coroutine[Any, Any, _Result]]
) -> _Result:
    """Run a synchronous MCP operation on the session's owning loop."""
    if loop is None:
        raise _MCPSessionLoopError("A persistent MCP session requires an event loop")
    if loop.is_closed():
        raise _MCPSessionLoopError("The persistent MCP session's event loop is closed")
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None
    if current_loop is loop:
        raise _MCPSessionLoopError("Use the asynchronous MCP API from the session's running event loop")
    if loop.is_running():
        coroutine = operation()
        try:
            pending = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except BaseException:
            coroutine.close()
            raise
        try:
            return pending.result()
        except BaseException:
            pending.cancel()
            raise
    if current_loop is not None:
        raise _MCPSessionLoopError("Use the asynchronous MCP API when another event loop is already running")
    return loop.run_until_complete(operation())


class MCPToolOutputSchema(BaseIOSchema):
    """Generic output schema for dynamically generated MCP tools.

    Used as a fallback when the MCP server does not provide an outputSchema definition.
    Tools with MCP-provided outputSchema will have typed output schemas instead.
    When a result has no content blocks, its structuredContent is returned directly.
    """

    result: Any = Field(..., description="The result returned by the MCP tool.")


class MCPResourceOutputSchema(BaseIOSchema):
    """Generic output schema for dynamically generated MCP resources."""

    content: Any = Field(..., description="The content of the MCP resource.")
    mime_type: Optional[str] = Field(None, description="The MIME type of the resource.")


class MCPPromptOutputSchema(BaseIOSchema):
    """Generic output schema for dynamically generated MCP prompts."""

    content: str = Field(..., description="The content of the MCP prompt.")


class _ModelDumpPayload(Protocol):
    model_dump: Callable[[], dict[str, JsonValue]]


class _TextToolContent(Protocol):
    text: JsonValue | bytes | bytearray


class _DataToolContent(Protocol):
    data: JsonValue


_ToolContentItem = BaseModel | JsonValue | _TextToolContent | _DataToolContent
_ToolResult = BaseModel | JsonValue | tuple[object, ...] | list[object]
_ToolContent = BaseModel | JsonValue | tuple[_ToolContentItem, ...] | list[_ToolContentItem]


class _GeneratedMCPTool(Protocol):
    mcp_tool_name: str
    mcp_input_schema: dict[str, Any]
    mcp_endpoint: str | None
    transport_type: MCPTransportType
    output_schema: type[BaseIOSchema]


def _restore_explicit_nulls(arguments: Any, supplied: Any) -> bool:
    """Restore explicit object members without disturbing defaults or array positions."""
    changed = False
    if isinstance(arguments, dict) and isinstance(supplied, dict):
        for key, item in supplied.items():
            if item is None and key not in arguments:
                arguments[key] = None
                changed = True
            elif key in arguments:
                changed |= _restore_explicit_nulls(arguments[key], item)
    elif isinstance(arguments, (list, tuple)) and isinstance(supplied, (list, tuple)):
        for item, original in zip(arguments, supplied):
            changed |= _restore_explicit_nulls(item, original)
    return changed


def _rejected_nulls(error: Any) -> set[tuple]:
    """Only remove null members rejected by every alternative of a union."""
    if error.instance is None and error.absolute_path and isinstance(error.absolute_path[-1], str):
        return {tuple(error.absolute_path)}
    if error.validator in ("oneOf", "anyOf") and error.context:
        branches = [set() for _ in error.validator_value]
        for child in error.context:
            branches[child.schema_path[0]].update(_rejected_nulls(child))
        return set.intersection(*branches)
    return set()


def _mcp_arguments(params: BaseIOSchema, identifier_name: str, schema: dict | None = None) -> dict[str, Any]:
    """Remove routing metadata and restore any conflicting server argument names."""
    argument_names = getattr(type(params), "__mcp_argument_names__", {})

    def dump(*, exclude_none: bool = False, exclude_unset: bool = False) -> dict[str, Any]:
        values = params.model_dump(exclude={identifier_name}, exclude_none=exclude_none, exclude_unset=exclude_unset)
        return {argument_names.get(name, name): value for name, value in values.items()}

    arguments = dump(exclude_none=True)
    if schema is not None and _restore_explicit_nulls(arguments, dump(exclude_unset=True)):
        try:
            # The chosen Pydantic union member may be narrower than the server's schema.
            validator = Draft202012Validator(schema, registry=Registry())
            # Check the wire representation (e.g. tuples become arrays), but
            # keep the original Python values for the MCP client.
            errors = list(validator.iter_errors(to_jsonable_python(arguments)))
            paths = {path for error in errors for path in _rejected_nulls(error)}
            for *parents, key in paths:
                target = arguments
                for parent in parents:
                    target = target[parent]
                del target[key]
            # A combination of constraints can reject the object as a whole.
            # Preserve the previous payload if we cannot safely repair it.
            if errors and (not paths or not validator.is_valid(to_jsonable_python(arguments))):
                return dump(exclude_none=True)
        except Exception:
            # Malformed or unresolved server schemas must not prevent a tool call.
            logger.debug("Could not check nullable MCP arguments", exc_info=True)
            return dump(exclude_none=True)
    return arguments


def _validated_tool_envelope(tool_result: _ToolResult) -> mcp.types.CallToolResult | None:
    if isinstance(tool_result, mcp.types.CallToolResult):
        return tool_result
    if isinstance(tool_result, dict):
        try:
            return mcp.types.CallToolResult.model_validate(tool_result, strict=True)
        except ValidationError:
            return None
    return None


def _tool_error_diagnostic(envelope: mcp.types.CallToolResult) -> str:
    text_parts = [block.text.strip() for block in envelope.content if isinstance(block, mcp.types.TextContent)]
    return "\n".join(filter(None, text_parts)) or "MCP tool reported an error without text content"


def _raise_tool_execution_error(tool_result: _ToolResult) -> None:
    envelope = _validated_tool_envelope(tool_result)
    if envelope is not None and envelope.isError:
        raise RuntimeError(_tool_error_diagnostic(envelope))


def _validate_structured_tool_output(
    structured_data: JsonValue | _ModelDumpPayload, output_schema: type[BaseIOSchema], tool_name: str
) -> BaseIOSchema:
    if isinstance(structured_data, dict):
        return output_schema(**structured_data)
    elif hasattr(structured_data, "model_dump"):
        model_dump: Callable[[], dict[str, JsonValue]] = getattr(structured_data, "model_dump")
        return output_schema(**model_dump())
    logger.error(
        f"Unexpected structuredContent type for tool '{tool_name}': "
        f"got {type(structured_data).__name__}, expected dict or BaseModel. "
        f"Content: {structured_data!r}"
    )
    raise TypeError(
        f"MCP tool '{tool_name}' returned structuredContent with unexpected type "
        f"{type(structured_data).__name__}. Expected dict or BaseModel."
    )


def _log_invalid_tool_json(text: str | bytes | bytearray, tool_name: str, error: json.JSONDecodeError) -> None:
    logger.debug(
        f"Tool '{tool_name}' content is not valid JSON: {error}. " f"Content preview: {text[:200]!r}..."
        if len(text) > 200
        else f"Content: {text!r}"
    )


def _validate_json_text_tool_output(
    text: JsonValue | bytes | bytearray, output_schema: type[BaseIOSchema], tool_name: str
) -> BaseIOSchema | None:
    try:
        # Invalid adapter text must keep json.loads' native TypeError and the existing data fallback.
        parsed: JsonValue = json.loads(text)  # pyright: ignore[reportArgumentType]
        if isinstance(parsed, dict):
            return output_schema(**parsed)
        logger.debug(
            f"Tool '{tool_name}' content parsed as JSON but was "
            f"{type(parsed).__name__}, not dict. Trying other extraction methods."
        )
    except json.JSONDecodeError as error:
        if isinstance(text, (str, bytes, bytearray)):
            _log_invalid_tool_json(text, tool_name, error)
    except TypeError as error:
        logger.warning(f"Tool '{tool_name}' content.text has unexpected type {type(text).__name__}: {error}")
    return None


def _validate_tool_content_item(
    content_item: _ToolContentItem, output_schema: type[BaseIOSchema], tool_name: str
) -> BaseIOSchema | None:
    if hasattr(content_item, "text"):
        text: JsonValue | bytes | bytearray = getattr(content_item, "text")
        parsed_output = _validate_json_text_tool_output(text, output_schema, tool_name)
        if parsed_output is not None:
            return parsed_output
    if hasattr(content_item, "data"):
        data: JsonValue = getattr(content_item, "data")
        if isinstance(data, dict):
            return output_schema(**data)
    return None


def _validate_tool_content_output(
    content: _ToolContent, output_schema: type[BaseIOSchema], tool_name: str
) -> BaseIOSchema | None:
    if content and isinstance(content, (list, tuple)) and len(content) > 0:
        return _validate_tool_content_item(content[0], output_schema, tool_name)
    return None


def _validate_model_tool_output(
    tool_result: BaseModel, output_schema: type[BaseIOSchema], tool_name: str
) -> BaseIOSchema | None:
    structured_data: JsonValue | _ModelDumpPayload = getattr(tool_result, "structuredContent", None)
    if structured_data is not None:
        return _validate_structured_tool_output(structured_data, output_schema, tool_name)
    elif hasattr(tool_result, "content"):
        content: _ToolContent = getattr(tool_result, "content")
        return _validate_tool_content_output(content, output_schema, tool_name)
    return None


def _validate_mapping_tool_output(tool_result: dict[str, JsonValue], output_schema: type[BaseIOSchema]) -> BaseIOSchema:
    if "structuredContent" in tool_result:
        # Malformed mapping payloads must keep the constructor's native keyword-unpacking TypeError.
        return output_schema(**tool_result["structuredContent"])  # pyright: ignore[reportCallIssue]
    elif "content" in tool_result:
        content = tool_result["content"]
        if isinstance(content, dict):
            return output_schema(**content)
    return output_schema(**tool_result)


def _validate_typed_tool_output(tool_result: _ToolResult, output_schema: type[BaseIOSchema], tool_name: str) -> BaseIOSchema:
    if isinstance(tool_result, BaseModel):
        parsed_output = _validate_model_tool_output(tool_result, output_schema, tool_name)
        if parsed_output is not None:
            return parsed_output
    elif isinstance(tool_result, dict):
        return _validate_mapping_tool_output(tool_result, output_schema)
    logger.error(
        f"Could not parse structured output for tool '{tool_name}'. "
        f"Expected typed output but got: type={type(tool_result).__name__}, "
        f"value={tool_result!r}"
    )
    raise ValueError(
        f"MCP tool '{tool_name}' has outputSchema but returned unparseable result. "
        f"Received type: {type(tool_result).__name__}. Check MCP server implementation."
    )


def _render_generic_tool_output(tool_result: _ToolResult, output_schema: type[BaseIOSchema]) -> BaseIOSchema:
    envelope = _validated_tool_envelope(tool_result)
    if envelope is not None and not envelope.content and envelope.structuredContent is not None:
        return output_schema(**{"result": envelope.structuredContent})

    content: _ToolContent | _ToolResult
    if isinstance(tool_result, BaseModel) and hasattr(tool_result, "content"):
        content = getattr(tool_result, "content")
    elif isinstance(tool_result, dict) and "content" in tool_result:
        content = tool_result["content"]
    else:
        content = tool_result
    return output_schema(**{"result": content})


class MCPFactory:
    """Factory for creating MCP tool classes."""

    def __init__(
        self,
        mcp_endpoint: Optional[str] = None,
        transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
        client_session: Optional[ClientSession] = None,
        event_loop: Optional[asyncio.AbstractEventLoop] = None,
        working_directory: Optional[str] = None,
    ):
        """
        Initialize the factory.

        Args:
            mcp_endpoint: MCP server base URL or explicit /mcp or /sse endpoint (for SSE/HTTP stream),
                or the full command to run the server (for STDIO). Query parameters are preserved.
            transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO)
            client_session: Optional pre-initialized ClientSession for reuse
            event_loop: Session's event loop. It may run continuously on another thread;
                callers on that loop must use the asynchronous APIs.
            working_directory: Optional working directory to use when running STDIO commands
        """
        self.mcp_endpoint = mcp_endpoint
        self.transport_type = transport_type
        self.client_session = client_session
        self.event_loop = event_loop
        self.schema_transformer = SchemaTransformer()
        self.working_directory = working_directory

        # Validate configuration
        if client_session is not None and event_loop is None:
            raise ValueError("When `client_session` is provided an `event_loop` must also be supplied.")
        if not mcp_endpoint and client_session is None:
            raise ValueError("`mcp_endpoint` must be provided when no `client_session` is supplied.")

    def create_tools(self) -> List[Type[BaseTool]]:
        """
        Create tool classes from the configured endpoint or session.

        Returns:
            List of dynamically generated BaseTool subclasses
        """
        tool_definitions = self._fetch_tool_definitions()
        if not tool_definitions:
            return []

        return self._create_tool_classes(tool_definitions)

    def _fetch_tool_definitions(self) -> List[MCPToolDefinition]:
        """
        Fetch tool definitions using the appropriate method.

        Returns:
            List of tool definitions
        """
        if self.client_session is not None:
            # Use existing session
            async def _gather_defs():
                return await MCPDefinitionService.fetch_tool_definitions_from_session(self.client_session)  # pragma: no cover

            return _run_on_event_loop(self.event_loop, _gather_defs)
        else:
            # Create new connection
            service = MCPDefinitionService(
                self.mcp_endpoint,
                self.transport_type,
                self.working_directory,
            )
            return asyncio.run(service.fetch_tool_definitions())

    def _create_tool_classes(self, tool_definitions: List[MCPToolDefinition]) -> List[Type[BaseTool]]:
        """
        Create tool classes from definitions.

        Args:
            tool_definitions: List of tool definitions

        Returns:
            List of dynamically generated BaseTool subclasses
        """
        generated_tools = []

        for definition in tool_definitions:
            try:
                tool_name = definition.name
                tool_description = definition.description or f"Dynamically generated tool for MCP tool: {tool_name}"
                input_schema_dict = definition.input_schema

                # Create input schema
                InputSchema = self.schema_transformer.create_model_from_schema(
                    input_schema_dict,
                    f"{tool_name}InputSchema",
                    tool_name,
                    f"Input schema for {tool_name}",
                    attribute_type=MCPAttributeType.TOOL,
                )

                # Create output schema - use MCP-provided schema if available, otherwise fallback to generic.
                # When a typed output schema is used, _has_typed_output_schema is set on the tool class
                # to enable structured content extraction at runtime (see result processing below).
                output_schema_dict: Optional[Dict[str, Any]] = definition.output_schema
                has_typed_output_schema = False
                if output_schema_dict:
                    # Use the schema transformer to create a proper typed output schema
                    OutputSchema = self.schema_transformer.create_model_from_schema(
                        output_schema_dict,
                        f"{tool_name}OutputSchema",
                        tool_name,
                        f"Output schema for {tool_name}",
                        attribute_type=MCPAttributeType.TOOL,
                        is_output_schema=True,
                    )
                    has_typed_output_schema = True
                else:
                    # Fallback to generic output schema
                    OutputSchema = type(
                        f"{tool_name}OutputSchema", (MCPToolOutputSchema,), {"__doc__": f"Output schema for {tool_name}"}
                    )

                # Async implementation
                async def run_tool_async(self: _GeneratedMCPTool, params: BaseIOSchema) -> BaseIOSchema:
                    bound_tool_name = self.mcp_tool_name
                    bound_mcp_endpoint = self.mcp_endpoint  # May be None when using external session
                    bound_transport_type = self.transport_type
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    bound_working_directory = getattr(self, "working_directory", None)

                    # Get arguments, excluding tool_name
                    arguments = _mcp_arguments(params, "tool_name", self.mcp_input_schema)

                    async def _connect_and_call():
                        stack = AsyncExitStack()
                        try:
                            if bound_transport_type == MCPTransportType.STDIO:
                                # Split the command string into the command and its arguments
                                command_parts = shlex.split(bound_mcp_endpoint)
                                if not command_parts:
                                    raise ValueError("STDIO command string cannot be empty.")
                                command = command_parts[0]
                                args = command_parts[1:]
                                logger.debug(f"Executing tool '{bound_tool_name}' via STDIO: command='{command}', args={args}")
                                server_params = StdioServerParameters(
                                    command=command, args=args, env=None, cwd=bound_working_directory
                                )
                                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                                read_stream, write_stream = stdio_transport
                            elif bound_transport_type == MCPTransportType.HTTP_STREAM:
                                # HTTP Stream transport - use trailing slash to avoid redirect
                                # See: https://github.com/modelcontextprotocol/python-sdk/issues/732
                                http_endpoint = _transport_endpoint(bound_mcp_endpoint, "/mcp/")
                                logger.debug(f"Executing tool '{bound_tool_name}' via HTTP Stream: endpoint={http_endpoint}")
                                http_transport = await stack.enter_async_context(streamablehttp_client(http_endpoint))
                                read_stream, write_stream, _ = http_transport
                            elif bound_transport_type == MCPTransportType.SSE:
                                # SSE transport (deprecated)
                                sse_endpoint = _transport_endpoint(bound_mcp_endpoint, "/sse")
                                logger.debug(f"Executing tool '{bound_tool_name}' via SSE: endpoint={sse_endpoint}")
                                sse_transport = await stack.enter_async_context(sse_client(sse_endpoint))
                                read_stream, write_stream = sse_transport
                            else:
                                available_types = [t.value for t in MCPTransportType]
                                raise ValueError(
                                    f"Unknown transport type: {bound_transport_type}. Available transport types: {available_types}"
                                )

                            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                            await session.initialize()

                            # Ensure arguments is a dict, even if empty
                            call_args = arguments if isinstance(arguments, dict) else {}
                            tool_result = await session.call_tool(name=bound_tool_name, arguments=call_args)
                            return tool_result
                        finally:
                            await stack.aclose()

                    async def _call_with_persistent_session():
                        # Ensure arguments is a dict, even if empty
                        call_args = arguments if isinstance(arguments, dict) else {}
                        return await persistent_session.call_tool(name=bound_tool_name, arguments=call_args)

                    try:
                        if persistent_session is not None:
                            # Use the always‑on session/loop supplied at construction time.
                            tool_result = await _call_with_persistent_session()
                        else:
                            # Legacy behaviour – open a fresh connection per invocation.
                            tool_result = await _connect_and_call()

                        _raise_tool_execution_error(tool_result)
                        output_schema = self.output_schema
                        if getattr(self, "_has_typed_output_schema", False):
                            return _validate_typed_tool_output(tool_result, output_schema, bound_tool_name)
                        return _render_generic_tool_output(tool_result, output_schema)

                    except Exception as error:
                        logger.error(f"Error executing MCP tool '{bound_tool_name}': {error}", exc_info=True)
                        raise RuntimeError(f"Failed to execute MCP tool '{bound_tool_name}': {error}") from error

                # Create sync wrapper
                def run_tool_sync(self, params: InputSchema) -> OutputSchema:  # type: ignore
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    loop: Optional[asyncio.AbstractEventLoop] = getattr(self, "_event_loop", None)

                    if persistent_session is not None:
                        # Use the always‑on session/loop supplied at construction time.
                        try:
                            return _run_on_event_loop(loop, lambda: self.arun(params))
                        except (AttributeError, _MCPSessionLoopError) as e:
                            raise RuntimeError(f"Failed to execute MCP tool '{self.mcp_tool_name}': {e}") from e
                    else:
                        # Legacy behaviour – run in new event loop.
                        return asyncio.run(self.arun(params))

                # Create the tool class using types.new_class() instead of type()
                attrs = {
                    "arun": run_tool_async,
                    "run": run_tool_sync,
                    "__doc__": tool_description,
                    "mcp_tool_name": tool_name,
                    "mcp_input_schema": input_schema_dict,
                    "mcp_endpoint": self.mcp_endpoint,
                    "transport_type": self.transport_type,
                    "_client_session": self.client_session,
                    "_event_loop": self.event_loop,
                    "working_directory": self.working_directory,
                    "_has_typed_output_schema": has_typed_output_schema,
                }

                # Create the class using new_class() for proper generic type support
                tool_class = types.new_class(
                    tool_name, (BaseTool[InputSchema, OutputSchema],), {}, lambda ns: ns.update(attrs)
                )

                # Add the input_schema and output_schema class attributes explicitly
                # since they might not be properly inherited with types.new_class
                setattr(tool_class, "input_schema", InputSchema)
                setattr(tool_class, "output_schema", OutputSchema)

                generated_tools.append(tool_class)

            except Exception as e:
                logger.error(f"Error generating class for tool '{definition.name}': {e}", exc_info=True)
                continue

        return generated_tools

    def create_orchestrator_schema(
        self,
        tools: Optional[List[Type[BaseTool]]] = None,
        resources: Optional[List[Type[BaseResource]]] = None,
        prompts: Optional[List[Type[BasePrompt]]] = None,
    ) -> Optional[Type[BaseIOSchema]]:
        """
        Create an orchestrator schema for the given tools.

        Args:
            tools: List of tool classes
            resources: List of resource classes
            prompts: List of prompt classes

        Returns:
            Orchestrator schema or None if no tools provided
        """
        if tools is None and resources is None and prompts is None:
            logger.warning("No tools/resources/prompts provided to create orchestrator schema")
            return None
        if tools is None:
            tools = []
        if resources is None:
            resources = []
        if prompts is None:
            prompts = []

        tool_schemas = [ToolClass.input_schema for ToolClass in tools]
        resource_schemas = [ResourceClass.input_schema for ResourceClass in resources]
        prompt_schemas = [PromptClass.input_schema for PromptClass in prompts]

        # Build runtime Union types for each attribute group when present
        field_defs = {}

        if tool_schemas:
            ToolUnion = Union[tuple(tool_schemas)]
            field_defs["tool_parameters"] = (
                ToolUnion,
                Field(
                    ...,
                    description="The parameters for the selected tool, matching its specific schema (which includes the 'tool_name').",
                ),
            )

        if resource_schemas:
            ResourceUnion = Union[tuple(resource_schemas)]
            field_defs["resource_parameters"] = (
                ResourceUnion,
                Field(
                    ...,
                    description="The parameters for the selected resource, matching its specific schema (which includes the 'resource_name').",
                ),
            )

        if prompt_schemas:
            PromptUnion = Union[tuple(prompt_schemas)]
            field_defs["prompt_parameters"] = (
                PromptUnion,
                Field(
                    ...,
                    description="The parameters for the selected prompt, matching its specific schema (which includes the 'prompt_name').",
                ),
            )

        if not field_defs:
            logger.warning("No schemas available to create orchestrator union")
            return None

        # Dynamically create the output schema with the appropriate fields
        orchestrator_schema = create_model(
            "MCPOrchestratorOutputSchema",
            __doc__="Output schema for the MCP Orchestrator Agent. Contains the parameters for the selected tool/resource/prompt.",
            __base__=BaseIOSchema,
            **field_defs,
        )

        return orchestrator_schema

    def create_resources(self) -> List[Type[BaseResource]]:
        """
        Create resource classes from the configured endpoint or session.

        Returns:
            List of dynamically generated resource classes
        """
        resource_definitions = self._fetch_resource_definitions()
        if not resource_definitions:
            return []

        return self._create_resource_classes(resource_definitions)

    def _fetch_resource_definitions(self) -> List[MCPResourceDefinition]:
        """
        Fetch resource definitions using the appropriate method.

        Returns:
            List of resource definitions
        """
        if self.client_session is not None:
            # Use existing session
            async def _gather_defs():
                return await MCPDefinitionService.fetch_resource_definitions_from_session(
                    self.client_session
                )  # pragma: no cover

            return _run_on_event_loop(self.event_loop, _gather_defs)
        else:
            # Create new connection
            service = MCPDefinitionService(
                self.mcp_endpoint,
                self.transport_type,
                self.working_directory,
            )
            return asyncio.run(service.fetch_resource_definitions())

    def _create_resource_classes(self, resource_definitions: List[MCPResourceDefinition]) -> List[Type[BaseResource]]:
        """
        Create resource classes from definitions.

        Args:
            resource_definitions: List of resource definitions

        Returns:
            List of dynamically generated resource classes
        """
        generated_resources = []

        for definition in resource_definitions:
            try:
                resource_name = definition.name
                resource_description = (
                    definition.description or f"Dynamically generated resource for MCP resource: {resource_name}"
                )
                uri = definition.uri
                mime_type = definition.mime_type

                InputSchema = self.schema_transformer.create_model_from_schema(
                    definition.input_schema,
                    f"{resource_name}InputSchema",
                    resource_name,
                    f"Input schema for {resource_name}",
                    attribute_type=MCPAttributeType.RESOURCE,
                )

                # Create output schema
                OutputSchema = type(
                    f"{resource_name}OutputSchema",
                    (MCPResourceOutputSchema,),
                    {"__doc__": f"Output schema for {resource_name}"},
                )

                # Async implementation
                async def read_resource_async(self, params: InputSchema) -> OutputSchema:  # type: ignore
                    bound_uri = self.uri
                    bound_mcp_endpoint = self.mcp_endpoint  # May be None when using external session
                    bound_transport_type = self.transport_type
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    bound_working_directory = getattr(self, "working_directory", None)

                    arguments = _mcp_arguments(params, "resource_name")

                    async def _connect_and_read():
                        stack = AsyncExitStack()
                        try:
                            if bound_transport_type == MCPTransportType.STDIO:
                                # Split the command string into the command and its arguments
                                command_parts = shlex.split(bound_mcp_endpoint)
                                if not command_parts:
                                    raise ValueError("STDIO command string cannot be empty.")
                                command = command_parts[0]
                                args = command_parts[1:]
                                logger.debug(
                                    f"Reading resource '{self.mcp_resource_name}' via STDIO: command='{command}', args={args}"
                                )
                                server_params = StdioServerParameters(
                                    command=command, args=args, env=None, cwd=bound_working_directory
                                )
                                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                                read_stream, write_stream = stdio_transport
                            elif bound_transport_type == MCPTransportType.HTTP_STREAM:
                                # HTTP Stream transport - use trailing slash to avoid redirect
                                # See: https://github.com/modelcontextprotocol/python-sdk/issues/732
                                http_endpoint = _transport_endpoint(bound_mcp_endpoint, "/mcp/")
                                logger.debug(
                                    f"Reading resource '{self.mcp_resource_name}' via HTTP Stream: endpoint={http_endpoint}"
                                )
                                http_transport = await stack.enter_async_context(streamablehttp_client(http_endpoint))
                                read_stream, write_stream, _ = http_transport
                            elif bound_transport_type == MCPTransportType.SSE:
                                # SSE transport (deprecated)
                                sse_endpoint = _transport_endpoint(bound_mcp_endpoint, "/sse")
                                logger.debug(f"Reading resource '{self.mcp_resource_name}' via SSE: endpoint={sse_endpoint}")
                                sse_transport = await stack.enter_async_context(sse_client(sse_endpoint))
                                read_stream, write_stream = sse_transport
                            else:
                                available_types = [t.value for t in MCPTransportType]
                                raise ValueError(
                                    f"Unknown transport type: {bound_transport_type}. Available transport types: {available_types}"
                                )

                            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                            await session.initialize()

                            # Substitute URI placeholders with provided parameters when available.
                            call_args = arguments if isinstance(arguments, dict) else {}
                            # If params contain keys, format the URI template.
                            try:
                                concrete_uri = bound_uri.format(**call_args) if call_args else bound_uri
                            except Exception:
                                concrete_uri = bound_uri
                            resource_result: mcp.types.ReadResourceResult = await session.read_resource(uri=concrete_uri)
                            return resource_result
                        finally:
                            await stack.aclose()

                    async def _read_with_persistent_session():
                        call_args = arguments if isinstance(arguments, dict) else {}

                        try:
                            concrete_uri_p = bound_uri.format(**call_args) if call_args else bound_uri
                        except Exception:
                            concrete_uri_p = bound_uri

                        return await persistent_session.read_resource(uri=concrete_uri_p)

                    try:
                        if persistent_session is not None:
                            # Use the always‑on session/loop supplied at construction time.
                            resource_result = await _read_with_persistent_session()
                        else:
                            # Legacy behaviour – open a fresh connection per invocation.
                            resource_result = await _connect_and_read()

                        # Process the result
                        if isinstance(resource_result, BaseModel) and hasattr(resource_result, "contents"):
                            actual_content = resource_result.contents
                            # MCP stores mimeType in each content item, not on the result itself
                            if actual_content and len(actual_content) > 0:
                                # Get mimeType from the first content item
                                first_content = actual_content[0]
                                actual_mime = getattr(first_content, "mimeType", self._mime_type)
                            else:
                                actual_mime = self._mime_type
                        elif isinstance(resource_result, dict) and "contents" in resource_result:
                            actual_content = resource_result["contents"]
                            actual_mime = resource_result.get("mime_type", self._mime_type)
                        else:
                            actual_content = resource_result
                            actual_mime = self._mime_type

                        return self.output_schema(content=actual_content, mime_type=actual_mime)

                    except Exception as e:
                        logger.error(f"Error reading MCP resource '{self.mcp_resource_name}': {e}", exc_info=True)
                        raise RuntimeError(f"Failed to read MCP resource '{self.mcp_resource_name}': {e}") from e

                # Create sync wrapper
                def read_resource_sync(self, params: InputSchema) -> OutputSchema:  # type: ignore
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    loop: Optional[asyncio.AbstractEventLoop] = getattr(self, "_event_loop", None)

                    if persistent_session is not None:
                        # Use the always‑on session/loop supplied at construction time.
                        try:
                            return _run_on_event_loop(loop, lambda: self.aread(params))
                        except (AttributeError, _MCPSessionLoopError) as e:
                            raise RuntimeError(f"Failed to read MCP resource '{self.mcp_resource_name}': {e}") from e
                    else:
                        # Legacy behaviour – run in new event loop.
                        return asyncio.run(self.aread(params))

                # Create the resource class using types.new_class() instead of type()
                attrs = {
                    "aread": read_resource_async,
                    "read": read_resource_sync,
                    "__doc__": resource_description,
                    "mcp_resource_name": resource_name,
                    "mcp_endpoint": self.mcp_endpoint,
                    "transport_type": self.transport_type,
                    "_client_session": self.client_session,
                    "_event_loop": self.event_loop,
                    "working_directory": self.working_directory,
                    "uri": uri,
                    "_mime_type": mime_type,
                }

                # Create the class using new_class() for proper generic type support
                resource_class = types.new_class(
                    resource_name, (BaseResource[InputSchema, OutputSchema],), {}, lambda ns: ns.update(attrs)
                )

                # Add the input_schema and output_schema class attributes explicitly
                setattr(resource_class, "input_schema", InputSchema)
                setattr(resource_class, "output_schema", OutputSchema)

                generated_resources.append(resource_class)

            except Exception as e:
                logger.error(f"Error generating class for resource '{definition.name}': {e}", exc_info=True)
                continue

        return generated_resources

    def create_prompts(self) -> List[Type[BasePrompt]]:
        """
        Create prompt classes from the configured endpoint or session.

        Returns:
            List of dynamically generated prompt classes
        """
        prompt_definitions = self._fetch_prompt_definitions()
        if not prompt_definitions:
            return []

        return self._create_prompt_classes(prompt_definitions)

    def _fetch_prompt_definitions(self) -> List[MCPPromptDefinition]:
        """
        Fetch prompt definitions using the appropriate method.

        Returns:
            List of prompt definitions
        """
        if self.client_session is not None:
            # Use existing session
            async def _gather_defs():
                return await MCPDefinitionService.fetch_prompt_definitions_from_session(
                    self.client_session
                )  # pragma: no cover

            return _run_on_event_loop(self.event_loop, _gather_defs)
        else:
            # Create new connection
            service = MCPDefinitionService(
                self.mcp_endpoint,
                self.transport_type,
                self.working_directory,
            )
            return asyncio.run(service.fetch_prompt_definitions())

    def _create_prompt_classes(self, prompt_definitions: List[MCPPromptDefinition]) -> List[Type[BasePrompt]]:
        """
        Create prompt classes from definitions.

        Args:
            prompt_definitions: List of prompt definitions

        Returns:
            List of dynamically generated prompt classes
        """
        generated_prompts = []

        for definition in prompt_definitions:
            try:
                prompt_name = definition.name
                prompt_description = definition.description or f"Dynamically generated prompt for MCP prompt: {prompt_name}"

                InputSchema = self.schema_transformer.create_model_from_schema(
                    definition.input_schema,
                    f"{prompt_name}InputSchema",
                    prompt_name,
                    f"Input schema for {prompt_name}",
                    attribute_type=MCPAttributeType.PROMPT,
                )

                # Create output schema
                OutputSchema = type(
                    f"{prompt_name}OutputSchema", (MCPPromptOutputSchema,), {"__doc__": f"Output schema for {prompt_name}"}
                )

                # Async implementation
                async def generate_prompt_async(self, params: InputSchema) -> OutputSchema:  # type: ignore
                    bound_prompt_name = self.mcp_prompt_name
                    bound_mcp_endpoint = self.mcp_endpoint  # May be None when using external session
                    bound_transport_type = self.transport_type
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    bound_working_directory = getattr(self, "working_directory", None)

                    # Get arguments
                    arguments = _mcp_arguments(params, "prompt_name")

                    async def _connect_and_generate():
                        stack = AsyncExitStack()
                        try:
                            if bound_transport_type == MCPTransportType.STDIO:
                                # Split the command string into the command and its arguments
                                command_parts = shlex.split(bound_mcp_endpoint)
                                if not command_parts:
                                    raise ValueError("STDIO command string cannot be empty.")
                                command = command_parts[0]
                                args = command_parts[1:]
                                logger.debug(
                                    f"Getting prompt '{bound_prompt_name}' via STDIO: command='{command}', args={args}"
                                )
                                server_params = StdioServerParameters(
                                    command=command, args=args, env=None, cwd=bound_working_directory
                                )
                                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                                read_stream, write_stream = stdio_transport
                            elif bound_transport_type == MCPTransportType.HTTP_STREAM:
                                # HTTP Stream transport - use trailing slash to avoid redirect
                                # See: https://github.com/modelcontextprotocol/python-sdk/issues/732
                                http_endpoint = _transport_endpoint(bound_mcp_endpoint, "/mcp/")
                                logger.debug(f"Getting prompt '{bound_prompt_name}' via HTTP Stream: endpoint={http_endpoint}")
                                http_transport = await stack.enter_async_context(streamablehttp_client(http_endpoint))
                                read_stream, write_stream, _ = http_transport
                            elif bound_transport_type == MCPTransportType.SSE:
                                # SSE transport (deprecated)
                                sse_endpoint = _transport_endpoint(bound_mcp_endpoint, "/sse")
                                logger.debug(f"Getting prompt '{bound_prompt_name}' via SSE: endpoint={sse_endpoint}")
                                sse_transport = await stack.enter_async_context(sse_client(sse_endpoint))
                                read_stream, write_stream = sse_transport
                            else:
                                available_types = [t.value for t in MCPTransportType]
                                raise ValueError(
                                    f"Unknown transport type: {bound_transport_type}. Available transport types: {available_types}"
                                )

                            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                            await session.initialize()

                            # Ensure arguments is a dict, even if empty
                            call_args = arguments if isinstance(arguments, dict) else {}
                            prompt_result = await session.get_prompt(name=bound_prompt_name, arguments=call_args)
                            return prompt_result
                        finally:
                            await stack.aclose()

                    async def _get_with_persistent_session():
                        # Ensure arguments is a dict, even if empty
                        call_args = arguments if isinstance(arguments, dict) else {}
                        return await persistent_session.get_prompt(name=bound_prompt_name, arguments=call_args)

                    try:
                        if persistent_session is not None:
                            # Use the always‑on session/loop supplied at construction time.
                            prompt_result = await _get_with_persistent_session()
                        else:
                            # Legacy behaviour – open a fresh connection per invocation.
                            prompt_result = await _connect_and_generate()

                        # Process the result
                        messages = None
                        if isinstance(prompt_result, BaseModel) and hasattr(prompt_result, "messages"):
                            messages = prompt_result.messages
                        elif isinstance(prompt_result, dict) and "messages" in prompt_result:
                            messages = prompt_result["messages"]
                        else:
                            raise Exception("Prompt response has no messages.")

                        texts = []
                        for message in messages:
                            if isinstance(message, BaseModel) and hasattr(message, "content"):
                                content = message.content  # type: ignore
                            elif isinstance(message, dict) and "content" in message:
                                content = message["content"]
                            else:
                                content = message

                            if isinstance(content, str):
                                texts.append(content)
                            elif isinstance(content, dict):
                                texts.append(content.get("text", ""))
                            elif isinstance(getattr(content, "text", None), str):
                                texts.append(content.text)  # type: ignore
                            else:
                                texts.append(str(content))
                        final_content = "\n\n".join(texts)

                        return self.output_schema(content=final_content)

                    except Exception as e:
                        logger.error(f"Error getting MCP prompt '{bound_prompt_name}': {e}", exc_info=True)
                        raise RuntimeError(f"Failed to get MCP prompt '{bound_prompt_name}': {e}") from e

                # Create sync wrapper
                def generate_prompt_sync(self, params: InputSchema) -> OutputSchema:  # type: ignore
                    persistent_session: Optional[ClientSession] = getattr(self, "_client_session", None)
                    loop: Optional[asyncio.AbstractEventLoop] = getattr(self, "_event_loop", None)

                    if persistent_session is not None:
                        # Use the always‑on session/loop supplied at construction time.
                        try:
                            return _run_on_event_loop(loop, lambda: self.agenerate(params))
                        except (AttributeError, _MCPSessionLoopError) as e:
                            raise RuntimeError(f"Failed to get MCP prompt '{self.mcp_prompt_name}': {e}") from e
                    else:
                        # Legacy behaviour – run in new event loop.
                        return asyncio.run(self.agenerate(params))

                # Create the prompt class using types.new_class() instead of type()
                attrs = {
                    "agenerate": generate_prompt_async,
                    "generate": generate_prompt_sync,
                    "__doc__": prompt_description,
                    "mcp_prompt_name": prompt_name,
                    "mcp_endpoint": self.mcp_endpoint,
                    "transport_type": self.transport_type,
                    "_client_session": self.client_session,
                    "_event_loop": self.event_loop,
                    "working_directory": self.working_directory,
                }

                # Create the class using new_class() for proper generic type support
                prompt_class = types.new_class(
                    prompt_name, (BasePrompt[InputSchema, OutputSchema],), {}, lambda ns: ns.update(attrs)
                )

                # Add the input_schema and output_schema class attributes explicitly
                setattr(prompt_class, "input_schema", InputSchema)
                setattr(prompt_class, "output_schema", OutputSchema)

                generated_prompts.append(prompt_class)

            except Exception as e:
                logger.error(f"Error generating class for prompt '{definition.name}': {e}", exc_info=True)
                continue

        return generated_prompts


# Public API functions
def fetch_mcp_tools(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    event_loop: Optional[asyncio.AbstractEventLoop] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BaseTool]]:
    """
    Connects to an MCP server via SSE, HTTP Stream or STDIO, discovers tool definitions, and dynamically generates
    synchronous Atomic Agents compatible BaseTool subclasses for each tool.
    Each generated tool will establish its own connection when its `run` method is called.

    Args:
        mcp_endpoint: URL of the MCP server or command for STDIO.
        transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO).
        client_session: Optional pre-initialized ClientSession for reuse.
        event_loop: Optional event loop for running asynchronous operations.
        working_directory: Optional working directory for STDIO.
    """
    factory = MCPFactory(mcp_endpoint, transport_type, client_session, event_loop, working_directory)
    return factory.create_tools()


async def fetch_mcp_tools_async(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.STDIO,
    *,
    client_session: Optional[ClientSession] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BaseTool]]:
    """
    Asynchronously connects to an MCP server and dynamically generates BaseTool subclasses for each tool.
    Must be called within an existing asyncio event loop context.

    Args:
        mcp_endpoint: URL of the MCP server (for HTTP/SSE) or command for STDIO.
        transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO).
        client_session: Optional pre-initialized ClientSession for reuse.
        working_directory: Optional working directory for STDIO transport.
    """
    if client_session is not None:
        tool_defs = await MCPDefinitionService.fetch_tool_definitions_from_session(client_session)
        factory = MCPFactory(mcp_endpoint, transport_type, client_session, asyncio.get_running_loop(), working_directory)
    else:
        service = MCPDefinitionService(mcp_endpoint, transport_type, working_directory)
        tool_defs = await service.fetch_tool_definitions()
        factory = MCPFactory(mcp_endpoint, transport_type, None, None, working_directory)

    return factory._create_tool_classes(tool_defs)


def create_mcp_orchestrator_schema(
    tools: Optional[List[Type[BaseTool]]] = None,
    resources: Optional[List[Type[BaseResource]]] = None,
    prompts: Optional[List[Type[BasePrompt]]] = None,
) -> Optional[Type[BaseIOSchema]]:
    """
    Creates a schema for the MCP Orchestrator's output using the Union of all tool input schemas.

    Args:
        tools: List of dynamically generated MCP tool classes

    Returns:
        A Pydantic model class to be used as the output schema for an orchestrator agent
    """
    # Bypass constructor validation since orchestrator schema does not require endpoint or session
    factory = object.__new__(MCPFactory)
    return MCPFactory.create_orchestrator_schema(factory, tools, resources, prompts)


def fetch_mcp_attributes_with_schema(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    event_loop: Optional[asyncio.AbstractEventLoop] = None,
    working_directory: Optional[str] = None,
) -> Tuple[List[Type[BaseTool]], List[Type[BaseResource]], List[Type[BasePrompt]], Optional[Type[BaseIOSchema]]]:
    """
    Fetches MCP tools and creates an orchestrator schema for them. Returns both as a tuple.

    Args:
        mcp_endpoint: URL of the MCP server or command for STDIO.
        transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO).
        client_session: Optional pre-initialized ClientSession for reuse.
        event_loop: Optional event loop for running asynchronous operations.
        working_directory: Optional working directory for STDIO.

    Returns:
        A tuple containing:
        - List of dynamically generated tool classes
        - List of dynamically generated resource classes
        - List of dynamically generated prompt classes
        - Orchestrator output schema with Union of tool input schemas, or None if no tools found.
    """
    factory = MCPFactory(mcp_endpoint, transport_type, client_session, event_loop, working_directory)
    tools = factory.create_tools()
    resources = factory.create_resources()
    prompts = factory.create_prompts()
    if not tools and not resources and not prompts:
        return [], [], [], None

    orchestrator_schema = factory.create_orchestrator_schema(tools, resources, prompts)
    return tools, resources, prompts, orchestrator_schema


# Resource / Prompt convenience API
def fetch_mcp_resources(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    event_loop: Optional[asyncio.AbstractEventLoop] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BaseResource]]:
    """
    Fetch resource classes from an MCP server (sync).
    """
    factory = MCPFactory(mcp_endpoint, transport_type, client_session, event_loop, working_directory)
    return factory.create_resources()


async def fetch_mcp_resources_async(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BaseResource]]:
    """
    Async version of fetch_mcp_resources. Call from within an event loop.
    """
    if client_session is not None:
        resource_defs = await MCPDefinitionService.fetch_resource_definitions_from_session(client_session)
        factory = MCPFactory(mcp_endpoint, transport_type, client_session, asyncio.get_running_loop(), working_directory)
    else:
        service = MCPDefinitionService(mcp_endpoint, transport_type, working_directory)
        resource_defs = await service.fetch_resource_definitions()
        factory = MCPFactory(mcp_endpoint, transport_type, None, None, working_directory)

    return factory._create_resource_classes(resource_defs)


def fetch_mcp_prompts(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    event_loop: Optional[asyncio.AbstractEventLoop] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BasePrompt]]:
    """
    Fetch prompt classes from an MCP server (sync).
    """
    factory = MCPFactory(mcp_endpoint, transport_type, client_session, event_loop, working_directory)
    return factory.create_prompts()


async def fetch_mcp_prompts_async(
    mcp_endpoint: Optional[str] = None,
    transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
    *,
    client_session: Optional[ClientSession] = None,
    working_directory: Optional[str] = None,
) -> List[Type[BasePrompt]]:
    """
    Async version of fetch_mcp_prompts. Call from within an event loop.
    """
    if client_session is not None:
        prompt_defs = await MCPDefinitionService.fetch_prompt_definitions_from_session(client_session)
        factory = MCPFactory(mcp_endpoint, transport_type, client_session, asyncio.get_running_loop(), working_directory)
    else:
        service = MCPDefinitionService(mcp_endpoint, transport_type, working_directory)
        prompt_defs = await service.fetch_prompt_definitions()
        factory = MCPFactory(mcp_endpoint, transport_type, None, None, working_directory)

    return factory._create_prompt_classes(prompt_defs)
