"""Module for fetching tool definitions from MCP endpoints."""

import logging
import re
import shlex
import sys
from contextlib import AsyncExitStack
from typing import List, NamedTuple, Optional, Dict, Any, Callable, Awaitable, TypeVar, Union
from enum import Enum

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError
import mcp.types as types
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

logger = logging.getLogger(__name__)


PageType = TypeVar(
    "PageType",
    types.ListToolsResult,
    types.ListResourcesResult,
    types.ListResourceTemplatesResult,
    types.ListPromptsResult,
)
ItemType = TypeVar("ItemType", types.Tool, types.Resource, types.ResourceTemplate, types.Prompt)


async def _fetch_all_pages(
    first_page: PageType,
    list_next: Callable[[str], Awaitable[PageType]],
    get_items: Callable[[PageType], List[ItemType]],
) -> List[ItemType]:
    """Collect an MCP list response, following its opaque continuation cursors."""
    response = first_page
    items = list(get_items(response) or [])
    cursor = getattr(response, "nextCursor", None)
    seen_cursors: set[str] = set()
    while isinstance(cursor, str):
        if cursor in seen_cursors:
            raise RuntimeError("MCP pagination returned a repeated cursor")
        seen_cursors.add(cursor)
        response = await list_next(cursor)
        items.extend(get_items(response) or [])
        cursor = getattr(response, "nextCursor", None)
    return items


def _transport_endpoint(endpoint: Optional[str], suffix: str) -> str:
    """Resolve a base URL while preserving an explicit transport endpoint."""
    if endpoint is None:
        raise ValueError("Endpoint is required")
    parts = urlsplit(endpoint)
    if parts.path.rstrip("/").endswith(suffix.rstrip("/")):
        return endpoint
    path = parts.path.rstrip("/") + suffix
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


_URI_EXPRESSION = re.compile(r"\{([^}]+)\}")


def _query_parameter_names(expression: str) -> List[str]:
    """Return the names in a query expression such as ``?query,limit``, or an empty list for any other expression."""
    return expression[1:].split(",") if expression[0] in "?&" else []


def _expand_resource_uri(uri_template: str, arguments: Dict[str, Any]) -> str:
    """Fill in a resource's URI template, leaving out the query parameters without a value."""

    def expand_query(match: re.Match[str]) -> str:
        names = _query_parameter_names(match[1])
        if not names:
            return match[0]
        query = urlencode({name: arguments[name] for name in names if name in arguments}, quote_via=quote)
        return match[1][0] + query if query else ""

    uri = _URI_EXPRESSION.sub(expand_query, uri_template)
    try:
        return uri.format(**arguments) if arguments else uri
    except Exception:
        return uri


# Text in quotes, escaped characters, and any other backslash.
_STDIO_BACKSLASHES = re.compile(r"""("(?:\\.|[^"\\])*"|'[^']*'|\\[\\\s"'])|\\""", re.DOTALL)


def _split_stdio_command(command: str) -> List[str]:
    """Split a STDIO command string into the program and its arguments, keeping unquoted Windows paths intact."""
    if sys.platform == "win32":
        # shlex would drop these backslashes, turning C:\tools\server.exe into C:toolsserver.exe.
        command = _STDIO_BACKSLASHES.sub(lambda match: match[1] or r"\\", command)
    return shlex.split(command)


class MCPTransportType(Enum):
    """Enum for MCP transport types."""

    SSE = "sse"
    HTTP_STREAM = "http_stream"
    STDIO = "stdio"


class MCPAttributeType:
    """MCP attribute types."""

    TOOL = "tool"
    RESOURCE = "resource"
    PROMPT = "prompt"


class MCPToolDefinition(NamedTuple):
    """Definition of an MCP tool."""

    name: str
    description: Optional[str]
    input_schema: Dict[str, Any]
    output_schema: Optional[Dict[str, Any]] = None


class MCPResourceDefinition(NamedTuple):
    """Definition of an MCP resource."""

    name: str
    description: Optional[str]
    uri: str
    input_schema: Dict[str, Any]
    mime_type: Optional[str] = None


class MCPPromptDefinition(NamedTuple):
    """Definition of an MCP prompt/template."""

    name: str
    description: Optional[str]
    input_schema: Dict[str, Any]
    # required: List[str]  # A list of required argument names


class MCPDefinitionService:
    """Service for fetching tool definitions from MCP endpoints."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
        working_directory: Optional[str] = None,
    ):
        """
        Initialize the service.

        Args:
            endpoint: MCP server base URL or explicit /mcp or /sse endpoint (for SSE/HTTP stream),
                or command string (for STDIO). Query parameters are preserved.
            transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO)
            working_directory: Optional working directory to use when running STDIO commands
        """
        self.endpoint = endpoint
        self.transport_type = transport_type
        self.working_directory = working_directory

    async def fetch_tool_definitions(self) -> List[MCPToolDefinition]:
        """
        Fetch tool definitions from the configured endpoint.

        Returns:
            List of tool definitions

        Raises:
            ConnectionError: If connection to the MCP server fails
            ValueError: If the STDIO command string is empty
            RuntimeError: For other unexpected errors
        """
        if not self.endpoint:
            raise ValueError("Endpoint is required")

        definitions = []
        stack = AsyncExitStack()
        try:
            if self.transport_type == MCPTransportType.STDIO:
                # STDIO transport
                command_parts = _split_stdio_command(self.endpoint)
                if not command_parts:
                    raise ValueError("STDIO command string cannot be empty.")
                command = command_parts[0]
                args = command_parts[1:]
                logger.info(f"Attempting STDIO connection with command='{command}', args={args}")
                server_params = StdioServerParameters(command=command, args=args, env=None, cwd=self.working_directory)
                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                read_stream, write_stream = stdio_transport
            elif self.transport_type == MCPTransportType.HTTP_STREAM:
                # HTTP Stream transport - use trailing slash to avoid redirect
                # See: https://github.com/modelcontextprotocol/python-sdk/issues/732
                transport_endpoint = _transport_endpoint(self.endpoint, "/mcp/")
                logger.info(f"Attempting HTTP Stream connection to {transport_endpoint}")
                transport = await stack.enter_async_context(streamablehttp_client(transport_endpoint))
                read_stream, write_stream, _ = transport
            elif self.transport_type == MCPTransportType.SSE:
                # SSE transport (deprecated)
                transport_endpoint = _transport_endpoint(self.endpoint, "/sse")
                logger.info(f"Attempting SSE connection to {transport_endpoint}")
                transport = await stack.enter_async_context(sse_client(transport_endpoint))
                read_stream, write_stream = transport
            else:
                available_types = [t.value for t in MCPTransportType]
                raise ValueError(f"Unknown transport type: {self.transport_type}. Available types: {available_types}")

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            definitions = await self.fetch_tool_definitions_from_session(session)

        except ConnectionError as e:
            logger.error(f"Error fetching MCP tool definitions from {self.endpoint}: {e}", exc_info=True)
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching MCP tool definitions from {self.endpoint}: {e}", exc_info=True)
            raise RuntimeError(f"Unexpected error during tool definition fetching: {e}") from e
        finally:
            await stack.aclose()

        return definitions

    @staticmethod
    async def fetch_tool_definitions_from_session(session: ClientSession) -> List[MCPToolDefinition]:
        """
        Fetch tool definitions from an existing session.

        Args:
            session: MCP client session

        Returns:
            List of tool definitions

        Raises:
            Exception: If listing tools fails
        """
        definitions: List[MCPToolDefinition] = []
        try:
            # `initialize` is idempotent – calling it twice is safe and
            # ensures the session is ready.
            initialization = await session.initialize()
            if initialization.capabilities.tools is None:
                return []
            mcp_tools = await _fetch_all_pages(
                await session.list_tools(), lambda cursor: session.list_tools(cursor=cursor), lambda response: response.tools
            )
            for mcp_tool in mcp_tools:
                # Capture outputSchema if the MCP server provides one
                output_schema = getattr(mcp_tool, "outputSchema", None)
                definitions.append(
                    MCPToolDefinition(
                        name=mcp_tool.name,
                        description=mcp_tool.description,
                        input_schema=mcp_tool.inputSchema or {"type": "object", "properties": {}},
                        output_schema=output_schema,
                    )
                )

            if not definitions:
                logger.warning("No tool definitions found on MCP server")

        except Exception as e:
            logger.error("Failed to list tools via MCP session: %s", e, exc_info=True)
            raise

        return definitions

    async def fetch_resource_definitions(self) -> List[MCPResourceDefinition]:
        """
        Fetch resource definitions from the configured endpoint.

        Returns:
            List of resource definitions
        """
        if not self.endpoint:
            raise ValueError("Endpoint is required")

        resources: List[MCPResourceDefinition] = []
        stack = AsyncExitStack()
        try:
            if self.transport_type == MCPTransportType.STDIO:
                command_parts = _split_stdio_command(self.endpoint)
                if not command_parts:
                    raise ValueError("STDIO command string cannot be empty.")
                command = command_parts[0]
                args = command_parts[1:]
                server_params = StdioServerParameters(command=command, args=args, env=None, cwd=self.working_directory)
                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                read_stream, write_stream = stdio_transport
            elif self.transport_type == MCPTransportType.HTTP_STREAM:
                transport_endpoint = _transport_endpoint(self.endpoint, "/mcp/")
                transport = await stack.enter_async_context(streamablehttp_client(transport_endpoint))
                read_stream, write_stream, _ = transport
            elif self.transport_type == MCPTransportType.SSE:
                transport_endpoint = _transport_endpoint(self.endpoint, "/sse")
                transport = await stack.enter_async_context(sse_client(transport_endpoint))
                read_stream, write_stream = transport
            else:
                available_types = [t.value for t in MCPTransportType]
                raise ValueError(f"Unknown transport type: {self.transport_type}. Available types: {available_types}")

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            resources = await self.fetch_resource_definitions_from_session(session)

        except ConnectionError as e:
            logger.error(f"Error fetching MCP resources from {self.endpoint}: {e}", exc_info=True)
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching MCP resources from {self.endpoint}: {e}", exc_info=True)
            raise RuntimeError(f"Unexpected error during resource fetching: {e}") from e
        finally:
            await stack.aclose()

        return resources

    @staticmethod
    async def fetch_resource_definitions_from_session(session: ClientSession) -> List[MCPResourceDefinition]:
        """
        Fetch resource definitions from an existing session.

        Args:
            session: MCP client session

        Returns:
            List of resource definitions
        """
        resources: List[MCPResourceDefinition] = []

        try:
            initialization = await session.initialize()
            if initialization.capabilities.resources is None:
                return []
            resources_iterable: List[Union[types.Resource, types.ResourceTemplate]] = list(
                await _fetch_all_pages(
                    await session.list_resources(),
                    lambda cursor: session.list_resources(cursor=cursor),
                    lambda response: response.resources,
                )
            )

            try:
                first_page = await session.list_resource_templates()
            except McpError as error:
                if error.error.code != types.METHOD_NOT_FOUND:
                    raise
            else:
                res_templates = await _fetch_all_pages(
                    first_page,
                    lambda cursor: session.list_resource_templates(cursor=cursor),
                    lambda response: response.resourceTemplates,
                )
                resources_iterable.extend(res_templates)

            for mcp_resource in resources_iterable:
                # Support both attribute-style objects and dict-like responses
                if hasattr(mcp_resource, "name"):
                    name = mcp_resource.name
                    description = mcp_resource.description
                    if isinstance(mcp_resource, types.ResourceTemplate):
                        uri = str(mcp_resource.uriTemplate)
                        parse_placeholders = True
                    else:
                        uri = str(mcp_resource.uri)
                        parse_placeholders = not isinstance(mcp_resource, types.Resource)
                elif isinstance(mcp_resource, dict):
                    # assume mapping
                    name = mcp_resource["name"]
                    description = mcp_resource.get("description")
                    uri = str(mcp_resource.get("uri", ""))
                    parse_placeholders = True
                else:
                    raise ValueError(f"Unexpected resource format: {mcp_resource}")

                # Preserve encoded URI identity; only explicit template braces define parameters.
                expressions = _URI_EXPRESSION.findall(uri) if parse_placeholders else []
                properties: Dict[str, Any] = {}
                required: List[str] = []
                for expression in expressions:
                    query_names = _query_parameter_names(expression)
                    for param_name in query_names or [expression]:
                        properties[param_name] = {"type": "string", "description": f"URI parameter {param_name}"}
                    if not query_names:
                        required.append(expression)

                resources.append(
                    MCPResourceDefinition(
                        name=name,
                        description=description,
                        uri=uri,
                        mime_type=getattr(mcp_resource, "mimeType", None),
                        input_schema={"type": "object", "properties": properties, "required": required},
                    )
                )

            if not resources:
                logger.warning("No resources found on MCP server")

        except Exception as e:
            logger.error("Failed to list resources via MCP session: %s", e, exc_info=True)
            raise

        return resources

    async def fetch_prompt_definitions(self) -> List[MCPPromptDefinition]:
        """
        Fetch prompt/template definitions from the configured endpoint.

        Returns:
            List of prompt definitions
        """
        if not self.endpoint:
            raise ValueError("Endpoint is required")

        prompts: List[MCPPromptDefinition] = []
        stack = AsyncExitStack()
        try:
            if self.transport_type == MCPTransportType.STDIO:
                command_parts = _split_stdio_command(self.endpoint)
                if not command_parts:
                    raise ValueError("STDIO command string cannot be empty.")
                command = command_parts[0]
                args = command_parts[1:]
                server_params = StdioServerParameters(command=command, args=args, env=None, cwd=self.working_directory)
                stdio_transport = await stack.enter_async_context(stdio_client(server_params))
                read_stream, write_stream = stdio_transport
            elif self.transport_type == MCPTransportType.HTTP_STREAM:
                transport_endpoint = _transport_endpoint(self.endpoint, "/mcp/")
                transport = await stack.enter_async_context(streamablehttp_client(transport_endpoint))
                read_stream, write_stream, _ = transport
            elif self.transport_type == MCPTransportType.SSE:
                transport_endpoint = _transport_endpoint(self.endpoint, "/sse")
                transport = await stack.enter_async_context(sse_client(transport_endpoint))
                read_stream, write_stream = transport
            else:
                available_types = [t.value for t in MCPTransportType]
                raise ValueError(f"Unknown transport type: {self.transport_type}. Available types: {available_types}")

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            prompts = await self.fetch_prompt_definitions_from_session(session)

        except ConnectionError as e:
            logger.error(f"Error fetching MCP prompts from {self.endpoint}: {e}", exc_info=True)
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching MCP prompts from {self.endpoint}: {e}", exc_info=True)
            raise RuntimeError(f"Unexpected error during prompt fetching: {e}") from e
        finally:
            await stack.aclose()

        return prompts

    @staticmethod
    async def fetch_prompt_definitions_from_session(session: ClientSession) -> List[MCPPromptDefinition]:
        """
        Fetch prompt/template definitions from an existing session.

        Args:
            session: MCP client session

        Returns:
            List of prompt definitions
        """
        prompts: List[MCPPromptDefinition] = []
        try:
            initialization = await session.initialize()
            if initialization.capabilities.prompts is None:
                return []
            mcp_prompts = await _fetch_all_pages(
                await session.list_prompts(),
                lambda cursor: session.list_prompts(cursor=cursor),
                lambda response: response.prompts,
            )
            for mcp_prompt in mcp_prompts:
                arguments: List[types.PromptArgument] = mcp_prompt.arguments or []
                prompts.append(
                    MCPPromptDefinition(
                        name=mcp_prompt.name,
                        description=mcp_prompt.description,
                        input_schema={
                            "type": "object",
                            "properties": {arg.name: {"type": "string", "description": arg.description} for arg in arguments},
                            "required": [arg.name for arg in arguments if arg.required],
                        },
                    )
                )
            if not prompts:
                logger.warning("No prompts found on MCP server")

        except Exception as e:
            logger.error("Failed to list prompts via MCP session: %s", e, exc_info=True)
            raise

        return prompts
