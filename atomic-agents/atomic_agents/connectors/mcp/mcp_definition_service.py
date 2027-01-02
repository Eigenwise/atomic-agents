"""Module for fetching tool definitions from MCP endpoints."""

import logging
import re
from typing import List, NamedTuple, Optional, Dict, Any, Callable, Awaitable, TypeVar, Union

from mcp import ClientSession
from mcp.shared.exceptions import McpError
import mcp.types as types
from urllib.parse import quote, urlencode

from atomic_agents.connectors.mcp.mcp_connection import MCPConnection, MCPTransportType, connection_to
from atomic_agents.connectors.mcp.mcp_session import MCPConnectionError, run_in_mcp_session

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


DefinitionType = TypeVar("DefinitionType", MCPToolDefinition, MCPResourceDefinition, MCPPromptDefinition)


class MCPDefinitionService:
    """Service for fetching tool definitions from MCP endpoints."""

    def __init__(
        self,
        endpoint: Union[str, MCPConnection, None] = None,
        transport_type: MCPTransportType = MCPTransportType.HTTP_STREAM,
        working_directory: Optional[str] = None,
    ):
        """
        Initialize the service.

        Args:
            endpoint: MCP server base URL or explicit /mcp or /sse endpoint (for SSE/HTTP stream),
                or command string (for STDIO). Query parameters are preserved.
                Or an MCPConnection, which also holds headers, environment variables and a time limit.
            transport_type: Type of transport to use (SSE, HTTP_STREAM, or STDIO). An MCPConnection has its own.
            working_directory: Optional working directory to use when running STDIO commands
        """
        self.endpoint = endpoint
        self.transport_type = transport_type
        self.working_directory = working_directory

    async def _fetch(
        self, fetch_from_session: Callable[[ClientSession], Awaitable[List[DefinitionType]]], subject: str, action: str
    ) -> List[DefinitionType]:
        if not self.endpoint:
            raise ValueError("Endpoint is required")
        try:
            connection = connection_to(self.endpoint, self.transport_type, self.working_directory)
            return await run_in_mcp_session(connection, fetch_from_session)
        except (ConnectionError, MCPConnectionError) as error:
            logger.error(f"Error fetching MCP {subject}: {error}", exc_info=True)
            raise
        except Exception as error:
            logger.error(f"Unexpected error fetching MCP {subject}: {error}", exc_info=True)
            raise RuntimeError(f"Unexpected error during {action}: {error}") from error

    async def fetch_tool_definitions(self) -> List[MCPToolDefinition]:
        """
        Fetch tool definitions from the configured endpoint.

        Returns:
            List of tool definitions

        Raises:
            MCPConnectionError: If the server isn't there, refuses the login, stops or doesn't answer in time
            ValueError: If there is no endpoint
            RuntimeError: For other unexpected errors
        """
        return await self._fetch(self.fetch_tool_definitions_from_session, "tool definitions", "tool definition fetching")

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

        except Exception as error:
            logger.error("Failed to list tools via MCP session (%s)", type(error).__name__)
            raise

        return definitions

    async def fetch_resource_definitions(self) -> List[MCPResourceDefinition]:
        """
        Fetch resource definitions from the configured endpoint.

        Returns:
            List of resource definitions
        """
        return await self._fetch(self.fetch_resource_definitions_from_session, "resources", "resource fetching")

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

        except Exception as error:
            logger.error("Failed to list resources via MCP session (%s)", type(error).__name__)
            raise

        return resources

    async def fetch_prompt_definitions(self) -> List[MCPPromptDefinition]:
        """
        Fetch prompt/template definitions from the configured endpoint.

        Returns:
            List of prompt definitions
        """
        return await self._fetch(self.fetch_prompt_definitions_from_session, "prompts", "prompt fetching")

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

        except Exception as error:
            logger.error("Failed to list prompts via MCP session (%s)", type(error).__name__)
            raise

        return prompts
