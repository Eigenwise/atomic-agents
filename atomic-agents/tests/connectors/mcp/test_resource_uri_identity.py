"""Preserve MCP resource identifiers across catalog discovery and reads."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp import types

from atomic_agents.connectors.mcp import mcp_session
from atomic_agents.connectors.mcp.mcp_definition_service import MCPDefinitionService
from atomic_agents.connectors.mcp.mcp_factory import fetch_mcp_resources_async

ENCODED_URIS = [
    "resource://bucket/key%2Fvalue",
    "resource://bucket/a%23b",
    "resource://bucket/a%3Fb",
    "resource://bucket/%7Bid%7D",
    "resource://bucket/%252F",
    "resource://bucket/caf%C3%A9",
    "resource://bucket/plain",
]


def resource_session(uri: str, adapter: str = "sdk") -> AsyncMock:
    session = AsyncMock()
    if adapter == "sdk":
        response = types.ListResourcesResult(resources=[types.Resource(name="document", uri=uri)])
    else:
        resource = {"name": "document", "description": None, "uri": uri}
        if adapter == "object":
            resource = SimpleNamespace(**resource)
        response = SimpleNamespace(resources=[resource], nextCursor=None)
    session.list_resources.return_value = response
    session.list_resource_templates.return_value = types.ListResourceTemplatesResult(resourceTemplates=[])
    session.read_resource.return_value = types.ReadResourceResult(contents=[])
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ENCODED_URIS)
@pytest.mark.parametrize("adapter", ["sdk", "dict", "object"])
async def test_discovery_preserves_literal_resource_uri(uri: str, adapter: str) -> None:
    session = resource_session(uri, adapter)
    definition = (await MCPDefinitionService.fetch_resource_definitions_from_session(session))[0]

    assert definition.uri == uri
    assert definition.input_schema == {"type": "object", "properties": {}, "required": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ENCODED_URIS)
@pytest.mark.parametrize("adapter", ["sdk", "dict", "object"])
async def test_generated_resource_reads_the_advertised_identifier(uri: str, adapter: str) -> None:
    session = resource_session(uri, adapter)
    resource_class = (await fetch_mcp_resources_async(client_session=session))[0]
    resource = resource_class()

    await resource.aread(resource.input_schema(resource_name="document"))

    session.read_resource.assert_awaited_once_with(uri=uri)
    request = types.ReadResourceRequest(
        method="resources/read", params=types.ReadResourceRequestParams(uri=session.read_resource.call_args.kwargs["uri"])
    )
    assert request.model_dump(mode="json")["params"]["uri"] == uri


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["key%2Fvalue", "a%23b", "%7Bliteral%7D", "%252F", "plain"])
async def test_template_expands_only_the_declared_parameter(literal: str) -> None:
    uri_template = f"resource://bucket/{literal}/{{item}}"
    session = resource_session("resource://bucket/static")
    session.list_resources.return_value = types.ListResourcesResult(resources=[])
    session.list_resource_templates.return_value = types.ListResourceTemplatesResult(
        resourceTemplates=[types.ResourceTemplate(name="document", uriTemplate=uri_template, mimeType="text/plain")]
    )
    definition = (await MCPDefinitionService.fetch_resource_definitions_from_session(session))[0]

    assert definition.uri == uri_template
    assert definition.mime_type == "text/plain"
    assert definition.input_schema["required"] == ["item"]
    assert set(definition.input_schema["properties"]) == {"item"}

    resource_class = (await fetch_mcp_resources_async(client_session=session))[0]
    resource = resource_class()
    await resource.aread(resource.input_schema(resource_name="document", item="entry"))

    session.read_resource.assert_awaited_once_with(uri=f"resource://bucket/{literal}/entry")


@pytest.mark.asyncio
async def test_plain_sdk_resource_with_braces_does_not_gain_parameters() -> None:
    session = resource_session("resource://bucket/{literal}")
    resource = session.list_resources.return_value.resources[0]

    definition = (await MCPDefinitionService.fetch_resource_definitions_from_session(session))[0]

    assert definition.uri == str(resource.uri)
    assert definition.input_schema == {"type": "object", "properties": {}, "required": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", ["dict", "object"])
async def test_adapter_keeps_explicit_template_placeholders(adapter: str) -> None:
    session = resource_session("resource://bucket/%7Bliteral%7D/{item}", adapter)
    definition = (await MCPDefinitionService.fetch_resource_definitions_from_session(session))[0]

    assert definition.uri == "resource://bucket/%7Bliteral%7D/{item}"
    assert definition.input_schema["required"] == ["item"]


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize(
    "arguments, uri",
    [
        ({"topic": "ai"}, "notes://ai"),
        ({"topic": "ai", "limit": "5"}, "notes://ai?limit=5"),
        ({"topic": "ai", "query": "a & b", "limit": "5"}, "notes://ai?query=a%20%26%20b&limit=5"),
        ({"topic": "ai", "query": "{topic}"}, "notes://ai?query=%7Btopic%7D"),
    ],
)
async def test_query_parameters_are_separate_and_optional(
    monkeypatch: pytest.MonkeyPatch, persistent: bool, arguments: dict[str, str], uri: str
) -> None:
    session = resource_session("notes://static")
    session.list_resources.return_value = types.ListResourcesResult(resources=[])
    session.list_resource_templates.return_value = types.ListResourceTemplatesResult(
        # FastMCP writes a function's query parameters this way.
        resourceTemplates=[types.ResourceTemplate(name="notes", uriTemplate="notes://{topic}{?query,limit}")]
    )
    definition = (await MCPDefinitionService.fetch_resource_definitions_from_session(session))[0]
    assert set(definition.input_schema["properties"]) == {"topic", "query", "limit"}
    assert definition.input_schema["required"] == ["topic"]

    resource_class = (await fetch_mcp_resources_async(client_session=session))[0]
    if not persistent:
        monkeypatch.setattr(resource_class, "_client_session", None)
        monkeypatch.setattr(resource_class, "mcp_endpoint", "http://localhost")
        monkeypatch.setattr(mcp_session, "streamablehttp_client", lambda _: nullcontext((None, None, None)))
        monkeypatch.setattr(mcp_session, "ClientSession", lambda *_, **__: nullcontext(session))
    resource = resource_class()
    await resource.aread(resource.input_schema(resource_name="notes", **arguments))

    session.read_resource.assert_awaited_once_with(uri=uri)
