"""Turns tools discovered on an MCP server into tools our graph can use.

`McpTool` is a `Tool` like the ones in app/tools/registry.py, so the graph and
`execute_tool` need no special case for it. The difference is where the schema comes
from: our own tools define it with Pydantic, MCP tools bring it from the server.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from google.genai import types as genai_types
from mcp import types
from pydantic import RootModel

from app.mcp.client import McpClient
from app.tools.registry import Tool

log = logging.getLogger("mcp_tools")

PREFIX = "github__"

# Every declared tool costs prompt tokens on every LLM call, so expose only what we need.
# `search_repositories` with "user:<name>" is how you list someone's repos.
ALLOWED_TOOLS = frozenset({"get_me", "search_repositories", "get_file_contents"})


class McpArgs(RootModel[dict[str, Any]]):
    """Any JSON object: the MCP server validates the arguments against its own schema."""


@dataclass(frozen=True)
class McpTool(Tool):
    server_description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    read_only: bool = False

    @property
    def description(self) -> str:
        return self.server_description

    def declaration(self) -> genai_types.FunctionDeclaration:
        return genai_types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=_strip_extensions(self.input_schema),
        )


def _strip_extensions(schema: Any) -> Any:
    """Drop non-standard "x-..." keys (GitHub sends "x-mcp-header"); Gemini has no use for them."""
    if isinstance(schema, dict):
        return {k: _strip_extensions(v) for k, v in schema.items() if not k.startswith("x-")}
    if isinstance(schema, list):
        return [_strip_extensions(v) for v in schema]
    return schema


def _result_text(result: types.CallToolResult) -> str:
    """Join the result's content blocks. File contents arrive as embedded resources."""
    texts: list[str] = []
    for block in result.content:
        if isinstance(block, types.TextContent):
            texts.append(block.text)
        elif isinstance(block, types.EmbeddedResource) and isinstance(
            block.resource, types.TextResourceContents
        ):
            texts.append(block.resource.text)
        else:
            texts.append(f"[{block.type} content omitted]")
    return "\n".join(texts)


def _make_tool(client: McpClient, tool: types.Tool) -> McpTool:
    def run(args: McpArgs) -> str:
        return _result_text(client.call_tool(tool.name, args.root))

    return McpTool(
        name=PREFIX + tool.name,
        args_model=McpArgs,
        fn=run,
        server_description=tool.description or "",
        input_schema=tool.input_schema,
        # Missing annotations count as "not read-only": the safe assumption
        read_only=tool.annotations is not None and tool.annotations.read_only_hint is True,
    )


def load_tools(
    client: McpClient,
    discovered: list[types.Tool],
    allowed: frozenset[str] = ALLOWED_TOOLS,
) -> dict[str, Tool]:
    """Convert the allowed tools, keyed by their prefixed name."""
    tools = [_make_tool(client, t) for t in discovered if t.name in allowed]
    log.info(
        "loaded %d of %d MCP tools: %s", len(tools), len(discovered), [t.name for t in tools]
    )
    if missing := allowed - {t.name for t in discovered}:
        log.warning("allowed MCP tools not offered by the server: %s", sorted(missing))
    return {t.name: t for t in tools}
