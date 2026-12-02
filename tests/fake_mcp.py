"""A fake MCP session, so MCP tests need no Docker, network or GitHub token."""

import asyncio
from contextlib import asynccontextmanager

from mcp import types


def mcp_tool(name: str, read_only: bool | None = True) -> types.Tool:
    """A tool as an MCP server would list it. read_only=None means "no annotations"."""
    return types.Tool(
        name=name,
        description=f"{name} description",
        input_schema={
            "type": "object",
            "properties": {"owner": {"type": "string", "x-mcp-header": "owner"}},
        },
        annotations=None if read_only is None else types.ToolAnnotations(read_only_hint=read_only),
    )


def mcp_result(*content, is_error: bool = False) -> types.CallToolResult:
    """A tool result; plain strings become text blocks."""
    blocks = [types.TextContent(type="text", text=c) if isinstance(c, str) else c for c in content]
    return types.CallToolResult(content=blocks, is_error=is_error)


class FakeMcpSession:
    """Stands in for mcp.ClientSession. `on_call` is a result, an Exception, or "hang"."""

    def __init__(self, *tools: types.Tool, on_call=None):
        self.tools = list(tools)
        self.on_call = on_call if on_call is not None else mcp_result("ok")
        self.calls: list[tuple[str, dict]] = []
        self.opened_by = self.closed_by = None

    @asynccontextmanager
    async def connect(self):
        self.opened_by = asyncio.current_task()
        try:
            yield self
        finally:
            self.closed_by = asyncio.current_task()

    async def list_tools(self, *, params=None):
        # One tool per page, to exercise pagination
        i = int(params.cursor) if params else 0
        more = str(i + 1) if i + 1 < len(self.tools) else None
        return types.ListToolsResult(tools=self.tools[i : i + 1], next_cursor=more)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.on_call == "hang":
            await asyncio.sleep(60)
        if isinstance(self.on_call, Exception):
            raise self.on_call
        return self.on_call
