"""Keeps one MCP server session open and lets sync code call it.

The async/sync boundary:
  - The MCP SDK is async, and its connection must be opened and closed by the *same*
    asyncio task. So one background task (`_serve`) owns it: open, wait for stop, close.
    If the server dies, only that task is affected, not FastAPI's own lifespan task.
  - Our graph nodes are sync and run in FastAPI's worker threads. `call_tool` hands the
    coroutine to the event loop with `run_coroutine_threadsafe` and blocks only its own
    worker thread while it waits. The event loop stays free.

Never call the sync `call_tool` from the event loop thread: it would wait for itself.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client, types

log = logging.getLogger("mcp_client")

# `-e NAME` without a value makes Docker copy it from its own environment, so the token
# never appears on the command line (where other processes could see it).
GITHUB_DOCKER_ARGS = [
    "run", "-i", "--rm",
    "-e", "GITHUB_PERSONAL_ACCESS_TOKEN",
    "-e", "GITHUB_READ_ONLY=1",
    "-e", "GITHUB_TOOLSETS=context,repos",
    "ghcr.io/github/github-mcp-server",
]  # fmt: skip

Connect = Callable[[], AbstractAsyncContextManager[Any]]


def github_connection(token: str) -> Connect:
    """How to reach the GitHub MCP server: a Docker container spoken to over stdio."""

    @asynccontextmanager
    async def connect() -> AsyncIterator[ClientSession]:
        server = StdioServerParameters(
            command="docker",
            args=GITHUB_DOCKER_ARGS,
            env={"GITHUB_PERSONAL_ACCESS_TOKEN": token},
        )
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session

    return connect


class McpClient:
    def __init__(self, connect: Connect, *, start_timeout: float = 30, call_timeout: float = 20):
        self._connect = connect  # tests pass a fake connection: no Docker needed
        self.start_timeout = start_timeout
        self.call_timeout = call_timeout
        self._session: Any = None
        self._task: asyncio.Task | None = None

    async def start(self) -> list[types.Tool]:
        """Connect and return the server's tools. Raises if the server can't start."""
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._ready: asyncio.Future[list[types.Tool]] = self._loop.create_future()
        self._task = asyncio.create_task(self._serve())
        try:
            return await asyncio.wait_for(self._ready, self.start_timeout)
        except BaseException:
            self._task.cancel()
            await self.stop()
            raise

    async def stop(self) -> None:
        """Close the session; the container exits when its stdin closes (--rm removes it)."""
        if self._task is not None:
            self._stop.set()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _serve(self) -> None:
        try:
            async with self._connect() as session:
                tools = await self._list_tools(session)
                self._session = session
                if not self._ready.done():
                    self._ready.set_result(tools)
                await self._stop.wait()
        except Exception as e:
            if self._ready.done():
                log.error("MCP connection ended with an error: %r", e)
            else:
                self._ready.set_exception(e)
        finally:
            self._session = None

    @staticmethod
    async def _list_tools(session: Any) -> list[types.Tool]:
        page = await session.list_tools()
        tools = list(page.tools)
        while page.next_cursor:
            params = types.PaginatedRequestParams(cursor=page.next_cursor)
            page = await session.list_tools(params=params)
            tools += page.tools
        return tools

    def call_tool(self, name: str, args: dict[str, Any]) -> types.CallToolResult:
        """Sync bridge: call from a worker thread. Raises TimeoutError / MCP errors."""
        session = self._session
        if session is None:
            raise ConnectionError("MCP server is not connected")

        async def call() -> types.CallToolResult:
            return await asyncio.wait_for(session.call_tool(name, args), self.call_timeout)

        future = asyncio.run_coroutine_threadsafe(call(), self._loop)
        try:
            # wait_for enforces the timeout; the extra margin only matters if the loop is stuck
            return future.result(self.call_timeout + 5)
        except TimeoutError:
            future.cancel()
            raise
