"""McpClient lifecycle and its sync/async bridge, with a fake session (no Docker)."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from app.mcp.client import GITHUB_DOCKER_ARGS, McpClient
from tests.fake_mcp import FakeMcpSession, mcp_tool


def test_start_lists_all_pages_and_stop_closes_in_the_same_task():
    session = FakeMcpSession(mcp_tool("a"), mcp_tool("b"), mcp_tool("c"))

    async def scenario():
        client = McpClient(session.connect)
        tools = await client.start()
        assert session.closed_by is None
        await client.stop()
        return tools

    assert [t.name for t in asyncio.run(scenario())] == ["a", "b", "c"]
    assert session.opened_by is session.closed_by is not None


def test_sync_call_from_a_worker_thread():
    session = FakeMcpSession(mcp_tool("a"))

    async def scenario():
        client = McpClient(session.connect)
        await client.start()
        # Same situation as FastAPI: sync code in a thread, event loop running elsewhere
        result = await asyncio.to_thread(client.call_tool, "a", {"x": 1})
        await client.stop()
        with pytest.raises(ConnectionError):
            client.call_tool("a", {})
        return result

    assert asyncio.run(scenario()).content[0].text == "ok"
    assert session.calls == [("a", {"x": 1})]


def test_call_timeout():
    async def scenario():
        session = FakeMcpSession(mcp_tool("a"), on_call="hang")
        client = McpClient(session.connect, call_timeout=0.05)
        await client.start()
        try:
            with pytest.raises(TimeoutError):
                await asyncio.to_thread(client.call_tool, "a", {})
        finally:
            await client.stop()

    asyncio.run(scenario())


def test_failed_start_raises_the_original_error():
    @asynccontextmanager
    async def broken():
        raise OSError("docker not found")
        yield

    with pytest.raises(OSError, match="docker not found"):
        asyncio.run(McpClient(broken).start())


def test_hanging_start_times_out_and_cleans_up():
    closed = []

    @asynccontextmanager
    async def hanging():
        try:
            await asyncio.sleep(60)
            yield
        finally:
            closed.append(True)

    with pytest.raises(TimeoutError):
        asyncio.run(McpClient(hanging, start_timeout=0.05).start())
    assert closed == [True]


def test_server_is_read_only_and_token_is_not_on_the_command_line():
    assert "GITHUB_READ_ONLY=1" in GITHUB_DOCKER_ARGS
    assert not any(a.startswith("GITHUB_PERSONAL_ACCESS_TOKEN=") for a in GITHUB_DOCKER_ARGS)
