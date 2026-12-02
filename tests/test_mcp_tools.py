"""MCP tools as Gemini declarations and as graph tools, with a fake session (no Docker)."""

import asyncio
import logging

import pytest
from mcp import MCPError, types

from app.agent.loop import execute_tool
from app.mcp.client import McpClient
from app.mcp.tools import ALLOWED_TOOLS, MAX_RESULT_CHARS, load_tools
from tests.fake_mcp import FakeMcpSession, mcp_result, mcp_tool

# ---------- part 2: conversion ----------


def offline_client() -> McpClient:
    return McpClient(FakeMcpSession().connect)


def test_only_allowed_tools_are_loaded_with_prefix_and_logged(caplog):
    discovered = [mcp_tool("get_me"), mcp_tool("delete_everything"), mcp_tool("get_file_contents")]
    with caplog.at_level(logging.INFO, logger="mcp_tools"):
        tools = load_tools(offline_client(), discovered)

    assert set(tools) == {"github__get_me", "github__get_file_contents"}
    assert "loaded 2 of 3" in caplog.text and "github__get_me" in caplog.text
    assert "search_repositories" in caplog.text  # allowed, but the server didn't offer it


def test_declaration_uses_the_servers_schema_without_extension_keys():
    tool = load_tools(offline_client(), [mcp_tool("get_me")])["github__get_me"]
    declaration = tool.declaration()
    assert declaration.name == "github__get_me"
    assert declaration.description == "get_me description"
    assert declaration.parameters_json_schema == {
        "type": "object",
        "properties": {"owner": {"type": "string"}},
    }


def test_allow_list_is_small():
    assert ALLOWED_TOOLS == {"get_me", "search_repositories", "get_file_contents"}


# ---------- part 3: running tools ----------


def execute(session: FakeMcpSession, args: dict | None = None) -> dict:
    """Start a client, then run the tool from a worker thread as the graph would."""

    async def scenario():
        client = McpClient(session.connect, call_timeout=0.2)
        tools = load_tools(client, await client.start())
        try:
            return await asyncio.to_thread(execute_tool, "github__get_me", args, tools)
        finally:
            await client.stop()

    return asyncio.run(scenario())


def test_call_is_routed_without_the_prefix_and_args_are_passed_through():
    session = FakeMcpSession(mcp_tool("get_me"))
    assert execute(session, {"owner": "x"}) == {"result": "ok"}
    assert session.calls == [("get_me", {"owner": "x"})]


def test_embedded_file_contents_are_included():
    file = types.EmbeddedResource(
        type="resource",
        resource=types.TextResourceContents(uri="repo://a/README.md", text="# My project"),
    )
    session = FakeMcpSession(mcp_tool("get_me"), on_call=mcp_result("downloaded", file))
    assert execute(session) == {"result": "downloaded\n# My project"}


@pytest.mark.parametrize(
    "on_call, expected",
    [
        (mcp_result("404 Not Found", is_error=True), "404 Not Found"),
        (mcp_result(is_error=True), "without details"),
        ("hang", "did not answer within 0.2s"),
        (MCPError(-32000, "Connection closed"), "Connection closed"),
    ],
)
def test_mcp_failures_become_error_results(on_call, expected):
    output = execute(FakeMcpSession(mcp_tool("get_me"), on_call=on_call))
    assert list(output) == ["error"]
    assert expected in output["error"]


@pytest.mark.parametrize("is_error", [False, True])
def test_long_results_are_truncated(is_error):
    long = mcp_result("x" * 50_000, is_error=is_error)
    output = execute(FakeMcpSession(mcp_tool("get_me"), on_call=long))
    text = output["error" if is_error else "result"]
    assert len(text) < MAX_RESULT_CHARS + 100
    assert "truncated, 50000 characters" in text
