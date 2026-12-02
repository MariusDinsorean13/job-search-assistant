"""MCP tools as Gemini declarations and as graph tools, with a fake session (no Docker)."""

import logging

from app.mcp.client import McpClient
from app.mcp.tools import ALLOWED_TOOLS, load_tools
from tests.fake_mcp import FakeMcpSession, mcp_tool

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
