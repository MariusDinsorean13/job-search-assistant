"""MCP tools inside the LangGraph agent, with fake Gemini and fake MCP session."""

import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph.agent import DECLINED, build_graph, new_turn
from app.graph.llm import GeminiCaller
from app.mcp.client import McpClient
from app.mcp.tools import load_tools
from tests.fake_mcp import FakeMcpSession, mcp_tool
from tests.fakes import FakeGemini, call, text

CFG = {"configurable": {"thread_id": "t"}}


def run_graph(session: FakeMcpSession, fake: FakeGemini, *inputs):
    """Invoke the graph once per input; returns (last result, MCP calls seen after each one)."""

    async def scenario():
        client = McpClient(session.connect)
        tools = load_tools(client, await client.start())
        graph = build_graph(
            GeminiCaller(fake, "fake"), tools=tools, checkpointer=InMemorySaver()
        )
        calls_after = []
        for graph_input in inputs:
            result = await asyncio.to_thread(graph.invoke, graph_input, CFG)
            calls_after.append(len(session.calls))
        await client.stop()
        return result, calls_after

    return asyncio.run(scenario())


def test_read_only_mcp_tool_runs_without_approval():
    session = FakeMcpSession(mcp_tool("get_me", read_only=True))
    fake = FakeGemini(call("github__get_me"), text("done"))
    result, _ = run_graph(session, fake, new_turn("who am I?", 5))

    assert result["answer"] == "done"
    assert result["trace"][0]["tool"] == "github__get_me"
    assert session.calls == [("get_me", {})]


@pytest.mark.parametrize("read_only", [False, None])  # None = server sent no annotations
@pytest.mark.parametrize("approved", [True, False])
def test_other_mcp_tools_wait_for_approval(read_only, approved):
    session = FakeMcpSession(mcp_tool("get_me", read_only=read_only))
    fake = FakeGemini(call("github__get_me"), text("done"))
    result, calls_after = run_graph(session, fake, new_turn("go", 5), Command(resume=approved))

    assert calls_after == [0, 1 if approved else 0]  # nothing ran before the decision
    assert result["answer"] == "done"
    if not approved:
        sent_back = fake.sent[-1][-1].parts[0].function_response.response
        assert sent_back == {"error": DECLINED}
