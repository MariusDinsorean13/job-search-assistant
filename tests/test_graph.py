"""Tests for the v2 LangGraph agent, using the scripted fake Gemini (offline, free)."""

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.agent import build_graph, function_calls, new_turn
from app.graph.api import get_graph
from app.graph.llm import GeminiCaller
from app.main import app
from tests.fakes import FAKE_TOOLS, FakeGemini, call, text


def make_graph(fake: FakeGemini, **kwargs):
    return build_graph(GeminiCaller(fake, "fake-model"), tools=FAKE_TOOLS, **kwargs)


def run(fake: FakeGemini, message: str = "hi", max_steps: int = 8) -> dict:
    return make_graph(fake).invoke(new_turn(message, max_steps))


def test_graph_has_agent_and_tools_nodes():
    nodes = set(make_graph(FakeGemini()).get_graph().nodes)
    assert {"agent", "tools"} <= nodes


def test_text_answer_goes_straight_to_end():
    result = run(FakeGemini(text("hello")))
    assert result["answer"] == "hello"
    assert result["stop_reason"] == "final_answer"
    assert result["steps"] == 1
    assert result["trace"] == []
    assert result["model_used"] == "fake-model"


def test_agent_tools_agent_loop():
    fake = FakeGemini(call("add", a=2, b=3), text("It's 5"))
    result = run(fake)

    assert result["answer"] == "It's 5"
    assert result["steps"] == 2
    assert [(t["tool"], t["args"], t["ok"]) for t in result["trace"]] == [
        ("add", {"a": 2, "b": 3}, True)
    ]
    assert result["usage"]["total_tokens"] == 15
    # conversation: user, model(tool call), user(tool result), model(answer)
    assert [c["role"] for c in result["contents"]] == ["user", "model", "user", "model"]
    second_call = fake.sent[1]
    assert second_call[2].parts[0].function_response.response == {"result": 5}


def test_tool_error_goes_back_to_model():
    fake = FakeGemini(call("boom"), text("Sorry."))
    result = run(fake)
    assert result["trace"][0]["ok"] is False
    assert "disk on fire" in fake.sent[1][2].parts[0].function_response.response["error"]


def test_max_steps_stops_and_answers_pending_calls():
    fake = FakeGemini(*[call("add", a=1, b=1) for _ in range(10)])
    result = run(fake, max_steps=3)

    assert result["stop_reason"] == "max_steps"
    assert result["steps"] == 3
    assert len(fake.sent) == 3
    assert len(result["trace"]) == 2  # the 3rd call was not executed
    # Last turn answers the unexecuted call, so the thread stays valid for Gemini
    last = result["contents"][-1]
    assert last["role"] == "user"
    assert "step limit" in last["parts"][0]["function_response"]["response"]["error"]
    assert function_calls(result["contents"][-2])  # the model turn with the pending call


def test_v2_chat_endpoint():
    fake = FakeGemini(call("add", a=1, b=2), text("3"))
    app.dependency_overrides[get_graph] = lambda: make_graph(fake, checkpointer=InMemorySaver())
    try:
        response = TestClient(app).post("/v2/chat", json={"message": "1+2?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "3"
    assert body["trace"][0]["tool"] == "add"
    assert body["model_used"] == "fake-model"
    assert body["usage"]["total_tokens"] == 15
    assert body["status"] == "completed"
