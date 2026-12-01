"""Tests for the hand-written agent loop, using a scripted fake Gemini (offline, free)."""


import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agent.loop import execute_tool, run_agent
from app.config import get_settings
from app.main import app
from app.tools.registry import TOOLS
from tests.fakes import FAKE_TOOLS, FakeGemini, call, text


def run(fake: FakeGemini, **kwargs):
    return run_agent("hi", client=fake, tools=FAKE_TOOLS, model="fake", **kwargs)


# ---------- loop ----------


def test_text_answer_ends_loop_immediately():
    result = run(FakeGemini(text("hello")))
    assert result.answer == "hello"
    assert result.stop_reason == "final_answer"
    assert result.steps == 1
    assert result.trace == []


def test_tool_call_then_answer():
    fake = FakeGemini(call("add", a=2, b=3), text("It's 5"))
    result = run(fake)

    assert result.answer == "It's 5"
    assert result.steps == 2
    assert [(t.tool, t.args, t.ok) for t in result.trace] == [("add", {"a": 2, "b": 3}, True)]
    assert result.usage.total_tokens == 15

    # Second LLM call must include: user msg, model's tool call, our tool result
    second = fake.sent[1]
    assert [c.role for c in second] == ["user", "model", "user"]
    fn_response = second[2].parts[0].function_response
    assert fn_response.name == "add"
    assert fn_response.id == "add"
    assert fn_response.response == {"result": 5}


@pytest.mark.parametrize(
    "reply, expected_error",
    [
        (call("boom"), "disk on fire"),  # ToolError -> its message
        (call("crash"), "Internal error"),  # unexpected bug -> generic message
        (call("add", a="two", b=3), "Invalid arguments for add"),  # bad args
        (call("nope"), "Unknown tool"),  # hallucinated tool
    ],
)
def test_tool_errors_go_back_to_model_instead_of_crashing(reply, expected_error):
    fake = FakeGemini(reply, text("Sorry, that failed."))
    result = run(fake)

    assert result.answer == "Sorry, that failed."
    assert result.trace[0].ok is False
    sent_back = fake.sent[1][2].parts[0].function_response.response
    assert expected_error in sent_back["error"]


def test_max_steps_stops_a_looping_model():
    fake = FakeGemini(*[call("add", a=1, b=1) for _ in range(10)])
    result = run(fake, max_steps=3)
    assert result.stop_reason == "max_steps"
    assert result.steps == 3
    assert len(fake.sent) == 3
    assert len(result.trace) == 3


# ---------- registry ----------


def test_every_real_tool_has_a_description_and_schema():
    for tool in TOOLS.values():
        decl = tool.declaration()
        assert decl.description, f"{tool.name} needs a docstring"
        assert decl.parameters_json_schema["type"] == "object"


def test_execute_tool_never_raises():
    assert "error" in execute_tool("add", {"a": None}, FAKE_TOOLS)


# ---------- /chat endpoint ----------


def test_chat_endpoint_returns_answer_and_trace(monkeypatch):
    import app.main as main

    fake = FakeGemini(call("add", a=1, b=2), text("3"))
    monkeypatch.setattr(
        main, "run_agent", lambda msg, max_steps: run_agent(
            msg, max_steps=max_steps, client=fake, tools=FAKE_TOOLS, model="fake"
        )
    )
    monkeypatch.setattr(get_settings(), "gemini_api_key", SecretStr("fake-key"))

    response = TestClient(app).post("/chat", json={"message": "1+2?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "3"
    assert body["trace"][0]["tool"] == "add"


def test_chat_rejects_empty_message():
    assert TestClient(app).post("/chat", json={"message": ""}).status_code == 422
