"""Human-in-the-loop: sensitive tools pause the graph until a human approves or declines."""

from fastapi.testclient import TestClient
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from app.graph.agent import ALREADY_DECLINED, DECLINED, NEEDS_APPROVAL, build_graph, new_turn
from app.graph.api import get_graph
from app.graph.llm import GeminiCaller
from app.main import app
from app.tools.registry import TOOLS, Tool
from tests.fakes import FAKE_TOOLS, FakeGemini, call, text

# ---------- a "sensitive" fake tool that records whether it really ran ----------

ran: list[str] = []


class NoteArgs(BaseModel):
    """Save a note."""

    note: str


def save_note(args: NoteArgs) -> str:
    ran.append(args.note)
    return "saved"


TOOLS_WITH_NOTE = FAKE_TOOLS | {"save_note": Tool("save_note", NoteArgs, save_note)}


def calls(*named: tuple[str, dict]) -> types.GenerateContentResponse:
    """A fake reply that asks for several tools in one turn."""
    parts = [
        types.Part(function_call=types.FunctionCall(id=f"c{i}", name=n, args=a))
        for i, (n, a) in enumerate(named)
    ]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def make(fake: FakeGemini):
    ran.clear()
    return build_graph(
        GeminiCaller(fake, "fake"),
        tools=TOOLS_WITH_NOTE,
        checkpointer=InMemorySaver(),
        needs_approval=frozenset({"save_note"}),
    )


CFG = {"configurable": {"thread_id": "t"}}


# ---------- graph level ----------


def test_real_sensitive_tools_are_the_right_ones():
    assert NEEDS_APPROVAL == {"save_job", "write_cover_letter"}
    assert NEEDS_APPROVAL <= TOOLS.keys()


def test_sensitive_call_pauses_before_running():
    graph = make(FakeGemini(call("save_note", note="hi")))
    graph.invoke(new_turn("save it", 5), CFG)

    snapshot = graph.get_state(CFG)
    assert snapshot.next == ("approval",)
    assert snapshot.interrupts[0].value == {"tool": "save_note", "args": {"note": "hi"}}
    assert ran == []  # nothing happened yet


def test_approve_runs_the_tool_and_continues():
    fake = FakeGemini(call("save_note", note="hi"), text("Saved!"))
    graph = make(fake)
    graph.invoke(new_turn("save it", 5), CFG)
    result = graph.invoke(Command(resume=True), CFG)

    assert ran == ["hi"]
    assert result["answer"] == "Saved!"
    assert result["trace"][0]["ok"] is True


def test_decline_tells_the_model_and_skips_the_tool():
    fake = FakeGemini(call("save_note", note="hi"), text("OK, not saved."))
    graph = make(fake)
    graph.invoke(new_turn("save it", 5), CFG)
    result = graph.invoke(Command(resume=False), CFG)

    assert ran == []
    assert result["answer"] == "OK, not saved."
    sent_back = fake.sent[-1][-1].parts[0].function_response.response
    assert sent_back == {"error": DECLINED}


def test_safe_tools_never_pause():
    graph = make(FakeGemini(call("add", a=1, b=2), text("3")))
    result = graph.invoke(new_turn("1+2", 5), CFG)
    assert result["answer"] == "3"
    assert graph.get_state(CFG).interrupts == ()


def test_two_sensitive_calls_are_asked_one_at_a_time():
    fake = FakeGemini(
        calls(
            ("save_note", {"note": "a"}),
            ("add", {"a": 1, "b": 1}),
            ("save_note", {"note": "b"}),
        ),
        text("done"),
    )
    graph = make(fake)
    graph.invoke(new_turn("go", 5), CFG)
    assert graph.get_state(CFG).interrupts[0].value["args"] == {"note": "a"}

    graph.invoke(Command(resume=True), CFG)  # approve "a"
    assert graph.get_state(CFG).interrupts[0].value["args"] == {"note": "b"}
    assert ran == []  # still nothing runs until every decision is in

    result = graph.invoke(Command(resume=False), CFG)  # decline "b"
    assert ran == ["a"]
    assert [(t["tool"], t["ok"]) for t in result["trace"]] == [
        ("save_note", True),
        ("add", True),
        ("save_note", False),
    ]


def test_after_a_decline_another_call_is_refused_without_asking():
    fake = FakeGemini(call("save_note", note="a"), call("save_note", note="b"), text("What now?"))
    graph = make(fake)
    graph.invoke(new_turn("save the best one", 5), CFG)
    result = graph.invoke(Command(resume=False), CFG)

    assert result["answer"] == "What now?"  # no second pause
    assert graph.get_state(CFG).interrupts == ()
    assert ran == []
    sent_back = fake.sent[-1][-1].parts[0].function_response.response
    assert sent_back == {"error": ALREADY_DECLINED.format(tool="save_note")}


def test_a_new_user_message_may_ask_again_after_a_decline():
    fake = FakeGemini(
        call("save_note", note="a"), text("ok"), call("save_note", note="b"), text("Saved.")
    )
    graph = make(fake)
    graph.invoke(new_turn("save a", 5), CFG)
    graph.invoke(Command(resume=False), CFG)
    graph.invoke(new_turn("save b instead", 5), CFG)
    assert graph.get_state(CFG).interrupts[0].value["args"] == {"note": "b"}
    graph.invoke(Command(resume=True), CFG)
    assert ran == ["b"]


def test_an_approved_save_does_not_block_the_next_one():
    fake = FakeGemini(call("save_note", note="a"), call("save_note", note="b"), text("done"))
    graph = make(fake)
    graph.invoke(new_turn("save both", 5), CFG)
    graph.invoke(Command(resume=True), CFG)
    graph.invoke(Command(resume=True), CFG)
    assert ran == ["a", "b"]


# ---------- HTTP level ----------


def test_endpoints_pause_approve_and_guard():
    fake = FakeGemini(call("save_note", note="hi"), text("Saved!"))
    graph = make(fake)
    app.dependency_overrides[get_graph] = lambda: graph
    try:
        client = TestClient(app)
        paused = client.post("/v2/chat", json={"message": "save it"}).json()
        tid = paused["thread_id"]
        blocked = client.post("/v2/chat", json={"message": "hello?", "thread_id": tid})
        done = client.post(f"/v2/chat/{tid}/approve", json={"approved": True}).json()
        again = client.post(f"/v2/chat/{tid}/approve", json={"approved": True})
    finally:
        app.dependency_overrides.clear()

    assert paused["status"] == "needs_approval"
    assert paused["pending_action"] == {"tool": "save_note", "args": {"note": "hi"}}
    assert paused["answer"] is None
    assert blocked.status_code == 409  # can't chat while an approval is pending
    assert done["status"] == "completed"
    assert done["answer"] == "Saved!"
    assert done["pending_action"] is None
    assert again.status_code == 409  # nothing left to approve
