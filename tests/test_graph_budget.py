"""At most 3 web searches per user message, enforced by the graph."""

from langgraph.checkpoint.memory import InMemorySaver

from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller
from app.tools.registry import Tool
from tests.fakes import FAKE_TOOLS, AddArgs, FakeGemini, call, text
from tests.test_graph_approval import calls

CFG = {"configurable": {"thread_id": "t"}}


def make(fake: FakeGemini):
    ran: list[int] = []
    search = Tool("search_jobs", AddArgs, lambda args: ran.append(args.a) or "found")
    graph = build_graph(
        GeminiCaller(fake, "fake"),
        tools=FAKE_TOOLS | {"search_jobs": search},
        checkpointer=InMemorySaver(),
    )
    return graph, ran


def search(n: int):
    return call("search_jobs", a=n, b=0)


def responses(fake: FakeGemini) -> list[dict]:
    """All tool results the model saw in its last call."""
    parts = [p for c in fake.sent[-1] for p in c.parts if p.function_response]
    return [p.function_response.response for p in parts]


def test_fourth_search_is_refused_and_the_model_is_told_to_report():
    fake = FakeGemini(*[search(i) for i in range(4)], text("report"))
    graph, ran = make(fake)
    result = graph.invoke(new_turn("find jobs", 8), CFG)

    assert ran == [0, 1, 2]
    assert result["answer"] == "report"
    seen = responses(fake)
    assert "note" not in seen[1]
    assert seen[2]["result"] == "found" and "Search limit reached" in seen[2]["note"]
    assert "Report to the user what you found" in seen[3]["error"]


def test_searches_in_one_batch_count_too():
    args = {"a": 1, "b": 0}
    graph, ran = make(FakeGemini(calls(*[("search_jobs", args)] * 5), text("ok")))
    graph.invoke(new_turn("find jobs", 8), CFG)
    assert len(ran) == 3


def test_a_new_message_gets_a_new_budget_and_other_tools_have_none():
    fake = FakeGemini(
        *[search(i) for i in range(3)], text("one"), search(3), text("two"),
        *[call("add", a=1, b=1) for _ in range(5)], text("three"),
    )  # fmt: skip
    graph, ran = make(fake)
    for message in ("first", "second"):
        graph.invoke(new_turn(message, 8), CFG)
    assert ran == [0, 1, 2, 3]
    result = graph.invoke(new_turn("third", 8), CFG)
    assert [t["ok"] for t in result["trace"]] == [True] * 5
