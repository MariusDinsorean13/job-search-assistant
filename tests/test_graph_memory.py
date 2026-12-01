"""Conversation memory across requests (thread_id + checkpointer)."""

import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from app.config import get_settings
from app.graph.agent import build_graph, new_turn
from app.graph.api import get_graph
from app.graph.llm import GeminiCaller
from app.graph.memory import CONN_KWARGS
from app.main import app
from tests.fakes import FAKE_TOOLS, FakeGemini, call, text


def graph_with(fake: FakeGemini, saver):
    return build_graph(GeminiCaller(fake, "fake"), tools=FAKE_TOOLS, checkpointer=saver)


def thread(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}}


def test_follow_up_sees_previous_turns():
    fake = FakeGemini(call("add", a=1, b=2), text("3"), text("13"))
    graph = graph_with(fake, InMemorySaver())

    graph.invoke(new_turn("what is 1+2?", 5), thread("t1"))
    second = graph.invoke(new_turn("add 10 to that", 5), thread("t1"))

    # The model received the whole first exchange before the new message
    roles = [c.role for c in fake.sent[-1]]
    assert roles == ["user", "model", "user", "model", "user"]
    assert fake.sent[-1][-1].parts[0].text == "add 10 to that"
    # Per-request fields were reset for the second request
    assert second["answer"] == "13"
    assert second["steps"] == 1
    assert second["trace"] == []


def test_threads_are_isolated():
    fake = FakeGemini(text("a"), text("b"))
    graph = graph_with(fake, InMemorySaver())
    graph.invoke(new_turn("first thread", 5), thread("A"))
    graph.invoke(new_turn("second thread", 5), thread("B"))
    assert len(fake.sent[-1]) == 1  # thread B only has its own message


def test_endpoint_creates_and_reuses_thread_id():
    fake = FakeGemini(text("hi"), text("hi again"))
    graph = graph_with(fake, InMemorySaver())
    app.dependency_overrides[get_graph] = lambda: graph
    try:
        client = TestClient(app)
        first = client.post("/v2/chat", json={"message": "hello"}).json()
        tid = first["thread_id"]
        second = client.post("/v2/chat", json={"message": "again", "thread_id": tid}).json()
        bad = client.post("/v2/chat", json={"message": "x", "thread_id": "../etc"})
    finally:
        app.dependency_overrides.clear()

    assert second["thread_id"] == tid
    assert len(fake.sent[-1]) == 3  # user, model, user
    assert bad.status_code == 422


# ---------- real Postgres ----------


@pytest.fixture
def pg_schema():
    """A throwaway schema so the checkpoint tables don't touch the real ones."""
    url = get_settings().database_url
    try:
        admin = psycopg.connect(url, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable; run `docker compose up -d`")
    schema = f"test_{uuid.uuid4().hex[:8]}"
    admin.execute(f'CREATE SCHEMA "{schema}"')  # generated name, not user input
    try:
        yield url, schema
    finally:
        admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        admin.close()


def saver_in(url: str, schema: str) -> tuple[PostgresSaver, psycopg.Connection]:
    conn = psycopg.connect(url, **CONN_KWARGS)
    conn.execute(f'SET search_path TO "{schema}"')
    saver = PostgresSaver(conn)
    saver.setup()
    return saver, conn


def test_memory_survives_a_restart_in_postgres(pg_schema):
    url, schema = pg_schema
    fake = FakeGemini(call("add", a=1, b=2), text("3"), text("13"))

    # "Server 1" handles the first request, then goes away
    saver, conn = saver_in(url, schema)
    graph_with(fake, saver).invoke(new_turn("what is 1+2?", 5), thread("pg"))
    conn.close()

    # "Server 2": new connection, new graph, same thread_id
    saver, conn = saver_in(url, schema)
    try:
        result = graph_with(fake, saver).invoke(new_turn("add 10", 5), thread("pg"))
    finally:
        conn.close()

    assert result["answer"] == "13"
    assert len(fake.sent[-1]) == 5  # full history was loaded from Postgres
