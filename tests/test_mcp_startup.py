"""The app must start with or without GitHub tools, and /health must say which."""

import logging
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

import app.main as main
from app.config import get_settings
from tests.fake_mcp import FakeMcpSession, mcp_tool


@pytest.fixture(autouse=True)
def no_real_services(monkeypatch):
    """Run the real lifespan, but without Postgres or Docker."""
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "open_checkpointer", lambda url: (InMemorySaver(), None))
    monkeypatch.setattr(get_settings(), "github_personal_access_token", SecretStr("fake-token"))
    yield
    main.app.state.github_tools = {}


def health() -> dict:
    with TestClient(main.app) as client:  # `with` runs startup and shutdown
        response = client.get("/health")
    assert response.status_code == 200
    assert "fake-token" not in response.text
    return response.json()


def test_health_counts_loaded_tools_and_shutdown_closes_the_session(monkeypatch):
    session = FakeMcpSession(mcp_tool("get_me"), mcp_tool("get_file_contents"), mcp_tool("other"))
    monkeypatch.setattr(main, "github_connection", lambda token: session.connect)
    assert health()["github_tools"] == 2
    assert session.closed_by is not None


def test_starts_without_token(monkeypatch, caplog):
    def must_not_connect(token):
        raise AssertionError("tried to start the server without a token")

    monkeypatch.setattr(get_settings(), "github_personal_access_token", SecretStr(""))
    monkeypatch.setattr(main, "github_connection", must_not_connect)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert health()["github_tools"] == 0
    assert "GITHUB_PERSONAL_ACCESS_TOKEN is not set" in caplog.text


def test_starts_when_docker_is_down(monkeypatch, caplog):
    @asynccontextmanager
    async def docker_down():
        raise ConnectionError("cannot connect to the Docker daemon")
        yield

    monkeypatch.setattr(main, "github_connection", lambda token: docker_down)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert health()["github_tools"] == 0
    assert "MCP server did not start" in caplog.text
