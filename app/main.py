"""FastAPI entry point. Run with: uv run uvicorn app.main:app --reload"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.agent.loop import run_agent
from app.agent.schemas import ChatRequest, ChatResponse
from app.config import get_settings
from app.graph.api import router as v2_router
from app.graph.memory import open_checkpointer
from app.mcp.client import McpClient, github_connection
from app.mcp.tools import load_tools
from app.tools.base import ToolError
from app.tools.db import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Create the jobs table on startup. If Postgres is down, start anyway:
    # the DB tools will report "Database unavailable" to the agent.
    try:
        init_db()
        log.info("database ready")
    except ToolError as e:
        log.warning("database not ready: %s", e)

    # v2 conversation memory (LangGraph checkpointer) in the same Postgres
    app.state.checkpointer, pool = open_checkpointer(get_settings().database_url)

    # GitHub MCP server for v2. Optional: without it, the agent just has fewer tools.
    app.state.github_tools = {}
    github: McpClient | None = None
    if token := get_settings().github_personal_access_token.get_secret_value():
        github = McpClient(github_connection(token))
        try:
            app.state.github_tools = load_tools(github, await github.start())
        except Exception as e:
            log.warning(
                "GitHub tools disabled, MCP server did not start (is Docker running?): %r", e
            )
    else:
        log.warning("GitHub tools disabled: GITHUB_PERSONAL_ACCESS_TOKEN is not set")

    try:
        yield
    finally:
        if github is not None:
            await github.stop()
        if pool is not None:
            pool.close()


app = FastAPI(
    title="Job-Search Assistant",
    description="An AI agent that finds jobs, tracks them, and drafts cover letters.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(v2_router)  # POST /v2/chat — the LangGraph version of /chat


class HealthResponse(BaseModel):
    status: str
    model: str
    gemini_key_set: bool
    tavily_key_set: bool
    github_tools: int  # GitHub MCP tools loaded at startup; 0 = running without them


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check that also shows which config is present (never the secret values)."""
    s = get_settings()
    return HealthResponse(
        status="ok",
        model=s.gemini_model,
        gemini_key_set=bool(s.gemini_api_key.get_secret_value()),
        tavily_key_set=bool(s.tavily_api_key.get_secret_value()),
        github_tools=len(getattr(app.state, "github_tools", {})),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the agent on one message; returns the answer plus a trace of tool calls."""
    # A plain `def` (not async) so FastAPI runs this blocking call in a worker thread.
    if not get_settings().gemini_api_key.get_secret_value():
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not set in .env.")
    try:
        return run_agent(request.message, max_steps=request.max_steps)
    except genai_errors.APIError as e:
        # 429 = free-tier rate limit; pass it through so the client knows to wait.
        status = 429 if e.code == 429 else 502
        raise HTTPException(status_code=status, detail=f"Gemini API error: {e.message}") from e
