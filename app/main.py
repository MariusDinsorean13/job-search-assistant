"""FastAPI entry point. Run with: uv run uvicorn app.main:app --reload"""

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import get_settings

app = FastAPI(
    title="Job-Search Assistant",
    description="An AI agent that finds jobs, tracks them, and drafts cover letters.",
    version="0.1.0",
)


class HealthResponse(BaseModel):
    status: str
    model: str
    gemini_key_set: bool
    tavily_key_set: bool


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check that also shows which config is present (never the secret values)."""
    s = get_settings()
    return HealthResponse(
        status="ok",
        model=s.gemini_model,
        gemini_key_set=bool(s.gemini_api_key.get_secret_value()),
        tavily_key_set=bool(s.tavily_api_key.get_secret_value()),
    )
