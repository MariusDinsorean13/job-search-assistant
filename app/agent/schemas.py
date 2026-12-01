"""Request/response models for the /chat endpoint (the API's structured output)."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    max_steps: int = Field(default=8, ge=1, le=15, description="Max LLM calls for this request.")


class ToolCallTrace(BaseModel):
    """One tool call the agent made: what it asked for and what happened."""

    step: int
    tool: str
    args: dict[str, Any]
    ok: bool
    result_preview: str
    duration_ms: int


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    answer: str
    stop_reason: Literal["final_answer", "max_steps"]
    steps: int = Field(description="Number of LLM calls made.")
    trace: list[ToolCallTrace]
    usage: TokenUsage
