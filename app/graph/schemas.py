"""Request/response models for /v2/chat."""

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.schemas import TokenUsage, ToolCallTrace


class V2ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    max_steps: int = Field(default=8, ge=1, le=15, description="Max LLM calls for this request.")


class V2ChatResponse(BaseModel):
    answer: str | None
    stop_reason: Literal["final_answer", "max_steps"] | None
    steps: int
    trace: list[ToolCallTrace]
    usage: TokenUsage
    model_used: str | None = Field(description="The Gemini model that produced the last reply.")
