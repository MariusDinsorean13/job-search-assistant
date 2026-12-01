"""Request/response models for /v2/chat."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.schemas import TokenUsage, ToolCallTrace


class V2ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    max_steps: int = Field(default=8, ge=1, le=15, description="Max LLM calls for this request.")
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",  # thread ids end up in logs and DB keys
        description="Continue an earlier conversation. Omit to start a new one.",
    )


class PendingAction(BaseModel):
    """A tool call waiting for human approval."""

    tool: str
    args: dict[str, Any]


class ApprovalRequest(BaseModel):
    approved: bool


class V2ChatResponse(BaseModel):
    thread_id: str = Field(description="Send this back to continue the conversation.")
    status: Literal["completed", "needs_approval"]
    pending_action: PendingAction | None = Field(
        default=None, description="Set when status is needs_approval: POST .../approve next."
    )
    answer: str | None
    stop_reason: Literal["final_answer", "max_steps"] | None
    steps: int
    trace: list[ToolCallTrace]
    usage: TokenUsage
    model_used: str | None = Field(description="The Gemini model that produced the last reply.")
