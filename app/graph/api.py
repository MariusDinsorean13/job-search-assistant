"""HTTP routes for the v2 (LangGraph) agent.

Flow with human-in-the-loop:
    POST /v2/chat                      -> status "completed"  (answer)
                                       -> status "needs_approval" (pending_action)
    POST /v2/chat/{thread_id}/approve  -> resumes the paused graph; same response shape
                                          (it may pause again for the next action)
"""

import logging
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from google import genai
from google.genai import errors as genai_errors
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.agent.schemas import TokenUsage, ToolCallTrace
from app.config import get_settings
from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller
from app.graph.schemas import ApprovalRequest, PendingAction, V2ChatRequest, V2ChatResponse
from app.tools.registry import TOOLS

log = logging.getLogger("graph.api")

router = APIRouter(prefix="/v2", tags=["v2 (LangGraph)"])


def get_graph(request: Request) -> CompiledStateGraph:
    """Build the compiled graph once, on first use, and keep it on app.state."""
    state = request.app.state
    if getattr(state, "graph", None) is None:
        settings = get_settings()
        if not settings.gemini_api_key.get_secret_value():
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not set in .env.")
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        llm = GeminiCaller(
            client,
            settings.gemini_model,
            settings.gemini_fallback_model,
            cooldown=settings.gemini_circuit_cooldown,
        )
        # Set by the app's lifespan (Postgres); in-memory if the app started without it
        checkpointer = getattr(state, "checkpointer", None) or InMemorySaver()
        # Our own tools plus whatever the GitHub MCP server provided at startup (maybe none)
        tools = TOOLS | getattr(state, "github_tools", {})
        state.graph = build_graph(llm, tools=tools, checkpointer=checkpointer)
    return state.graph


Graph = Annotated[CompiledStateGraph, Depends(get_graph)]
ThreadId = Annotated[str, Path(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")]


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def pending_action(graph: CompiledStateGraph, thread_id: str) -> PendingAction | None:
    """The action the thread is paused on, if any (from the saved checkpoint)."""
    interrupts = graph.get_state(thread_config(thread_id)).interrupts
    return PendingAction(**interrupts[0].value) if interrupts else None


def run(graph: CompiledStateGraph, thread_id: str, graph_input: Any) -> V2ChatResponse:
    """Invoke or resume the graph and turn the resulting state into a response."""
    try:
        values = graph.invoke(graph_input, thread_config(thread_id))
    except genai_errors.APIError as e:
        status = 429 if e.code == 429 else 502
        raise HTTPException(status_code=status, detail=f"Gemini API error: {e.message}") from e

    log.info("thread %s: %d steps, usage %s", thread_id, values["steps"], values["usage"])
    pending = pending_action(graph, thread_id)
    return V2ChatResponse(
        thread_id=thread_id,
        status="needs_approval" if pending else "completed",
        pending_action=pending,
        answer=None if pending else values.get("answer"),
        stop_reason=None if pending else values.get("stop_reason"),
        steps=values.get("steps", 0),
        trace=[ToolCallTrace(**t) for t in values.get("trace") or []],
        usage=TokenUsage(**(values.get("usage") or {})),
        model_used=values.get("model_used"),
    )


@router.post("/chat", response_model=V2ChatResponse)
def chat_v2(request: V2ChatRequest, graph: Graph) -> V2ChatResponse:
    """Run the LangGraph agent on one message. Pass `thread_id` to continue a conversation."""
    thread_id = request.thread_id or uuid.uuid4().hex
    if request.thread_id and pending_action(graph, thread_id):
        # A new message now would leave the paused tool call without a result,
        # which Gemini rejects. Make the client decide first.
        raise HTTPException(
            status_code=409,
            detail="This thread is waiting for approval. POST /v2/chat/{thread_id}/approve first.",
        )
    return run(graph, thread_id, new_turn(request.message, request.max_steps))


@router.post("/chat/{thread_id}/approve", response_model=V2ChatResponse)
def approve(thread_id: ThreadId, decision: ApprovalRequest, graph: Graph) -> V2ChatResponse:
    """Approve or decline the pending action and let the agent continue."""
    if pending_action(graph, thread_id) is None:
        raise HTTPException(status_code=409, detail="Nothing is waiting for approval here.")
    return run(graph, thread_id, Command(resume=decision.approved))
