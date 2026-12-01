"""HTTP routes for the v2 (LangGraph) agent."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from google import genai
from google.genai import errors as genai_errors
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.agent.schemas import TokenUsage, ToolCallTrace
from app.config import get_settings
from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller
from app.graph.schemas import V2ChatRequest, V2ChatResponse

router = APIRouter(prefix="/v2", tags=["v2 (LangGraph)"])


def get_graph(request: Request) -> CompiledStateGraph:
    """Build the compiled graph once, on first use, and keep it on app.state."""
    state = request.app.state
    if getattr(state, "graph", None) is None:
        settings = get_settings()
        if not settings.gemini_api_key.get_secret_value():
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not set in .env.")
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        llm = GeminiCaller(client, settings.gemini_model, settings.gemini_fallback_model)
        # Set by the app's lifespan (Postgres); in-memory if the app started without it
        checkpointer = getattr(state, "checkpointer", None) or InMemorySaver()
        state.graph = build_graph(llm, checkpointer=checkpointer)
    return state.graph


Graph = Annotated[CompiledStateGraph, Depends(get_graph)]


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def to_response(thread_id: str, values: dict[str, Any]) -> V2ChatResponse:
    return V2ChatResponse(
        thread_id=thread_id,
        answer=values.get("answer"),
        stop_reason=values.get("stop_reason"),
        steps=values.get("steps", 0),
        trace=[ToolCallTrace(**t) for t in values.get("trace") or []],
        usage=TokenUsage(**(values.get("usage") or {})),
        model_used=values.get("model_used"),
    )


@router.post("/chat", response_model=V2ChatResponse)
def chat_v2(request: V2ChatRequest, graph: Graph) -> V2ChatResponse:
    """Run the LangGraph agent on one message. Pass `thread_id` to continue a conversation."""
    thread_id = request.thread_id or uuid.uuid4().hex
    try:
        values = graph.invoke(
            new_turn(request.message, request.max_steps), thread_config(thread_id)
        )
    except genai_errors.APIError as e:
        status = 429 if e.code == 429 else 502
        raise HTTPException(status_code=status, detail=f"Gemini API error: {e.message}") from e
    return to_response(thread_id, values)
