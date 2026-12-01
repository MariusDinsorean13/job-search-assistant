"""HTTP routes for the v2 (LangGraph) agent."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from google import genai
from google.genai import errors as genai_errors
from langgraph.graph.state import CompiledStateGraph

from app.agent.schemas import TokenUsage, ToolCallTrace
from app.config import get_settings
from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller
from app.graph.schemas import V2ChatRequest, V2ChatResponse

router = APIRouter(prefix="/v2", tags=["v2 (LangGraph)"])


def get_graph(request: Request):
    """Build the compiled graph once, on first use, and keep it on app.state."""
    state = request.app.state
    if getattr(state, "graph", None) is None:
        settings = get_settings()
        if not settings.gemini_api_key.get_secret_value():
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not set in .env.")
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        llm = GeminiCaller(client, settings.gemini_model, settings.gemini_fallback_model)
        state.graph = build_graph(llm)
    return state.graph


def to_response(values: dict[str, Any]) -> V2ChatResponse:
    return V2ChatResponse(
        answer=values.get("answer"),
        stop_reason=values.get("stop_reason"),
        steps=values.get("steps", 0),
        trace=[ToolCallTrace(**t) for t in values.get("trace") or []],
        usage=TokenUsage(**(values.get("usage") or {})),
        model_used=values.get("model_used"),
    )


Graph = Annotated[CompiledStateGraph, Depends(get_graph)]


@router.post("/chat", response_model=V2ChatResponse)
def chat_v2(request: V2ChatRequest, graph: Graph) -> V2ChatResponse:
    """Run the LangGraph agent on one message."""
    try:
        values = graph.invoke(new_turn(request.message, request.max_steps))
    except genai_errors.APIError as e:
        status = 429 if e.code == 429 else 502
        raise HTTPException(status_code=status, detail=f"Gemini API error: {e.message}") from e
    return to_response(values)
