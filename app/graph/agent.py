"""The v2 agent as a LangGraph graph.

                         safe tool calls
            ┌──────────┐ ─────────────────────────────▶ ┌───────────┐
  START ──▶ │  agent   │                                │   tools   │
            │ (Gemini) │ ◀───────────────────────────── │ (run them)│
            └──────────┘                                └───────────┘
              │      │ save_job / write_cover_letter          ▲
              │      ▼                                        │
              │   ┌──────────┐  approved or declined          │
              │   │ approval │ ───────────────────────────────┘
              │   │(PAUSES)  │
              │   └──────────┘
              ▼ final answer / max_steps
             END

Compared with app/agent/loop.py, the `for` loop and its `if` become nodes and edges.
The LLM call and the tools themselves are the same. Because the graph's state is
checkpointed, it can stop in the middle (approval) and resume in a later HTTP request.
"""

import json
import logging
import time
from typing import Any

from google.genai import types
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent.loop import PREVIEW_CHARS, execute_tool
from app.graph.llm import GeminiCaller
from app.graph.prompt import build_system_prompt
from app.graph.state import AgentState
from app.mcp.tools import McpTool
from app.tools.registry import TOOLS, Tool

log = logging.getLogger("graph")

# Tools that change something (DB rows, files) need a human "yes" before they run
NEEDS_APPROVAL = frozenset({"save_job", "write_cover_letter"})
# Calls allowed per user message. Enforced here and not in the prompt: the model kept
# searching up to 8 times when the results were useless.
CALL_BUDGET = {"search_jobs": 3}
BUDGET_SPENT = (
    "Search limit reached: {limit} calls of {tool} per user message. Do not call it again. "
    "Report to the user what you found so far, even if that is nothing."
)
DECLINED = "The user declined this action. Do not retry it unless the user asks again."
ALREADY_DECLINED = (
    "Not run: the user already declined {tool} for this request. Do not call it again, also "
    "not with other arguments. Ask the user what they want instead."
)


def to_json(content: types.Content) -> dict[str, Any]:
    return content.model_dump(mode="json", exclude_none=True)


def from_json(data: dict[str, Any]) -> types.Content:
    return types.Content.model_validate(data)


def function_calls(content: dict[str, Any]) -> list[types.FunctionCall]:
    """The tool calls inside one (JSON) model turn."""
    return [p.function_call for p in from_json(content).parts or [] if p.function_call]


def _response_part(call: types.FunctionCall, output: dict[str, Any]) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(id=call.id, name=call.name, response=output)
    )


def build_graph(
    llm: GeminiCaller,
    tools: dict[str, Tool] | None = None,
    checkpointer=None,
    needs_approval: frozenset[str] = NEEDS_APPROVAL,
    system_prompt: str | None = None,  # override, used to compare prompts; has {today}
):
    tools = tools if tools is not None else TOOLS
    # Safety net: an MCP tool runs without approval only if its server declares it read-only.
    # (The GitHub server runs in read-only mode, so normally this adds nothing.)
    needs_approval = needs_approval | {
        name for name, t in tools.items() if isinstance(t, McpTool) and not t.read_only
    }
    config = types.GenerateContentConfig(
        system_instruction=build_system_prompt(tools, system_prompt),
        tools=[types.Tool(function_declarations=[t.declaration() for t in tools.values()])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    # ---------- node: agent ----------
    def agent(state: AgentState) -> dict[str, Any]:
        step = state.get("steps", 0) + 1
        contents = [from_json(c) for c in state["contents"]]
        response, model_used = llm.generate(contents, config)
        log.info("step %d: %s answered", step, model_used)

        usage = dict(state.get("usage") or {})
        if meta := response.usage_metadata:
            usage["input_tokens"] = usage.get("input_tokens", 0) + (meta.prompt_token_count or 0)
            usage["output_tokens"] = usage.get("output_tokens", 0) + (
                meta.candidates_token_count or 0
            )
            usage["total_tokens"] = usage.get("total_tokens", 0) + (meta.total_token_count or 0)

        update: dict[str, Any] = {"steps": step, "usage": usage, "model_used": model_used}

        if not response.candidates or response.candidates[0].content is None:
            reason = response.candidates[0].finish_reason if response.candidates else "none"
            answer = f"The model returned no answer (reason: {reason})."
            # Store a placeholder model turn so the conversation stays well-formed.
            placeholder = types.Content(role="model", parts=[types.Part(text=answer)])
            return update | {
                "contents": [to_json(placeholder)],
                "answer": answer,
                "stop_reason": "final_answer",
            }

        model_turn = response.candidates[0].content
        calls = response.function_calls or []

        if not calls:
            return update | {
                "contents": [to_json(model_turn)],
                "answer": (response.text or "").strip(),
                "stop_reason": "final_answer",
            }

        if step >= state["max_steps"]:
            log.warning("stopped: reached max_steps=%d", state["max_steps"])
            # Gemini requires every tool call to be followed by a tool result, even in later
            # requests on this thread, so answer the unexecuted calls before stopping.
            skipped = types.Content(
                role="user",
                parts=[_response_part(c, {"error": "Not executed: step limit reached."})
                       for c in calls],
            )
            return update | {
                "contents": [to_json(model_turn), to_json(skipped)],
                "answer": f"I stopped after {step} steps without finishing. "
                "Try a more specific request or raise max_steps.",
                "stop_reason": "max_steps",
            }

        return update | {"contents": [to_json(model_turn)]}

    # ---------- node: tools ----------
    def run_tools(state: AgentState) -> dict[str, Any]:
        step = state["steps"]
        trace = list(state.get("trace") or [])
        approvals = state.get("approvals") or {}
        declined_before = state.get("declined") or []
        declined_now: list[str] = []
        parts: list[types.Part] = []
        for i, call in enumerate(function_calls(state["contents"][-1])):
            args = dict(call.args or {})
            started = time.perf_counter()
            if call.name in needs_approval and call.name in declined_before:
                output = {"error": ALREADY_DECLINED.format(tool=call.name)}
            elif call.name in needs_approval and approvals.get(str(i)) is not True:
                output = {"error": DECLINED}  # declined, or (defensively) never approved
                declined_now.append(call.name)
            elif (limit := CALL_BUDGET.get(call.name or "")) is not None:
                # The trace is reset by every new user message, and so is the budget
                used = sum(t["tool"] == call.name for t in trace)
                if used >= limit:
                    output = {"error": BUDGET_SPENT.format(limit=limit, tool=call.name)}
                else:
                    output = execute_tool(call.name or "", args, tools)
                    if used == limit - 1:  # say so now, to save the model a useless step
                        output["note"] = BUDGET_SPENT.format(limit=limit, tool=call.name)
            else:
                output = execute_tool(call.name or "", args, tools)
            ok = "error" not in output
            log.info("step %d: %s -> %s", step, call.name, "ok" if ok else output["error"])
            trace.append(
                {
                    "step": step,
                    "tool": call.name or "",
                    "args": args,
                    "ok": ok,
                    "result_preview": json.dumps(output, default=str, ensure_ascii=False)[
                        :PREVIEW_CHARS
                    ],
                    "duration_ms": int((time.perf_counter() - started) * 1000),
                }
            )
            parts.append(_response_part(call, output))
        return {
            "contents": [to_json(types.Content(role="user", parts=parts))],
            "trace": trace,
            "approvals": {},  # decisions apply to this batch of calls only
            "declined": declined_before + declined_now,
        }

    # ---------- node: approval (human-in-the-loop) ----------
    def approval(state: AgentState) -> dict[str, Any]:
        """Pause before each sensitive call until a human approves or declines it.

        `interrupt()` stops the graph and saves its state; the HTTP request returns
        "needs_approval". When /approve resumes the thread, this node runs again from
        the top and `interrupt()` returns the human's answer. With several sensitive
        calls, it pauses once per call (earlier answers are replayed, not re-asked).

        A tool declined earlier for the same user message is not asked about again: the
        tools node refuses it. Otherwise a "no" to one job leads to a question about the next.
        """
        decisions: dict[str, bool] = {}
        for i, call in enumerate(function_calls(state["contents"][-1])):
            if call.name in needs_approval and call.name not in (state.get("declined") or []):
                answer = interrupt({"tool": call.name, "args": dict(call.args or {})})
                decisions[str(i)] = answer is True
                log.info("approval for %s: %s", call.name, decisions[str(i)])
        return {"approvals": decisions}

    # ---------- edges ----------
    def route_after_agent(state: AgentState) -> str:
        """The conditional edge: done -> END; sensitive tool -> approval; else -> tools."""
        if state.get("stop_reason"):
            return END
        if any(c.name in needs_approval for c in function_calls(state["contents"][-1])):
            return "approval"
        return "tools"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("approval", approval)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["approval", "tools", END])
    graph.add_edge("approval", "tools")
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


def new_turn(message: str, max_steps: int) -> dict[str, Any]:
    """Graph input for a new user message: append it and reset the per-request fields."""
    user = types.Content(role="user", parts=[types.Part.from_text(text=message)])
    return {
        "contents": [to_json(user)],
        "trace": [],
        "usage": {},
        "steps": 0,
        "max_steps": max_steps,
        "answer": None,
        "stop_reason": None,
        "model_used": None,
        "approvals": {},
        "declined": [],
    }
