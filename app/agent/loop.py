"""A hand-written tool-calling loop (no LangChain, no automatic function calling).

The whole "agent" is this cycle:

    1. send the conversation + tool declarations to Gemini
    2. if Gemini answers with text      -> done, return it
    3. if Gemini asks for tool call(s)  -> run them, append the results, go to 1
    4. stop after `max_steps` LLM calls, whatever happens

Every step is logged and recorded in a trace, so nothing is hidden.
"""

import json
import logging
import time
from datetime import date
from typing import Any, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.agent.schemas import ChatResponse, TokenUsage, ToolCallTrace
from app.config import get_settings
from app.tools.base import ToolError
from app.tools.registry import TOOLS, Tool

log = logging.getLogger("agent")

PREVIEW_CHARS = 300

SYSTEM_PROMPT = """You are a job-search assistant for a junior software developer.
Today is {today}.

You can search the web for job postings, save jobs to a database, look up saved
jobs, rank them by fit to the user's CV, search the CV, and write cover letters.

Rules:
- Use tools for facts. Never invent job postings, companies or URLs.
- Call save_job only if the user asked, in this conversation, to save that job. Finding a job
  or writing a cover letter for it is not a request to save it. If a save is declined, do not
  save another job instead: ask the user what they want.
- Write files only when the user asks for them. Asking for a cover letter is such a request.
- Before writing a cover letter, call search_cv once, with all the job's main requirements
  in one query, and base the letter only on the experience it returns. Use read_cv only
  when the full CV is really needed: the user asks for it, or search_cv fails or returns
  too little.
- To say which saved jobs fit the user, call match_jobs and explain each match with the CV
  parts it returns. Say so when a match is weak.
- Sign cover letters with the name in the CV, never with a guess or a placeholder.
- Report outcomes exactly as the tools returned them. Give the file path from the tool result,
  not the one that was asked for, and say so if they differ. Never claim that something was
  saved, written or found after a tool error or a declined action.
- If a tool returns an error, read it, fix your arguments and retry once, or explain
  the problem to the user.
- Keep final answers short and include job URLs when you mention jobs."""


class GenAIClient(Protocol):
    """The part of genai.Client we use (lets tests pass in a fake)."""

    @property
    def models(self) -> Any: ...


# ---------- running one tool ----------


def _to_jsonable(value: Any) -> Any:
    """Convert tool output (Pydantic models, lists of them, str...) into plain JSON data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def execute_tool(name: str, raw_args: dict[str, Any] | None, tools: dict[str, Tool]) -> dict:
    """Run one tool and ALWAYS return a dict, never raise.

    Success -> {"result": ...}; any failure -> {"error": "..."}.
    The error text goes back to the model so it can correct itself.
    """
    tool = tools.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name!r}. Available: {sorted(tools)}"}
    try:
        args = tool.args_model.model_validate(raw_args or {})
        return {"result": _to_jsonable(tool.fn(args))}
    except ValidationError as e:
        # Give the model a compact, fixable description of what was wrong
        problems = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
        )
        return {"error": f"Invalid arguments for {name}: {problems}"}
    except ToolError as e:
        return {"error": str(e)}
    except Exception:
        log.exception("Unexpected error in tool %s", name)
        return {"error": f"Internal error while running {name}."}


# ---------- the loop ----------


def run_agent(
    message: str,
    *,
    max_steps: int = 8,
    client: GenAIClient | None = None,
    tools: dict[str, Tool] | None = None,
    model: str | None = None,
) -> ChatResponse:
    settings = get_settings()
    tools = tools if tools is not None else TOOLS
    model = model or settings.gemini_model
    if client is None:
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(today=date.today().isoformat()),
        tools=[types.Tool(function_declarations=[t.declaration() for t in tools.values()])],
        # We run tools ourselves so every step is visible and under our control.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    # The conversation so far. It grows with every model turn and tool result.
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=message)])
    ]
    trace: list[ToolCallTrace] = []
    usage = TokenUsage()

    for step in range(1, max_steps + 1):
        log.info("step %d: calling %s", step, model)
        response = client.models.generate_content(model=model, contents=contents, config=config)
        _add_usage(usage, response)

        if not response.candidates or response.candidates[0].content is None:
            # e.g. finish_reason=SAFETY when a response is blocked
            reason = response.candidates[0].finish_reason if response.candidates else "none"
            log.warning("step %d: empty response (%s)", step, reason)
            answer = f"The model returned no answer (reason: {reason})."
            return _done(answer, "final_answer", step, trace, usage)

        # Append the model's turn exactly as received. This keeps Gemini's "thought
        # signatures", which newer models require to be sent back with tool results.
        contents.append(response.candidates[0].content)

        calls = response.function_calls or []
        if not calls:
            answer = (response.text or "").strip()
            log.info("step %d: final answer (%d chars)", step, len(answer))
            return _done(answer, "final_answer", step, trace, usage)

        # The model may ask for several tools at once; answer all of them in one turn.
        result_parts: list[types.Part] = []
        for call in calls:
            args = dict(call.args or {})
            log.info("step %d: tool %s(%s)", step, call.name, json.dumps(args, default=str)[:200])

            started = time.perf_counter()
            output = execute_tool(call.name or "", args, tools)
            duration_ms = int((time.perf_counter() - started) * 1000)

            ok = "error" not in output
            preview = json.dumps(output, default=str, ensure_ascii=False)[:PREVIEW_CHARS]
            log.info("step %d: %s -> %s", step, call.name, "ok" if ok else output["error"])
            trace.append(
                ToolCallTrace(
                    step=step,
                    tool=call.name or "",
                    args=args,
                    ok=ok,
                    result_preview=preview,
                    duration_ms=duration_ms,
                )
            )
            result_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response=output
                    )
                )
            )

        contents.append(types.Content(role="user", parts=result_parts))

    log.warning("stopped: reached max_steps=%d", max_steps)
    return _done(
        f"I stopped after {max_steps} steps without finishing. "
        "Try a more specific request or raise max_steps.",
        "max_steps",
        max_steps,
        trace,
        usage,
    )


def _add_usage(usage: TokenUsage, response: types.GenerateContentResponse) -> None:
    meta = response.usage_metadata
    if meta is None:
        return
    usage.input_tokens += meta.prompt_token_count or 0
    usage.output_tokens += meta.candidates_token_count or 0
    usage.total_tokens += meta.total_token_count or 0


def _done(answer, stop_reason, steps, trace, usage) -> ChatResponse:
    return ChatResponse(
        answer=answer, stop_reason=stop_reason, steps=steps, trace=trace, usage=usage
    )
