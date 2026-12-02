"""Compare the tokens of one cover-letter request before and after RAG (real API calls).

    uv run python -m app.rag.token_report [runs]

before: the step 2 prompt, without the RAG tools: the model reads the whole CV (read_cv)
after:  the step 3a prompt, with the RAG tools: the model searches the CV (search_cv)

Both prompts are fixed copies: the app itself went back to read_cv because of this result.

Same model and same request for both; GitHub tools are left out. Letters are not saved.
"""

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from google import genai
from google.genai import errors

from app.config import get_settings
from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller, retry_delay
from app.tools.registry import TOOLS, Tool

log = logging.getLogger("rag.tokens")

REQUEST = (
    "Write a short cover letter for this job and save it as token_report.md. "
    "Junior Python Developer at Acme: Python, FastAPI, PostgreSQL, teamwork."
)

# The step 2 system prompt, kept here as the fixed baseline
BEFORE_PROMPT = """You are a job-search assistant for a junior software developer.
Today is {today}.

You can search the web for job postings, save jobs to a database, look up saved
jobs, read the user's CV, and write cover letters.

Rules:
- Use tools for facts. Never invent job postings, companies or URLs.
- Only save jobs or write files when the user asks you to.
- Before writing a cover letter, read the CV and base the letter on real experience.
- If a tool returns an error, read it, fix your arguments and retry once, or explain
  the problem to the user.
- Keep final answers short and include job URLs when you mention jobs."""

# The step 3a system prompt
AFTER_PROMPT = """You are a job-search assistant for a junior software developer.
Today is {today}.

You can search the web for job postings, save jobs to a database, look up saved
jobs, rank them by fit to the user's CV, search the CV, and write cover letters.

Rules:
- Use tools for facts. Never invent job postings, companies or URLs.
- Only save jobs or write files when the user asks you to.
- Before writing a cover letter, call search_cv once, with all the job's main requirements
  in one query, and base the letter only on the experience it returns. Use read_cv only
  when the full CV is really needed: the user asks for it, or search_cv fails or returns
  too little.
- To say which saved jobs fit the user, call match_jobs and explain each match with the CV
  parts it returns. Say so when a match is weak.
- If a tool returns an error, read it, fix your arguments and retry once, or explain
  the problem to the user.
- Keep final answers short and include job URLs when you mention jobs."""

RAG_TOOLS = {"search_cv", "match_jobs"}
MAX_TRIES = 4


def variants() -> dict[str, tuple[str, dict[str, Tool]]]:
    tools = dict(TOOLS)
    tools["write_cover_letter"] = replace(
        tools["write_cover_letter"], fn=lambda args: "Saved cover letter."
    )
    before = {name: t for name, t in tools.items() if name not in RAG_TOOLS}
    return {"before": (BEFORE_PROMPT, before), "after": (AFTER_PROMPT, tools)}


def measure(llm: GeminiCaller, prompt: str, tools: dict[str, Tool]) -> dict[str, Any]:
    """Run the request once and return its token usage and the tools it called."""
    graph = build_graph(llm, tools=tools, needs_approval=frozenset(), system_prompt=prompt)
    state = graph.invoke(new_turn(REQUEST, 8))
    return {
        "input": state["usage"].get("input_tokens", 0),
        "output": state["usage"].get("output_tokens", 0),
        "total": state["usage"].get("total_tokens", 0),
        "steps": state["steps"],
        "tools": [t["tool"] for t in state["trace"]],
    }


def measure_with_patience(
    llm: GeminiCaller, prompt: str, tools: dict[str, Tool], sleep: Callable[[float], None]
) -> dict[str, Any]:
    """Repeat a run that hit the per-minute limit; an interrupted run is not counted."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return measure(llm, prompt, tools)
        except errors.APIError as e:
            wait = retry_delay(e) or 60
            # A long delay means the daily quota is used up: waiting won't help
            if e.code not in (429, 503) or wait > 120 or attempt == MAX_TRIES:
                raise
            log.info("Gemini returned %s, waiting %.0fs", e.code, wait)
            sleep(wait + 1)
    raise AssertionError("unreachable: the last attempt returns or raises")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    s = get_settings()
    client = genai.Client(api_key=s.gemini_api_key.get_secret_value())
    # One fixed model, no fallback: totals of different models are not comparable
    llm = GeminiCaller(client, s.gemini_fallback_model)
    log.info("model: %s, %d run(s) each", s.gemini_fallback_model, runs)

    averages = {}
    for name, (prompt, tools) in variants().items():
        results = []
        for _ in range(runs):
            result = measure_with_patience(llm, prompt, tools, time.sleep)
            log.info("%-6s %s", name, result)
            results.append(result)
            time.sleep(15)  # stay under the free tier's requests-per-minute limit
        averages[name] = sum(r["total"] for r in results) / runs
    before, after = averages["before"], averages["after"]
    log.info(
        "average total tokens: before %.0f, after %.0f (%+.0f%%)",
        before, after, 100 * (after - before) / before,
    )  # fmt: skip


if __name__ == "__main__":
    main()
