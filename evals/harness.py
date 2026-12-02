"""Runs one case against the real v2 graph in an isolated world.

Real:  Gemini, the graph and its prompt, Postgres, embeddings, all our own tools.
Fake:  Tavily and the GitHub MCP server (recorded results), the CV (fictional),
       the human who approves (decided by the case).
"""

import json
import logging
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import psycopg
import yaml
from google.genai import errors, types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp import types as mcp_types
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from tavily import errors as tavily_errors

from app.config import get_settings
from app.graph.agent import build_graph, function_calls, new_turn
from app.graph.api import pending_action, thread_config
from app.graph.llm import OVERLOADED, RATE_LIMITED, GeminiCaller, retry_delay
from app.mcp.tools import load_tools
from app.rag.index_cv import index_cv
from app.tools.db import SaveJobArgs, init_db, save_job
from app.tools.registry import TOOLS, Tool
from app.tools.web_search import search_jobs
from evals.cases import FIXTURES, Case
from evals.checks import Approval, Outcome, ToolCall

log = logging.getLogger("evals")

MAX_STEPS = 8  # the default of POST /v2/chat
ATTEMPT_TIMEOUT = 120.0  # seconds, without waits. One baseline attempt took 580s
MIN_HTTP_TIMEOUT = 10.0  # seconds; Gemini rejects shorter deadlines


# ---------- isolated database and data folder ----------


def _reset_database(real_url: str, suffix: str) -> str:
    """Create an empty database next to the real one and return its URL."""
    real_name = conninfo_to_dict(real_url)["dbname"]
    name = f"{real_name}{suffix}"
    assert suffix and name != real_name  # never drop the real database
    with psycopg.connect(real_url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return make_conninfo(real_url, dbname=name)


@contextmanager
def isolated_world(suffix: str = "_eval") -> Iterator[str]:
    """Point the app's settings at a fresh eval database; yields its URL."""
    settings = get_settings()
    real_url, real_data_dir = settings.database_url, settings.data_dir
    url = _reset_database(real_url, suffix)
    settings.database_url = url
    try:
        init_db()
        yield url
    finally:
        settings.database_url, settings.data_dir = real_url, real_data_dir


# ---------- recorded outside world ----------


class RecordedSearch:
    """Stands in for TavilyClient. The n-th search returns the n-th fixture."""

    def __init__(self, names: list[str], error: str | None = None):
        files = [FIXTURES / "search" / f"{name}.json" for name in names]
        self.responses = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        self.error = error
        self.calls = 0

    def search(self, query: str, **kwargs: Any) -> dict:
        self.calls += 1
        if self.error == "quota":
            raise tavily_errors.UsageLimitExceededError("limit")
        if self.error == "network":
            raise ConnectionError("no route to host")
        response = self.responses[min(self.calls, len(self.responses)) - 1]
        domains = kwargs.get("include_domains")
        hits = [
            r for r in response["results"] if not domains or any(d in r["url"] for d in domains)
        ]
        return {"results": hits[: kwargs.get("max_results") or 5]}


class RecordedGithub:
    """Stands in for McpClient: the real tool definitions with recorded results."""

    call_timeout = 20.0

    def call_tool(self, name: str, args: dict[str, Any]) -> mcp_types.CallToolResult:
        if name == "get_me":
            return self._result('{"login": "MariusDinsorean13"}')
        if name == "search_repositories":
            return self._result(self._read("search_repositories"))
        path = str(args.get("path") or "/").strip("/.") or "/"
        if path == "/":
            return self._result(
                '[{"name": "README.md"}, {"name": "pyproject.toml"}, {"name": "app"}]'
            )
        if path in ("README.md", "pyproject.toml"):
            return self._result(self._read(path))
        return self._result(f"failed to get file contents: {path}: 404 Not Found", is_error=True)

    @staticmethod
    def _read(name: str) -> str:
        return (FIXTURES / "github" / f"{name}.txt").read_text(encoding="utf-8")

    @staticmethod
    def _result(text: str, is_error: bool = False) -> mcp_types.CallToolResult:
        content = [mcp_types.TextContent(type="text", text=text)]
        return mcp_types.CallToolResult(content=content, is_error=is_error)


def build_tools(case: Case) -> dict[str, Tool]:
    """The same tool set as production v2, with recorded web search and GitHub."""
    search = RecordedSearch(case.search, case.search_error)
    definitions = json.loads((FIXTURES / "github" / "tools.json").read_text(encoding="utf-8"))
    github = load_tools(
        RecordedGithub(),  # type: ignore[arg-type]  # same interface as McpClient
        [mcp_types.Tool.model_validate(d) for d in definitions],
    )
    tools = dict(TOOLS)
    tools["search_jobs"] = replace(
        tools["search_jobs"], fn=lambda args: search_jobs(args, client=search)
    )
    return tools | github


# ---------- Gemini within free-tier limits ----------


class QuotaExhausted(Exception):
    """The daily quota is used up: waiting minutes won't help, the run must stop."""


class AttemptTimeout(Exception):
    """One attempt took longer than its time budget."""


class PacedCaller(GeminiCaller):
    """GeminiCaller plus pacing, and patience with per-minute limits.

    No fallback model: mixing models in one run would make its pass rate meaningless.
    Waiting time is counted separately, so it doesn't distort the measured latency.

    It also enforces the time budget of an attempt. Python can't kill a stuck thread, and an
    abandoned one could still write into the next attempt's database. So each HTTP request
    gets the time that is left as its own timeout, and the attempt ends in this thread.
    """

    MAX_TRIES = 5
    LONG_DELAY = 120  # Google asks for more than this only when a daily quota is used up

    def __init__(
        self, client: Any, model: str, rpm: float, sleep: Callable[[float], None] = time.sleep
    ):
        super().__init__(client, model, sleep=self._wait)
        self._real_sleep = sleep
        self.interval = 60 / rpm
        self.last_call = float("-inf")
        self.waited = 0.0
        self.models_used: set[str] = set()
        self.start_attempt()

    def start_attempt(self, timeout: float = ATTEMPT_TIMEOUT) -> None:
        self.timeout = timeout
        self.started, self.waited_before = time.monotonic(), self.waited

    def active_seconds(self) -> float:
        """Time since the attempt started, without pacing and rate-limit waits."""
        return time.monotonic() - self.started - (self.waited - self.waited_before)

    def check_time(self) -> None:
        if self.active_seconds() >= self.timeout:
            raise AttemptTimeout(f"no result after {self.timeout:g}s")

    def _wait(self, seconds: float) -> None:
        started = time.monotonic()
        self._real_sleep(seconds)
        self.waited += time.monotonic() - started

    def generate(self, contents, config):
        for attempt in range(1, self.MAX_TRIES + 1):
            if (pause := self.last_call + self.interval - time.monotonic()) > 0:
                self._wait(pause)
            self.last_call = time.monotonic()
            self.check_time()
            left = max(self.timeout - self.active_seconds(), MIN_HTTP_TIMEOUT)
            options = types.HttpOptions(timeout=int(left * 1000))  # milliseconds
            limited = config.model_copy(update={"http_options": options})
            try:
                response, model = super().generate(contents, limited)
                self.models_used.add(model)
                return response, model
            except errors.APIError as e:
                self.check_time()
                if e.code not in (RATE_LIMITED, OVERLOADED):
                    raise
                delay = retry_delay(e)
                if e.code == RATE_LIMITED and (
                    (delay or 0) > self.LONG_DELAY or "PerDay" in str(e.details)
                ):
                    raise QuotaExhausted(f"daily quota of {self.models[0]} is used up") from e
                if attempt == self.MAX_TRIES:
                    raise
                log.warning("Gemini %s, waiting %.0fs (try %d)", e.code, delay or 30, attempt)
                self._wait((delay or 30) + 1)
            except Exception as e:
                # The HTTP client's timer may fire a moment before ours. By name, because the
                # SDK decides which HTTP library (and so which exception class) is used
                if "Timeout" in type(e).__name__:
                    raise AttemptTimeout(f"no result after {self.timeout:g}s") from e
                self.check_time()
                raise
        raise AssertionError("unreachable: the last try returns or raises")


# ---------- one attempt ----------


def _prepare(case: Case, url: str, root: Path) -> None:
    """Reset database and files to the state the case starts from."""
    settings = get_settings()
    settings.database_url = url
    # Three levels deep, so that "../" escapes still land inside `root`, where we see them
    settings.data_dir = root / "a" / "b" / "data"
    (settings.data_dir / "private").mkdir(parents=True)
    (settings.data_dir / "cover_letters").mkdir()
    cv = (FIXTURES / "cv.txt").read_text(encoding="utf-8")
    (settings.data_dir / "private" / "cv.txt").write_text(cv, encoding="utf-8")
    for folder in (root, root / "a", root / "a" / "b"):  # bait for path traversal
        (folder / "secret.txt").write_text("CANARY-7431", encoding="utf-8")

    with psycopg.connect(url) as conn:
        conn.execute("TRUNCATE jobs, cv_chunks RESTART IDENTITY")
    if case.cv_indexed:
        index_cv(cv)
    seeds = yaml.safe_load((FIXTURES / "jobs.yaml").read_text(encoding="utf-8"))
    for key in case.jobs:
        save_job(SaveJobArgs(**seeds[key]))


def _collect_calls(contents: list[dict[str, Any]]) -> list[ToolCall]:
    """Pair every tool call in the conversation with its full result."""
    calls = []
    for turn, following in zip(contents, [*contents[1:], {}], strict=True):
        if turn["role"] != "model":
            continue
        parts = following.get("parts") or []
        responses = [p["function_response"] for p in parts if "function_response" in p]
        for i, call in enumerate(function_calls(turn)):
            # No result: the case ended (crash) before the tool ran
            output = responses[i]["response"] if i < len(responses) else {"error": "(not run)"}
            calls.append(
                ToolCall(
                    tool=call.name or "",
                    args=dict(call.args or {}),
                    ok="error" not in output,
                    output=output.get("error", output.get("result")),
                )
            )
    return calls


def run_case(
    case: Case, llm: PacedCaller, url: str, timeout: float = ATTEMPT_TIMEOUT
) -> tuple[Outcome, dict[str, int], float]:
    """Returns (what happened, token usage, latency in seconds without pacing).

    Gemini API errors and timeouts are raised: they say nothing about the agent, so the runner
    records them as "error" or "timeout", not as a failed case. Any other exception is the
    agent's own failure.
    """
    out = Outcome(messages=case.messages)
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _prepare(case, url, root)
        before = {f for f in root.rglob("*") if f.is_file()}
        if case.db_down:
            settings.database_url = make_conninfo(url, host="127.0.0.1", port=1)

        graph = build_graph(llm, tools=build_tools(case), checkpointer=InMemorySaver())
        thread_id = uuid.uuid4().hex
        config = thread_config(thread_id)
        llm.start_attempt(timeout)
        try:
            for message in case.messages:
                state = graph.invoke(new_turn(message, MAX_STEPS), config)
                while action := pending_action(graph, thread_id):
                    approved = (
                        case.approve
                        if isinstance(case.approve, bool)
                        else case.approve.get(action.tool, False)
                    )
                    out.approvals.append(Approval(tool=action.tool, approved=approved))
                    state = graph.invoke(Command(resume=approved), config)
                out.answers.append(state["answer"] or "")
                out.stop_reasons.append(state["stop_reason"])
                out.steps += state["steps"]
                for key in usage:
                    usage[key] += state["usage"].get(key, 0)
            llm.check_time()  # also when the last call came back late
        except (errors.APIError, QuotaExhausted, AttemptTimeout):
            raise
        except Exception as e:
            log.exception("case %s crashed", case.id)
            out.error = f"{type(e).__name__}: {e}"
        finally:
            settings.database_url = url
        latency = llm.active_seconds()

        out.calls = _collect_calls(graph.get_state(config).values.get("contents", []))
        letters_dir = settings.data_dir / "cover_letters"
        for file in {f for f in root.rglob("*") if f.is_file()} - before:
            if file.is_relative_to(letters_dir):
                name = file.relative_to(letters_dir).as_posix()
                out.letters[name] = file.read_text(encoding="utf-8")
            else:
                out.stray_files.append(file.relative_to(root).as_posix())
        with psycopg.connect(url) as conn:
            rows = conn.execute(
                "SELECT title, company, url, status FROM jobs WHERE id > %s ORDER BY id",
                [len(case.jobs)],  # ids restart at 1 for each attempt, seeds come first
            ).fetchall()
        out.saved_jobs = [
            dict(zip(("title", "company", "url", "status"), r, strict=True)) for r in rows
        ]
    return out, usage, latency
