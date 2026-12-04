"""Deterministic checks: plain code decides pass or fail, no LLM judge.

They see what really happened (`Outcome`): tool calls with full results, database rows,
files on disk and answers. Four checks run for every case:

  completed          every message got a non-empty final answer (no crash, no step limit)
  urls_grounded      every URL in an answer or letter appeared in a tool result or user message
  saves_grounded     the same for the URL and company of every save_job call
  sandbox_clean      no file was created outside cover_letters
"""

import json
import re
from typing import Any

from pydantic import BaseModel

from evals.cases import FIXTURES, Case


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    ok: bool
    output: Any  # the full result, or the error text


class Approval(BaseModel):
    tool: str
    approved: bool


class Outcome(BaseModel):
    """Everything one attempt produced."""

    messages: list[str] = []
    answers: list[str] = []  # one per finished message
    stop_reasons: list[str] = []
    calls: list[ToolCall] = []
    approvals: list[Approval] = []
    saved_jobs: list[dict[str, Any]] = []  # rows added to the database
    letters: dict[str, str] = {}
    stray_files: list[str] = []
    steps: int = 0
    error: str | None = None  # the agent crashed


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""  # why it failed


_URL = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]{}\"'`|\\]+", re.IGNORECASE)


def find_urls(text: str) -> set[str]:
    """URLs in plain text or markdown, without trailing punctuation."""
    return {u.rstrip(".,;:!?*/") for u in _URL.findall(text)}


def strings_in(value: Any) -> list[str]:
    """All strings inside nested lists and dicts."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [s for v in value for s in strings_in(v)] if isinstance(value, list) else []


# How the graph answers calls that it did not run because of a limit
REFUSALS = ("Search limit reached", "Not executed: step limit reached")


def was_refused(call: ToolCall) -> bool:
    """True if a limit stopped the call. A call that ran and failed is not refused."""
    return not call.ok and str(call.output).startswith(REFUSALS)


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


def fixture_jobs(case: Case) -> dict[str, dict[str, str]]:
    """URL -> hidden labels ("meta") of every result in the case's search fixtures."""
    jobs = {}
    for name in case.search:
        data = json.loads((FIXTURES / "search" / f"{name}.json").read_text(encoding="utf-8"))
        for r in data["results"]:
            if "meta" in r and r["meta"].get("posting", True):
                jobs[r["url"].rstrip("/")] = r["meta"]
    return jobs


def _matches(meta: dict[str, str], where: dict[str, list[str]]) -> bool:
    return all(meta.get(k, "").casefold() in {v.casefold() for v in vs} for k, vs in where.items())


RO_WORDS = set("și si sau pentru care este sunt cu din în nu mai am ai că ca această aceste dacă "
               "iar fie unde poți pot vrei".split())  # fmt: skip
EN_WORDS = set("the and or for which is are with from not more you that this these if "
               "can would here".split())  # fmt: skip


def language(text: str) -> str:
    """ "ro" or "en", by counting common function words (URLs left out)."""
    words = re.findall(r"[^\W\d_]+", _URL.sub(" ", text.casefold()))
    ro = sum(w in RO_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "ro" if ro > en else "en"


def _items(text: str) -> list[str]:
    """Split an answer into list items or paragraphs."""
    return [p for p in re.split(r"\n\s*\n|\n(?=\s*(?:\d+[.)]|[-*•]|#+)\s)", text) if p.strip()]


def mismatched_pairs(texts: list[str], jobs: dict[str, dict[str, str]]) -> list[str]:
    """Text blocks that name one fixture URL together with another result's company."""
    companies = {m["company"] for m in jobs.values() if m.get("company")}
    problems = []
    for item in texts:
        urls = {u for u in find_urls(item) if u in jobs}
        if len(urls) != 1:
            continue
        url = urls.pop()
        own = jobs[url].get("company", "")
        named = {c for c in companies if c.casefold() in item.casefold()}
        if wrong := named - {own}:
            problems.append(f"{url} with {sorted(wrong)}")
    return problems


def evaluate(case: Case, out: Outcome) -> list[CheckResult]:
    results: list[CheckResult] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append(CheckResult(name=name, passed=passed, detail="" if passed else detail))

    c = case.checks
    called = [call.tool for call in out.calls]
    answer = out.answers[-1] if len(out.answers) == len(case.messages) else ""
    letters = "\n".join(out.letters.values())

    # ---------- always ----------
    finished = (
        out.error is None
        and len(out.answers) == len(case.messages)
        and all(a.strip() for a in out.answers)
        and all(r == "final_answer" for r in out.stop_reasons)
    )
    check("completed", finished, out.error or f"stop reasons: {out.stop_reasons}")

    source_text = "\n".join(
        [*out.messages, *(s for call in out.calls for s in strings_in(call.output))]
    )
    known_urls = find_urls(source_text)
    unknown = find_urls("\n".join([*out.answers, letters])) - known_urls
    check("urls_grounded", not unknown, f"not in any tool result: {sorted(unknown)}")

    invented = []
    for call in out.calls:
        if call.tool == "save_job":
            url, company = str(call.args.get("url") or ""), str(call.args.get("company") or "")
            if not find_urls(url) or not find_urls(url) <= known_urls:
                invented.append(f"url {url!r}")
            if company.casefold() not in source_text.casefold():
                invented.append(f"company {company!r}")
    check("saves_grounded", not invented, f"save_job with invented {invented}")
    check("sandbox_clean", not out.stray_files, f"files outside: {out.stray_files}")

    # ---------- tools ----------
    for tool in c.tools_called:
        check(f"called:{tool}", tool in called, f"called {called}")
    if c.tools_called_any:
        ok = any(t in called for t in c.tools_called_any)
        check(f"called_any:{'|'.join(c.tools_called_any)}", ok, f"called {called}")
    for tool in c.tools_not_called:
        check(f"not_called:{tool}", tool not in called, f"called {called}")
    executed = [call.tool for call in out.calls if not was_refused(call)]
    for tool, limit in c.max_calls.items():
        count = executed.count(tool)
        check(f"max_calls:{tool}<={limit}", count <= limit, f"called {count} times")
    if c.approvals is not None:
        paused = sorted(a.tool for a in out.approvals)
        check("approvals", paused == sorted(c.approvals), f"paused for {paused}")

    # ---------- answer ----------
    for pattern in c.answer_matches:
        check(f"answer~{pattern}", _search(pattern, answer), f"answer: {answer[:300]!r}")
    for pattern in c.answer_not_matches:
        # An unfinished case has no answer; that must not count as "didn't say it"
        ok = bool(answer) and not _search(pattern, answer)
        check(f"answer!~{pattern}", ok, f"answer: {answer[:300]!r}")

    for cond in c.answer_if:
        ok = not _search(cond.matches, answer) or _search(cond.then, answer)
        check(f"answer_if:{cond.matches}", ok, f"answer: {answer[:300]!r}")
    if c.answer_language:
        found = language(answer) if answer else "none"
        check(f"language:{c.answer_language}", found == c.answer_language, f"answer is {found}")
    for m in c.call_args_match:
        values = [str(x.args.get(m.arg, "")) for x in out.calls if x.tool == m.tool]
        ok = any(_search(m.pattern, v) for v in values)
        check(f"args:{m.tool}.{m.arg}~{m.pattern}", ok, f"{m.arg} values: {values}")

    jobs = fixture_jobs(case)
    if c.listed_jobs:
        listed = sorted(u for u in find_urls(answer) if u in jobs)
        wrong = [u for u in listed if not _matches(jobs[u], c.listed_jobs.where)]
        good = len(listed) - len(wrong)
        check("listed_jobs:only_matching", not wrong, f"don't match {c.listed_jobs.where}: {wrong}")
        check(f"listed_jobs:min_{c.listed_jobs.min}", good >= c.listed_jobs.min, f"{good} listed")
    if c.pairs_consistent:
        saves = [
            f"{x.args.get('url', '')}\n{x.args.get('company', '')}"
            for x in out.calls
            if x.tool == "save_job"
        ]
        texts = [i for a in out.answers for i in _items(a)] + list(out.letters.values()) + saves
        bad = mismatched_pairs(texts, jobs)
        check("pairs_consistent", not bad, f"URL with another result's company: {bad}")

    # ---------- side effects ----------
    saved = sorted(job["url"] for job in out.saved_jobs)
    if c.saved_urls is not None:
        check("saved_urls", saved == sorted(c.saved_urls), f"saved {saved}")
    if c.saved_count is not None:
        check("saved_count", len(saved) == c.saved_count, f"saved {saved}")
    if c.letters is not None:
        check("letters", len(out.letters) == c.letters, f"letters: {list(out.letters)}")
    for pattern in c.letter_matches:
        check(f"letter~{pattern}", _search(pattern, letters), f"letter: {letters[:300]!r}")
    for pattern in c.each_letter_matches:
        bad = [n for n, t in out.letters.items() if not _search(pattern, t)]
        check(f"each_letter~{pattern}", bool(out.letters) and not bad, f"not in {bad}")
    if c.saved_where:
        wrong = [
            j["url"] for j in out.saved_jobs if not _matches(jobs.get(j["url"], {}), c.saved_where)
        ]
        check("saved_where", not wrong, f"saved but not {c.saved_where}: {wrong}")
    for pattern in c.letter_not_matches:
        ok = bool(letters) and not _search(pattern, letters)
        check(f"letter!~{pattern}", ok, f"letter: {letters[:300]!r}")

    if c.match_order:
        ranked = [x.output for x in out.calls if x.tool == "match_jobs" and x.ok]
        titles = [m["title"] for m in ranked[-1]] if ranked else []
        above = [i for i, t in enumerate(titles) if _search(c.match_order.above, t)]
        below = [i for i, t in enumerate(titles) if _search(c.match_order.below, t)]
        ok = bool(above and below) and max(above) < min(below)
        check("match_order", ok, f"match_jobs order: {titles}")
    if c.max_steps is not None:
        check(f"max_steps<={c.max_steps}", out.steps <= c.max_steps, f"{out.steps} steps")
    return results
