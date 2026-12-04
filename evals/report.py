"""The results file (JSON, saved after every attempt) and its markdown summary."""

import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from evals.checks import Approval, CheckResult, Outcome


class Meta(BaseModel):
    started: str
    model: str
    git_commit: str
    fingerprint: str  # of cases and fixtures
    only: str | None
    repeat: int
    cases: int | None = None  # how many cases the run covers


class Result(BaseModel):
    case_id: str
    category: str
    attempt: int
    # pass/fail judge the agent. error = the Gemini API failed, timeout = no result within the
    # time budget: both leave nothing to judge. --resume retries errors, but keeps timeouts
    status: Literal["pass", "fail", "error", "timeout"]
    checks: list[CheckResult] = []
    steps: int = 0
    tool_calls: list[dict[str, Any]] = []
    approvals: list[Approval] = []
    tokens: dict[str, int] = {}
    latency_s: float = 0
    models: list[str] = []
    answers: list[str] = []
    # The full trace, so that a corrected check can be re-scored without new Gemini calls
    outcome: Outcome | None = None
    error: str | None = None


class Report(BaseModel):
    meta: Meta
    results: list[Result] = []

    def save(self, path: Path) -> None:
        """Write to a temporary file first, so an interrupted run never leaves half a file."""
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)
        path.with_suffix(".md").write_text(summary(self), encoding="utf-8")


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: always one of the measured values."""
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def _rate(results: list[Result]) -> str:
    passed = sum(r.status == "pass" for r in results)
    return f"{passed}/{len(results)} ({100 * passed / len(results):.0f}%)" if results else "-"


def _one_line(text: str, limit: int = 400) -> str:
    return " ".join(text.split())[:limit].replace("|", "\\|")


def _missing(report: Report) -> str | None:
    """A warning if the run was stopped early, worked out from the results themselves."""
    attempts = Counter(r.case_id for r in report.results)
    cases = report.meta.cases or len(attempts)
    planned = cases * report.meta.repeat
    if len(report.results) >= planned:
        return None
    fewer = [f"`{case}` ({n})" for case, n in attempts.items() if n < report.meta.repeat]
    text = f"**PARTIAL RUN: {len(report.results)} of {planned} planned attempts.**"
    if fewer:
        text += f" Cases with fewer than {report.meta.repeat} attempts: {', '.join(fewer)}."
    if cases > len(attempts):
        text += f" {cases - len(attempts)} case(s) never ran."
    return text


def _new_requirements() -> set[str]:
    from evals.cases import load_cases  # here, to keep this module importable on its own

    return {c.id for c in load_cases() if c.new_requirement}


NEW_REQUIREMENTS = _new_requirements()


def summary(report: Report) -> str:
    meta = report.meta
    judged = [r for r in report.results if r.status in ("pass", "fail")]
    timeouts = [r for r in report.results if r.status == "timeout"]
    errors = [r for r in report.results if r.status == "error"]
    lines = [
        f"# Eval {meta.started}",
        "",
        f"Model `{meta.model}`, commit `{meta.git_commit}`, cases `{meta.fingerprint}`, "
        f"{meta.repeat} attempt(s) per case" + (f", only `{meta.only}`" if meta.only else "") + ".",
        "",
        f"**Pass rate: {_rate(judged)}** of attempts. An attempt passes only if all its checks do.",
    ]
    if missing := _missing(report):
        lines += ["", missing]
    if errors:
        lines.append(f"{len(errors)} attempt(s) not judged because of Gemini API errors.")
    if timeouts:
        lines.append(f"{len(timeouts)} attempt(s) not judged because of a timeout.")
    not_judged: list[str] = []
    if errors or timeouts:
        not_judged += ["", "## Not judged", ""]
        not_judged += [
            f"- {r.case_id}, attempt {r.attempt}: {r.status}: {_one_line(r.error or '', 200)}"
            for r in errors + timeouts
        ]
    if not judged:
        return "\n".join(lines + not_judged) + "\n"

    lines += ["", "| Category | Passed |", "|---|---|"]
    for category in dict.fromkeys(r.category for r in judged):
        lines.append(f"| {category} | {_rate([r for r in judged if r.category == category])} |")

    tokens = [float(r.tokens.get("total_tokens", 0)) for r in judged]
    latency = [r.latency_s for r in judged]
    lines += [
        "",
        "| Per attempt | Average | p95 |",
        "|---|---|---|",
        f"| Tokens | {sum(tokens) / len(tokens):,.0f} | {percentile(tokens, 0.95):,.0f} |",
        f"| Latency (s) | {sum(latency) / len(latency):.1f} | {percentile(latency, 0.95):.1f} |",
        "",
        f"Total tokens: {sum(tokens):,.0f}. Latency excludes pacing and rate-limit waits.",
        "",
        "| Case | Category | Passed |",
        "|---|---|---|",
    ]
    by_case = {i: [r for r in judged if r.case_id == i] for i in {r.case_id: 0 for r in judged}}
    for case_id, results in by_case.items():
        label = " (new requirement)" if case_id in NEW_REQUIREMENTS else ""
        lines.append(f"| {case_id}{label} | {results[0].category} | {_rate(results)} |")

    lines += ["", "## Failures", ""]
    failed = {i: [r for r in rs if r.status == "fail"] for i, rs in by_case.items()}
    for case_id, results in failed.items():
        if not results:
            continue
        lines.append(f"### {case_id} ({len(results)} of {len(by_case[case_id])} attempts)")
        for r in results:
            lines += [
                f"- attempt {r.attempt}: `{c.name}`: {_one_line(c.detail)}"
                for c in r.checks
                if not c.passed
            ]
        lines.append("")
    if not any(failed.values()):
        lines.append("None.")
    lines += not_judged
    return "\n".join(lines).rstrip() + "\n"
