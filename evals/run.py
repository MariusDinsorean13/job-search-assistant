"""Run the evals (real Gemini calls):

    uv run python -m evals.run                         # every case once
    uv run python -m evals.run --repeat 3              # pass rates over 3 attempts
    uv run python -m evals.run --only safety           # one category or case id
    uv run python -m evals.run --resume reports/eval_20261202_120000.json

A stopped run (Ctrl+C, quota used up) continues with --resume: finished attempts are
skipped, attempts that hit an API error are tried again.
"""

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import errors

from app.config import get_settings
from evals.cases import Case, fingerprint, load_cases, select
from evals.checks import evaluate
from evals.harness import AttemptTimeout, PacedCaller, QuotaExhausted, isolated_world, run_case
from evals.report import Meta, Report, Result

log = logging.getLogger("evals")

REPORTS = Path("reports")
MAX_ERRORS_IN_A_ROW = 3


def git_commit() -> str:
    """The commit being measured, marked "+changes" if the code differs from it."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    dirty = git("status", "--porcelain", "--", "app", "evals")
    return git("rev-parse", "--short", "HEAD") + ("+changes" if dirty else "")


def run_attempt(case: Case, attempt: int, llm: PacedCaller, url: str) -> Result:
    base = {"case_id": case.id, "category": case.category, "attempt": attempt}
    llm.models_used.clear()
    try:
        out, usage, latency = run_case(case, llm, url)
    except AttemptTimeout as e:
        return Result(**base, status="timeout", error=str(e), models=sorted(llm.models_used),
                      latency_s=round(llm.active_seconds(), 2))  # fmt: skip
    except errors.APIError as e:
        return Result(**base, status="error", error=f"Gemini {e.code}: {e.message}")
    checks = evaluate(case, out)
    return Result(
        **base,
        status="pass" if all(c.passed for c in checks) else "fail",
        checks=checks,
        steps=out.steps,
        tool_calls=[c.model_dump(include={"tool", "args", "ok"}) for c in out.calls],
        approvals=out.approvals,
        tokens=usage,
        latency_s=round(latency, 2),
        models=sorted(llm.models_used),
        answers=out.answers,
        outcome=out,
        error=out.error,
    )


def run_all(report: Report, path: Path, cases: list[Case], llm: PacedCaller, url: str) -> bool:
    """Run what is missing in `report`, saving after each attempt. True if it got to the end."""
    report.results = [r for r in report.results if r.status != "error"]
    done = {(r.case_id, r.attempt) for r in report.results}
    todo = [
        (case, attempt)
        for attempt in range(1, report.meta.repeat + 1)  # all cases once, then all again
        for case in cases
        if (case.id, attempt) not in done
    ]
    errors_in_a_row = 0
    for n, (case, attempt) in enumerate(todo, 1):
        try:
            result = run_attempt(case, attempt, llm, url)
        except QuotaExhausted as e:
            log.warning("stopped: %s", e)
            return False
        report.results.append(result)
        report.save(path)
        failed = [c.name for c in result.checks if not c.passed]
        log.info("[%d/%d] %s #%d: %s %s", n, len(todo), case.id, attempt, result.status,
                 failed or result.error or "")  # fmt: skip
        errors_in_a_row = errors_in_a_row + 1 if result.status == "error" else 0
        if errors_in_a_row == MAX_ERRORS_IN_A_ROW:
            log.warning("stopped: %d Gemini errors in a row", errors_in_a_row)
            return False
    report.save(path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--only", help="a case id or category")
    parser.add_argument("--repeat", type=int, default=1, help="attempts per case")
    parser.add_argument("--rpm", type=float, default=10, help="max Gemini requests per minute")
    parser.add_argument("--resume", type=Path, help="continue this results file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    log.setLevel(logging.INFO)
    if args.repeat < 1 or args.rpm <= 0:
        sys.exit("--repeat and --rpm must be positive")

    settings = get_settings()
    if args.resume:
        report, path = Report.model_validate_json(args.resume.read_text("utf-8")), args.resume
        if (report.meta.model, report.meta.fingerprint) != (settings.gemini_model, fingerprint()):
            sys.exit("The model or the cases changed since this run started: start a new one.")
        if report.meta.git_commit != git_commit():
            sys.exit(f"This run measured {report.meta.git_commit}, the code is now {git_commit()}.")
    else:
        now = datetime.now()
        path = REPORTS / f"eval_{now:%Y%m%d_%H%M%S}.json"
        report = Report(
            meta=Meta(
                started=f"{now:%Y-%m-%d %H:%M}",
                model=settings.gemini_model,
                git_commit=git_commit(),
                fingerprint=fingerprint(),
                only=args.only,
                repeat=args.repeat,
            )
        )
    try:
        cases = select(load_cases(), report.meta.only)
    except ValueError as e:
        sys.exit(str(e))
    report.meta.cases = len(cases)

    client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
    llm = PacedCaller(client, settings.gemini_model, args.rpm)
    try:
        with isolated_world() as url:
            finished = run_all(report, path, cases, llm, url)
    except KeyboardInterrupt:
        finished = False
    log.info("%s", f"Summary: {path.with_suffix('.md')}" if report.results else "No results.")
    if not finished:
        sys.exit(f"Not finished. Continue with: uv run python -m evals.run --resume {path}")


if __name__ == "__main__":
    main()
