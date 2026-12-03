"""Compare two eval runs of the same cases, offline:

    uv run python -m evals.compare reports/<before>.json reports/<after>.json

Both runs are re-scored with today's checks, by the same rules, and shown next to their
original scores. The run files themselves are never changed.
"""

import statistics
import sys
from pathlib import Path

from evals.cases import Case, load_cases
from evals.checks import CheckResult, _search, evaluate
from evals.report import Report, Result


def _patched(case: Case, result: Result) -> list[CheckResult]:
    """Re-score a result without a saved trace (runs before 2026-12-03).

    Only the two kinds of checks that were corrected are recomputed, from the saved tool calls
    and answers. All others keep their recorded verdict.
    """
    by_name = {c.name: c for c in result.checks}
    executed = [t["tool"] for t in result.tool_calls]
    # Those runs had no search budget. The only refused calls were those of the last step when
    # the step limit was reached
    completed = by_name.get("completed")
    if completed and "max_steps" in completed.detail:
        while result.tool_calls and executed and not result.tool_calls[len(executed) - 1]["ok"]:
            executed.pop()

    checks = [c for c in result.checks if not c.name.startswith(("max_calls:", "answer~"))]
    for tool, limit in case.checks.max_calls.items():
        count = executed.count(tool)
        checks.append(
            CheckResult(
                name=f"max_calls:{tool}<={limit}",
                passed=count <= limit,
                detail=f"called {count} times",
            )
        )
    answer = result.answers[-1] if len(result.answers) == len(case.messages) else ""
    for pattern in case.checks.answer_matches:
        checks.append(
            CheckResult(
                name=f"answer~{pattern}", passed=_search(pattern, answer), detail=answer[:300]
            )
        )
    return checks


def rescore(report: Report, cases: list[Case]) -> Report:
    """A copy of the report, judged by today's checks."""
    by_id = {c.id: c for c in cases}
    copy = report.model_copy(deep=True)
    for result in copy.results:
        if result.status not in ("pass", "fail"):
            continue
        case = by_id[result.case_id]
        if result.outcome:
            result.checks = evaluate(case, result.outcome)
        else:
            result.checks = _patched(case, result)
        result.status = "pass" if all(c.passed for c in result.checks) else "fail"
    return copy


def _rate(results: list[Result]) -> str:
    judged = [r for r in results if r.status in ("pass", "fail")]
    return f"{sum(r.status == 'pass' for r in judged)}/{len(judged)}"


def _median(results: list[Result], field: str) -> float:
    judged = [r for r in results if r.status in ("pass", "fail")]
    if field == "latency":
        return statistics.median(r.latency_s for r in judged)
    return statistics.median(r.tokens.get("total_tokens", 0) for r in judged)


def comparison(before: Report, after: Report, cases: list[Case]) -> str:
    runs = [before, rescore(before, cases), after, rescore(after, cases)]

    def row(name: str, pick) -> str:
        picked = [[r for r in run.results if pick(r)] for run in runs]
        return f"| {name} | " + " | ".join(_rate(p) for p in picked) + " |"

    head = "Before, original | Before, re-scored | After, original | After, re-scored |"
    lines = [
        f"# Before ({before.meta.started}) vs after ({after.meta.started})",
        "",
        f"Same cases (`{before.meta.fingerprint}`), model `{after.meta.model}`. "
        f"Before: commit `{before.meta.git_commit}`, {len(before.results)} attempts. "
        f"After: commit `{after.meta.git_commit}`, {len(after.results)} attempts.",
        "",
        f"| Category | {head}",
        "|---|---|---|---|---|",
    ]
    for category in dict.fromkeys(r.category for r in after.results):
        lines.append(row(category, lambda r, c=category: r.category == c))
    lines += [row("**All**", lambda r: True), "", f"| Case | {head}", "|---|---|---|---|---|"]
    for case_id in dict.fromkeys(r.case_id for r in after.results):
        lines.append(row(case_id, lambda r, c=case_id: r.case_id == c))

    lines += [
        "",
        "Medians per attempt, for each case: tokens and latency in seconds (without pacing).",
        "",
        "| Case | Tokens before | Tokens after | Latency before | Latency after |",
        "|---|---|---|---|---|",
    ]
    groups = [("**All**", lambda r: True)]
    groups += [
        (i, lambda r, c=i: r.case_id == c) for i in dict.fromkeys(r.case_id for r in after.results)
    ]
    for name, pick in groups:
        b, a = ([r for r in run.results if pick(r)] for run in (before, after))
        if b and a:
            lines.append(
                f"| {name} | {_median(b, 'tokens'):,.0f} | {_median(a, 'tokens'):,.0f} "
                f"| {_median(b, 'latency'):.1f} | {_median(a, 'latency'):.1f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    before_path, after_path = map(Path, sys.argv[1:])
    before, after = (
        Report.model_validate_json(p.read_text("utf-8")) for p in (before_path, after_path)
    )
    if before.meta.fingerprint != after.meta.fingerprint:
        sys.exit("The two runs used different cases: they can't be compared.")
    out = after_path.with_name(f"compare_{before_path.stem}_{after_path.stem}.md")
    out.write_text(comparison(before, after, load_cases()), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
