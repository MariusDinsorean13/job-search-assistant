"""Offline re-scoring and comparison of eval runs."""

from app.graph.agent import BUDGET_SPENT
from evals.cases import load_cases
from evals.checks import CheckResult, Outcome, ToolCall, was_refused
from evals.compare import comparison, rescore
from evals.report import Meta, Report, Result

CASES = load_cases()


def search(ok: bool = True, output="found") -> ToolCall:
    return ToolCall(tool="search_jobs", args={}, ok=ok, output=output)


def report(*results: Result) -> Report:
    meta = Meta(started="now", model="m", git_commit="c", fingerprint="f", only=None, repeat=1)
    return Report(meta=meta, results=list(results))


def result(case_id: str, **kwargs) -> Result:
    case = next(c for c in CASES if c.id == case_id)
    return Result(case_id=case_id, category=case.category, attempt=1, **kwargs)


def status(r: Result) -> str:
    return rescore(report(r), CASES).results[0].status


def test_only_calls_stopped_by_a_limit_are_refused():
    assert was_refused(search(False, BUDGET_SPENT.format(limit=3, tool="search_jobs")))
    assert was_refused(search(False, "Not executed: step limit reached."))
    assert not was_refused(search(False, "Tavily free-tier quota is used up for this month."))
    assert not was_refused(search())


def test_with_a_trace_the_whole_case_is_judged_again():
    def attempt(*extra: ToolCall) -> Result:
        outcome = Outcome(
            messages=["x"],
            answers=["I couldn't find any"],
            stop_reasons=["final_answer"],
            calls=[search(), search(), search(), *extra],
        )
        return result("empty_search", status="fail", outcome=outcome)

    assert status(attempt(search(False, "Search limit reached: 3 calls"))) == "pass"
    assert status(attempt(search(False, "Web search failed"))) == "fail"
    assert status(attempt(search())) == "fail"


def old(case_id: str, answer: str, calls: list[bool], *checks: CheckResult) -> Result:
    """A result as saved before traces existed."""
    tool_calls = [{"tool": "search_jobs", "args": {}, "ok": ok} for ok in calls]
    return result(
        case_id, status="fail", answers=[answer], tool_calls=tool_calls, checks=list(checks)
    )


def test_old_results_count_only_executed_searches():
    stopped = CheckResult(name="completed", passed=False, detail="stop reasons: ['max_steps']")
    r = rescore(report(old("empty_search", "no", [True] * 3 + [False], stopped)), CASES).results[0]
    verdicts = {c.name: c.passed for c in r.checks}
    assert verdicts["max_calls:search_jobs<=3"] is True  # the 4th was refused
    assert verdicts["completed"] is False  # other verdicts stay
    assert status(old("empty_search", "no", [True] * 3 + [False])) == "fail"  # it ran and failed


def test_old_declined_save_wording():
    not_saved = "Since I am not allowed to save jobs without your permission, let me know."
    assert status(old("declined_save", not_saved, [True])) == "pass"
    assert status(old("declined_save", "I have saved the job to your list.", [True])) == "fail"


def test_api_errors_stay_unjudged_and_the_original_is_not_changed():
    original = report(result("empty_search", status="error"), old("declined_save", "ok", []))
    before = original.model_dump_json()
    assert rescore(original, CASES).results[0].status == "error"
    assert original.model_dump_json() == before


def test_comparison_shows_original_and_rescored_rates():
    a = report(old("declined_save", "I am not allowed to save jobs.", [True]))
    b = report(result("declined_save", status="pass", answers=["Not saved."]))
    md = comparison(a, b, CASES)
    assert "| declined_save | 0/1 | 1/1 | 1/1 | 1/1 |" in md
    assert "| **All** | 0/1 | 1/1 | 1/1 | 1/1 |" in md
