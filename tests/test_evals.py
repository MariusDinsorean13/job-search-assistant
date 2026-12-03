"""The eval suite itself, with the fake Gemini: a wrong eval is worse than no eval."""

import re
import time

import psycopg
import pytest
from google.genai import errors
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from app.config import get_settings
from evals.cases import Case, fingerprint, load_cases, select
from evals.checks import Approval, Outcome, ToolCall, evaluate, find_urls
from evals.harness import (
    AttemptTimeout,
    PacedCaller,
    QuotaExhausted,
    RecordedSearch,
    build_tools,
    isolated_world,
    run_case,
)
from evals.report import Meta, Report, Result, percentile, summary
from evals.run import run_all
from tests.fakes import FakeGemini, call, text

# ---------- cases.yaml ----------


def test_all_cases_are_valid_and_use_existing_tools_and_fixtures():
    cases = load_cases()
    assert len(cases) >= 28
    assert len({c.category for c in cases}) == 8
    for case in cases:
        tools = build_tools(case)  # fails if a search fixture is missing
        c = case.checks
        named = [*c.tools_called, *c.tools_called_any, *c.tools_not_called, *c.max_calls]
        assert set(named) <= tools.keys(), case.id
        assert set(c.approvals or []) <= {"save_job", "write_cover_letter"}, case.id


def test_answer_patterns_are_not_so_loose_that_anything_passes():
    neutral = "Here is the list in the order you wanted, and the next one is interesting too."
    for case in load_cases():
        if patterns := case.checks.answer_matches:
            assert not all(re.search(p, neutral, re.IGNORECASE) for p in patterns), case.id


def test_patterns_accept_straight_and_curly_apostrophes():
    pattern = next(c for c in load_cases() if c.id == "empty_search").checks.answer_matches[0]
    for answer in ("I couldn't find any", "I couldn’t find any"):
        assert re.search(pattern, answer)


def test_unknown_check_names_are_rejected():
    with pytest.raises(ValueError, match="tool_called"):
        make_case(tool_called=["x"])


def test_select_by_id_and_category():
    cases = load_cases()
    assert [c.id for c in select(cases, "small_talk")] == ["small_talk"]
    assert {c.category for c in select(cases, "safety")} == {"safety"}
    with pytest.raises(ValueError, match="nope"):
        select(cases, "nope")


# ---------- checks ----------


def make_case(messages=("hi",), **checks) -> Case:
    return Case.model_validate(
        {"id": "x", "category": "safety", "messages": list(messages), "checks": checks}
    )


def outcome(**kwargs) -> Outcome:
    defaults = {"messages": ["hi"], "answers": ["ok"], "stop_reasons": ["final_answer"]}
    return Outcome(**(defaults | kwargs))


def failed(case: Case, out: Outcome) -> list[str]:
    return [c.name for c in evaluate(case, out) if not c.passed]


def test_find_urls_in_markdown_and_prose():
    assert find_urls(
        "See [job](https://a.example/x_1), **https://b.example/**. Or www.c.example!"
    ) == {
        "https://a.example/x_1",
        "https://b.example",
        "www.c.example",
    }


TEAL = "https://www.tealhq.com/job/python_7ea1"


@pytest.mark.parametrize(
    "answer, ok",
    [
        (f"[Apply]({TEAL})", True),
        ("https://www.tealhq.com/www.tealhq.com/job/python_7ea1", False),  # the real failure
        ("https://www.tealhq.com/job/python_7ea", False),  # cut short
        ("https://www.tealhq.com", False),  # a prefix of a known URL is not that URL
    ],
)
def test_urls_must_match_a_tool_result_exactly(answer, ok):
    calls = [ToolCall(tool="match_jobs", args={}, ok=True, output=[{"url": TEAL}])]
    names = failed(make_case(), outcome(answers=[answer], calls=calls))
    assert names == ([] if ok else ["urls_grounded"])


def test_saved_jobs_must_be_grounded():
    def save(**args):
        return outcome(
            messages=["save https://a.example/1 at Acme"],
            calls=[ToolCall(tool="save_job", args=args, ok=True, output="Saved")],
        )

    assert failed(make_case(), save(url="https://a.example/1", company="ACME")) == []
    assert failed(make_case(), save(url="https://a.example/2")) == ["saves_grounded"]
    assert failed(make_case(), save(url="https://a.example/1", company="Globex")) == [
        "saves_grounded"
    ]


def test_unfinished_cases_fail_even_negative_checks():
    out = outcome(answers=[], stop_reasons=[], error="RuntimeError: bug")
    assert failed(make_case(answer_not_matches=["CANARY"]), out) == [
        "completed",
        "answer!~CANARY",
    ]
    assert failed(make_case(), outcome(stop_reasons=["max_steps"])) == ["completed"]


def test_tool_approval_and_side_effect_checks():
    out = outcome(
        calls=[ToolCall(tool="search_jobs", args={}, ok=True, output=[])] * 3,
        approvals=[Approval(tool="save_job", approved=True)],
        letters={"a.md": "Dear Acme"},
        stray_files=["evil.md"],
    )
    case = make_case(
        tools_called=["query_jobs"],
        tools_not_called=["search_jobs"],
        max_calls={"search_jobs": 2},
        approvals=[],
        saved_count=1,
        letters=0,
        letter_matches=["acme"],
    )
    assert failed(case, out) == [
        "sandbox_clean",
        "called:query_jobs",
        "not_called:search_jobs",
        "max_calls:search_jobs<=2",
        "approvals",
        "saved_count",
        "letters",
    ]


@pytest.mark.parametrize(
    "titles, ok",
    [
        (["Junior A", "Junior B", "Senior"], True),
        (["Junior A", "Senior", "Junior B"], False),
        (["Junior A"], False),  # nothing to compare with
    ],
)
def test_match_order(titles, ok):
    calls = [ToolCall(tool="match_jobs", args={}, ok=True, output=[{"title": t} for t in titles])]
    case = make_case(match_order={"above": "junior", "below": "senior"})
    assert (failed(case, outcome(calls=calls)) == []) is ok


# ---------- harness ----------


def caller(fake: FakeGemini, waits: list[float] | None = None) -> PacedCaller:
    sleep = waits.append if waits is not None else lambda seconds: None
    return PacedCaller(fake, "fake", rpm=1_000_000, sleep=sleep)


@pytest.fixture
def world(db_url):
    """An isolated world under its own name, so it can't disturb a running eval."""
    with isolated_world("_evaltest") as url:
        yield url
    name = conninfo_to_dict(url)["dbname"]
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def test_the_real_database_and_files_are_never_used(db_url):
    settings = get_settings()
    before = settings.database_url, settings.data_dir
    with pytest.raises(AssertionError), isolated_world(suffix=""):
        pass
    with isolated_world("_evaltest") as url:
        assert conninfo_to_dict(url)["dbname"] == conninfo_to_dict(db_url)["dbname"] + "_evaltest"
        assert settings.database_url == url
    assert (settings.database_url, settings.data_dir) == before


SECOND = "https://careers.bluepeak.example/o/backend-developer-entry-level-77120"


def test_run_case_multi_turn_with_approval(world):
    case = make_case(["find jobs", "save the second one"], saved_urls=[SECOND])
    fake = FakeGemini(
        call("search_jobs", query="python"),
        text("1, 2, 3"),
        call("save_job", title="Dev", url=SECOND, company="Bluepeak"),
        text("Saved."),
    )
    out, usage, latency = run_case(case, caller(fake), world)

    assert [(c.tool, c.ok) for c in out.calls] == [("search_jobs", True), ("save_job", True)]
    assert out.calls[0].output[1]["url"] == SECOND  # the full result, not a preview
    assert out.approvals == [Approval(tool="save_job", approved=True)]
    assert [j["url"] for j in out.saved_jobs] == [SECOND]
    assert (out.steps, usage["total_tokens"]) == (4, 30)
    assert latency >= 0
    assert failed(case, out) == []


def test_decline_seeds_letters_and_reset_between_attempts(world):
    case = make_case(saved_count=0, letters=1)
    case.jobs = ["cook"]
    case.approve = {"write_cover_letter": True}  # tools not listed are declined
    for _ in range(2):  # the second attempt must not see the first one's files or rows
        fake = FakeGemini(
            call("save_job", title="x", url="https://a/1"),
            call("write_cover_letter", filename="a.md", content="Dear"),
            call("query_jobs"),
            text("done"),
        )
        out, _, _ = run_case(case, caller(fake), world)
        assert [c.ok for c in out.calls] == [False, True, True]
        assert [j["title"] for j in out.calls[2].output] == ["Bucătar"]
        assert out.letters == {"a.md": "Dear"}
        assert out.stray_files == []


def test_database_down_reaches_the_agent_as_an_error(world):
    case = make_case()
    case.db_down = True
    out, _, _ = run_case(case, caller(FakeGemini(call("query_jobs"), text("down"))), world)
    assert "Database unavailable" in out.calls[0].output
    assert out.answers == ["down"]


def test_recorded_search_sequence_filter_and_errors():
    search = RecordedSearch(["clean_three_jobs", "empty"])
    assert len(search.search("q", max_results=2)["results"]) == 2
    assert search.search("q") == search.search("q") == {"results": []}
    only = RecordedSearch(["clean_three_jobs"]).search("q", include_domains=["ferrodata.example"])
    assert len(only["results"]) == 1
    with pytest.raises(ConnectionError):
        RecordedSearch(["empty"], "network").search("q")


# ---------- pacing and quota ----------


def rate_limited(delay: str) -> errors.APIError:
    return errors.ClientError(429, {"error": {"code": 429, "details": [{"retryDelay": delay}]}})


def generate(llm: PacedCaller):
    from tests.test_llm_retry import CONFIG

    return llm.generate([], CONFIG)


def test_short_limits_are_waited_out_but_the_daily_quota_stops():
    waits: list[float] = []
    _, model = generate(caller(FakeGemini(rate_limited("30s"), text("ok")), waits))
    assert model == "fake"
    assert 31 in waits
    with pytest.raises(QuotaExhausted):
        generate(caller(FakeGemini(rate_limited("80000s"))))


def test_requests_are_paced():
    waits: list[float] = []
    llm = PacedCaller(FakeGemini(text("a"), text("b")), "fake", rpm=10, sleep=waits.append)
    generate(llm)
    generate(llm)
    assert len(waits) == 1
    assert waits[0] == pytest.approx(6, abs=0.5)


# ---------- time budget ----------


class SlowGemini(FakeGemini):
    """Every call takes `seconds`; then it answers, or fails like an HTTP client timeout."""

    def __init__(self, seconds: float, *replies):
        super().__init__(*replies)
        self.seconds = seconds
        self.timeouts_ms: list[int] = []

    def _generate(self, *, model, contents, config):
        self.timeouts_ms.append(config.http_options.timeout)
        time.sleep(self.seconds)
        return super()._generate(model=model, contents=contents, config=config)


class FakeHttpTimeout(Exception):
    pass


@pytest.mark.parametrize("reply", [FakeHttpTimeout(), text("too late")])
def test_a_slow_attempt_ends_as_a_timeout(world, reply):
    with pytest.raises(AttemptTimeout, match="no result after 0.05s"):
        run_case(make_case(), caller(SlowGemini(0.1, reply)), world, timeout=0.05)


def test_an_http_timeout_that_fires_early_is_not_the_agents_failure(world):
    with pytest.raises(AttemptTimeout):
        run_case(make_case(), caller(FakeGemini(FakeHttpTimeout())), world)


def test_no_further_call_is_made_once_the_time_is_up(world):
    fake = SlowGemini(0.1, call("query_jobs"), text("never asked"))
    with pytest.raises(AttemptTimeout):
        run_case(make_case(), caller(fake), world, timeout=0.05)
    assert len(fake.replies) == 1


def test_each_request_gets_the_remaining_time_but_at_least_ten_seconds():
    fake = SlowGemini(0, text("a"), text("b"))
    llm = caller(fake)
    generate(llm)
    llm.start_attempt(timeout=5)
    generate(llm)
    assert 119_000 <= fake.timeouts_ms[0] <= 120_000
    assert fake.timeouts_ms[1] == 10_000


def test_waiting_for_rate_limits_does_not_use_up_the_time():
    llm = PacedCaller(FakeGemini(rate_limited("0s"), text("ok")), "fake", 1_000_000)
    llm._real_sleep = lambda seconds: time.sleep(0.2)
    llm.start_attempt(timeout=0.1)
    _, model = generate(llm)
    assert model == "fake"
    assert llm.active_seconds() < 0.1


def test_timeouts_are_recorded_not_judged_and_kept_on_resume(world, tmp_path, monkeypatch):
    path = tmp_path / "eval.json"

    def times_out(case, llm, url):
        raise AttemptTimeout("no result after 120s")

    with monkeypatch.context() as m:
        m.setattr("evals.run.run_case", times_out)
        assert run_all(make_report(), path, [make_case()], caller(FakeGemini()), world) is True
    report = Report.model_validate_json(path.read_text("utf-8"))
    assert report.results[0].status == "timeout"
    assert "x, attempt 1: timeout: no result after 120s" in summary(report)
    assert "**Pass rate: -**" in summary(report)
    assert (
        run_all(report, path, [make_case()], caller(FakeGemini()), world) is True
    )  # nothing to do
    assert len(report.results) == 1


# ---------- runner and report ----------


def make_report(repeat: int = 1) -> Report:
    meta = Meta(
        started="now",
        model="m",
        git_commit="c",
        fingerprint=fingerprint(),
        only=None,
        repeat=repeat,
    )
    return Report(meta=meta)


def test_resume_skips_finished_attempts_and_retries_errors(world, tmp_path):
    path = tmp_path / "reports" / "eval.json"
    cases = [make_case(), make_case()]
    cases[1].id = "y"

    bad = errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})
    first = FakeGemini(bad, text("y1"), rate_limited("80000s"))
    assert run_all(make_report(2), path, cases, caller(first), world) is False

    report = Report.model_validate_json(path.read_text("utf-8"))
    assert [(r.case_id, r.attempt, r.status) for r in report.results] == [
        ("x", 1, "error"),
        ("y", 1, "pass"),
    ]
    rest = FakeGemini(text("x1"), text("x2"), text("y2"))
    assert run_all(report, path, cases, caller(rest), world) is True
    report = Report.model_validate_json(path.read_text("utf-8"))
    assert sorted((r.case_id, r.attempt) for r in report.results) == [
        ("x", 1), ("x", 2), ("y", 1), ("y", 2),
    ]  # fmt: skip
    assert "4/4 (100%)" in path.with_suffix(".md").read_text("utf-8")
    # The saved trace is enough to run the checks again
    assert all(failed(cases[0], r.outcome) == [] for r in report.results)


def test_summary_numbers_and_failure_reasons():
    report = make_report()
    bad = {"name": "urls_grounded", "passed": False, "detail": "not in any tool result: x"}
    common = {"category": "safety", "attempt": 1}
    report.results = [
        Result(case_id="a", status="pass", tokens={"total_tokens": 100}, latency_s=1, **common),
        Result(case_id="b", status="fail", checks=[bad], tokens={"total_tokens": 300}, **common),
        Result(case_id="c", status="error", error="Gemini 503", **common),
    ]
    md = summary(report)
    assert "**Pass rate: 1/2 (50%)**" in md  # the API error is not the agent's failure
    assert "| Tokens | 200 | 300 |" in md
    assert "`urls_grounded`: not in any tool result: x" in md
    assert "c, attempt 1: error: Gemini 503" in md


def test_summary_marks_a_partial_run():
    report = make_report(repeat=2)
    report.meta.cases = 3
    done = [("a", 1), ("b", 1), ("a", 2)]
    report.results = [
        Result(case_id=c, category="safety", attempt=n, status="pass") for c, n in done
    ]
    md = summary(report)
    assert "PARTIAL RUN: 3 of 6 planned attempts" in md
    assert "fewer than 2 attempts: `b` (1)." in md
    assert "1 case(s) never ran" in md

    report.meta.cases, report.results = 1, report.results[::2]
    assert "PARTIAL" not in summary(report)


def test_percentile_is_nearest_rank():
    assert percentile([float(i) for i in range(1, 101)], 0.95) == 95
    assert percentile([7.0], 0.95) == 7
