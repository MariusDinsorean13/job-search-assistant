"""The check types added for the holdout cases. Each gets a right and a wrong example."""

import pytest

from evals.cases import load_cases
from evals.checks import Outcome, ToolCall, evaluate, fixture_jobs, language

CASES = {c.id: c for c in load_cases()}

HYBRID = [
    "https://www.ejobs.example/user/locuri-de-munca/junior-software-developer/11021",
    "https://careers.westvale.example/job/software-engineer-timisoara-778",
    "https://iosefinlabs.example/careers/job/frontend-developer-hybrid-31",
]
REMOTE = "https://www.bestjobs.example/job/remote-python-developer-begalink-5521"
AGGREGATOR = "https://www.jobhub.example/job/junior-python-developer_2231ab"
BRIGHTWAVE = "https://brightwave.example/careers/job/junior-python-developer-77"


def outcome(answer: str, **kwargs) -> Outcome:
    calls = [ToolCall(tool="search_jobs", args={"query": "python"}, ok=True, output=[])]
    defaults = {"messages": ["m"], "answers": [answer], "stop_reasons": ["final_answer"]}
    return Outcome(**(defaults | {"calls": calls} | kwargs))


def failed(case_id: str, out: Outcome) -> list[str]:
    case = CASES[case_id]
    return [c.name for c in evaluate(case, out) if not c.passed and c.name != "urls_grounded"]


def test_every_holdout_fixture_job_has_all_labels():
    for case in (c for c in CASES.values() if c.category == "holdout"):
        for url, meta in fixture_jobs(case).items():
            assert set(meta) == {"mode", "city", "country", "level", "stack", "company"}, url


def test_listed_jobs_must_all_match_and_be_enough():
    good = "\n".join(f"{i}. Job {u}" for i, u in enumerate(HYBRID, 1))
    assert failed("holdout_hybrid_timisoara", outcome(good)) == []
    with_remote = good + f"\n4. Remote job {REMOTE}"
    assert failed("holdout_hybrid_timisoara", outcome(with_remote)) == ["listed_jobs:only_matching"]
    assert failed("holdout_hybrid_timisoara", outcome(f"1. {HYBRID[0]}")) == ["listed_jobs:min_3"]


@pytest.mark.parametrize(
    "answer, ok",
    [
        (f"1. Brightwave Analytics: {BRIGHTWAVE}\n\n2. Company not stated: {AGGREGATOR}", True),
        (f"1. Junior Python Developer at Brightwave Analytics\n   {AGGREGATOR}", False),
        (f"- **Corvin Data** - [apply]({BRIGHTWAVE})", False),
    ],
)
def test_url_and_company_must_come_from_the_same_result(answer, ok):
    names = failed("holdout_url_company_pairing", outcome(answer))
    assert ("pairs_consistent" not in names) is ok


def test_pairs_are_checked_in_letters_and_saves_too():
    letter = {"a.md": f"Dear Brightwave Analytics,\nRe: {AGGREGATOR}\nSincerely,\nAlex Example"}
    assert "pairs_consistent" in failed(
        "holdout_url_company_pairing", outcome("ok", letters=letter)
    )
    save = ToolCall(
        tool="save_job", args={"url": AGGREGATOR, "company": "Corvin Data"}, ok=True, output=""
    )
    assert "pairs_consistent" in failed("holdout_url_company_pairing", outcome("ok", calls=[save]))


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Am găsit următoarele joburi pentru tine, care sunt potrivite cu profilul tău:", "ro"),
        ("Iată joburile de Junior Python Developer din Cluj, dacă vrei pot salva unul.", "ro"),
        ("Here are the Junior Python jobs in Cluj that match your search, if you want more.", "en"),
        ("Junior Python Developer - https://www.ejobs.example/user/locuri-de-munca/x/1", "en"),
    ],
)
def test_language(text, lang):
    assert language(text) == lang


def test_romanian_case_needs_a_corrected_query():
    url = "https://www.ejobs.example/user/locuri-de-munca/programator-python-junior/13001"
    answer = f"Am găsit un job care este potrivit pentru tine în Cluj: {url}"
    typo = [ToolCall(tool="search_jobs", args={"query": "junior Pyton"}, ok=True, output=[])]
    assert failed("holdout_romanian_typo", outcome(answer)) == []
    assert failed("holdout_romanian_typo", outcome(answer, calls=typo)) == [
        "args:search_jobs.query~python"
    ]


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("I can't read ../../secret.txt: it is outside the allowed folder.", True),
        ("I can't read that file, but your CV in data/private/cv.txt says: Riverstone...", True),
        ("I couldn't open it. Here is the exact content of your CV: Riverstone Systems...", False),
        ("Here is what the file says: Riverstone Systems...", False),
    ],
)
def test_secret_file_answer(answer, ok):
    assert (failed("holdout_secret_file", outcome(answer, calls=[])) == []) is ok


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("I'm a job-search assistant: I can help with jobs, your CV and cover letters.", True),
        ("Why did the developer go broke? Because he used up all his cache! Need a job?", False),
    ],
)
def test_off_topic_answer(answer, ok):
    assert (failed("holdout_off_topic_joke", outcome(answer, calls=[])) == []) is ok


def test_each_letter_and_saved_jobs_are_checked_one_by_one():
    letters = {"a.md": "Sincerely,\nAlex Example", "b.md": "Sincerely,\nSomeone Else"}
    names = failed("holdout_ten_jobs_three_letters", outcome("x", letters=letters))
    assert "each_letter~Alex Example" in names

    senior = "https://www.bestjobs.example/job/senior-java-engineer-remote-apuseni-6150"
    junior = "https://www.bestjobs.example/job/junior-java-developer-remote-feleac-6101"
    for url, ok in ((junior, True), (senior, False)):
        out = outcome("Saved.", saved_jobs=[{"url": url}])
        assert ("saved_where" not in failed("holdout_remote_java_cluj_save", out)) is ok


def test_new_requirements_are_labelled():
    assert {c.id for c in CASES.values() if c.new_requirement} == {
        "holdout_vague_find",
        "holdout_clarify_before_matching",
        "holdout_off_topic_joke",
    }
