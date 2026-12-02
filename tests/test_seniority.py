"""The seniority heuristic, and how match_jobs uses it."""

import pytest
import yaml

from app.config import get_settings
from app.rag.index_cv import index_cv
from app.rag.seniority import parse_seniority, parse_years
from app.tools.cv_match import MatchJobsArgs, match_jobs
from app.tools.db import SaveJobArgs, init_db, save_job
from evals.cases import FIXTURES


@pytest.mark.parametrize(
    "title, level",
    [
        ("Senior DevOps Engineer", "senior"),
        ("Sr. Python Developer", "senior"),
        ("Lead Backend Developer", "senior"),
        ("Principal Engineer", "senior"),
        ("Staff Software Engineer", "senior"),
        ("Junior Python Developer", "junior"),
        ("Backend Developer (Entry Level)", "junior"),
        ("Programator Python începător", "junior"),
        ("Junior/Senior Java Developer", "junior"),
        ("Python Developer", "not stated"),
        ("Kitchen Staff", "not stated"),
        ("Lead Generation Specialist", "not stated"),
        ("Internal Tools Developer", "not stated"),  # "intern" must be a whole word
    ],
)
def test_level_from_title(title, level):
    assert parse_seniority(title, None).level == level


@pytest.mark.parametrize(
    "text, years",
    [
        ("8+ years of professional Python", 8),
        ("8 years of experience required", 8),
        ("Experience: 0–2 years", 0),
        ("3-5 years with Django", 3),
        ("2 to 4 years of experience", 2),
        ("At least 3 years in backend development", 3),
        ("2+ years of Python, 5+ years in total", 5),
        ("Minim 2 ani în domeniu", 2),
        ("3 ani de experiență", 3),
        ("cel puțin 4 ani", 4),
        ("A company with 20+ years in business", None),
        ("10+ years on the market", None),
        ("You must be at least 18 years old", None),
        ("A 2 years contract", None),
        ("Founded 5 years ago. Experience with SQL is a plus", None),
        ("$60-80 per hour, Python 3", None),
        ("", None),
    ],
)
def test_years_from_text(text, years):
    assert parse_years(text) == years


@pytest.mark.parametrize(
    "title, text, effective",
    [
        ("Senior Developer", "", 5),
        ("Senior Developer", "8+ years", 8),
        ("Senior Developer", "2+ years", 5),
        ("Developer", "4+ years", 4),
        ("Junior Developer", "0-2 years", 0),
        ("Junior Developer", "7+ years of Agile delivery", 0),
        ("Developer", "", 0),
    ],
)
def test_effective_years(title, text, effective):
    assert parse_seniority(title, text).effective_years == effective


# ---------- in the database and in match_jobs ----------


def add(conn, *keys: str) -> None:
    seeds = yaml.safe_load((FIXTURES / "jobs.yaml").read_text(encoding="utf-8"))
    for key in keys:
        save_job(SaveJobArgs(**seeds[key]), conn)


@pytest.fixture
def cv(conn):
    index_cv((FIXTURES / "cv.txt").read_text(encoding="utf-8"), conn)
    return conn


def test_save_job_stores_seniority(cv):
    add(cv, "senior_devops", "heyst", "cook")
    rows = cv.execute("SELECT seniority, years_required FROM jobs ORDER BY id").fetchall()
    assert rows == [("senior", 8), ("junior", 0), ("not stated", None)]


def test_roles_needing_much_more_experience_come_last(cv):
    add(cv, "senior_python", "senior_devops", "tealhq", "heyst")
    matches = match_jobs(MatchJobsArgs(), cv)
    assert [m.too_senior for m in matches] == [False, False, True, True]
    assert {m.company for m in matches[:2]} == {"TealHQ", "Heyst"}


def test_a_suitable_job_is_not_cut_off_by_better_matching_senior_ones(cv):
    for i in range(3):
        senior = SaveJobArgs(
            title="Senior Python Engineer",
            url=f"https://a/{i}",
            description="Python Flask PostgreSQL SQL Git REST API",
        )
        save_job(senior, cv)
    add(cv, "tealhq")
    [first] = match_jobs(MatchJobsArgs(limit=1), cv)
    assert first.company == "TealHQ"


def test_experienced_users_are_not_kept_from_senior_roles(cv, monkeypatch):
    monkeypatch.setattr(get_settings(), "cv_years_experience", 7)
    add(cv, "senior_python", "senior_devops")
    assert not any(m.too_senior for m in match_jobs(MatchJobsArgs(), cv))


def test_jobs_saved_before_this_feature_are_parsed_on_first_use(cv):
    cv.execute("INSERT INTO jobs (title, url) VALUES ('Senior Cook', 'https://a/old')")
    init_db(cv)  # the migration must not lose or break old rows
    [match] = match_jobs(MatchJobsArgs(), cv)
    assert (match.seniority, match.too_senior) == ("senior", True)
