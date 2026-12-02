"""Integration tests against the real Postgres from docker-compose.

Each test runs in its own throwaway schema, so your real `jobs` table is untouched.
The fixtures are in conftest.py. If Postgres isn't running, these tests are skipped
(start it with `docker compose up -d`).
"""

from app.tools.db import QueryJobsArgs, SaveJobArgs, query_jobs, save_job


def job(**overrides) -> SaveJobArgs:
    data = dict(
        title="Junior Python Developer",
        company="Acme",
        location="Bucharest",
        url="https://example.com/jobs/1",
        description="FastAPI, Postgres",
    )
    return SaveJobArgs(**(data | overrides))


def test_save_and_query(conn):
    assert "Saved job" in save_job(job(), conn)
    results = query_jobs(QueryJobsArgs(keyword="python"), conn)
    assert len(results) == 1
    assert results[0].company == "Acme"
    assert results[0].status == "new"


def test_duplicate_url_is_not_saved_twice(conn):
    save_job(job(), conn)
    assert "Already saved" in save_job(job(title="Different title"), conn)
    assert len(query_jobs(QueryJobsArgs(), conn)) == 1


def test_filters_combine(conn):
    save_job(job(url="https://a/1", location="Remote", status="applied"), conn)
    save_job(job(url="https://a/2", location="Remote"), conn)
    save_job(job(url="https://a/3", location="Cluj"), conn)
    assert len(query_jobs(QueryJobsArgs(location="remote"), conn)) == 2
    assert len(query_jobs(QueryJobsArgs(location="remote", status="applied"), conn)) == 1


def test_injection_attempt_is_treated_as_plain_text(conn):
    save_job(job(), conn)
    evil = "x' OR '1'='1"
    assert query_jobs(QueryJobsArgs(keyword=evil), conn) == []
    save_job(job(url="https://a/evil", title="'); DROP TABLE jobs; --"), conn)
    assert len(query_jobs(QueryJobsArgs(), conn)) == 2  # table still exists


def test_like_wildcards_are_escaped(conn):
    save_job(job(), conn)
    assert query_jobs(QueryJobsArgs(keyword="%"), conn) == []


def test_limit(conn):
    for i in range(5):
        save_job(job(url=f"https://a/{i}"), conn)
    assert len(query_jobs(QueryJobsArgs(limit=3), conn)) == 3
