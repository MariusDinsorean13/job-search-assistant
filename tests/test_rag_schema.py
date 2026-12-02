"""The step 3 schema: upgrades old databases, and is safe to run on every startup."""

from app.tools.db import SCHEMA_SQL, SaveJobArgs, init_db, save_job


def test_upgrades_an_old_database_without_losing_jobs(empty_schema):
    conn = empty_schema
    conn.execute(SCHEMA_SQL)  # the table as it was before step 3
    conn.execute("INSERT INTO jobs (title, url) VALUES ('Old Python job', 'https://a/old')")

    init_db(conn)
    init_db(conn)  # second startup: no error

    row = conn.execute(
        "SELECT title, embedding, search_text @@ to_tsquery('simple', 'python') FROM jobs"
    ).fetchone()
    assert row == ("Old Python job", None, True)


def test_indexes_exist(conn):
    rows = conn.execute(
        "SELECT indexdef FROM pg_indexes WHERE tablename = 'jobs' AND schemaname = current_schema()"
    ).fetchall()
    definitions = " ".join(r[0] for r in rows)
    assert "USING hnsw (embedding" in definitions
    assert "USING gin (search_text" in definitions


def test_search_text_follows_updates_and_splits_slashes(conn):
    save_job(SaveJobArgs(title="Dev", url="https://a/1", description="FastAPI/Postgres"), conn)
    matches = "SELECT count(*) FROM jobs WHERE search_text @@ to_tsquery('simple', %s)"
    assert conn.execute(matches, ["postgres"]).fetchone() == (1,)
    conn.execute("UPDATE jobs SET description = 'Django'")
    assert conn.execute(matches, ["postgres"]).fetchone() == (0,)
    assert conn.execute(matches, ["django"]).fetchone() == (1,)
