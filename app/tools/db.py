"""SQL tools: save and query jobs in Postgres.

Rule: parameterized queries only. Values (including LLM-generated text) are always
passed separately as `%s` / `%(name)s` parameters, and psycopg sends them to Postgres
apart from the SQL text, so they can never change the query's structure (no SQL injection).
The only SQL text we assemble is from constant fragments written in this file.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag.embeddings import VECTOR_SIZE
from app.rag.jobs import embed_job
from app.rag.seniority import parse_seniority
from app.tools.base import ToolError

JobStatus = Literal["new", "interested", "applied", "interviewing", "rejected", "offer"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id          SERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    company     TEXT,
    location    TEXT,
    url         TEXT NOT NULL UNIQUE,
    description TEXT,
    status      TEXT NOT NULL DEFAULT 'new'
                CHECK (status IN ('new','interested','applied','interviewing','rejected','offer')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Step 3 (RAG). Every statement is idempotent: this runs on each startup, on new and old
# databases alike.
#  - `embedding` is NULL until a job is embedded (older rows, or the model was unavailable).
#  - `search_text` is GENERATED: Postgres keeps it in sync with the other columns by itself.
#    'simple' = no stemming, because posts may be Romanian or English. Title words weigh more
#    ('A'). "/" becomes a space, or Postgres would read "FastAPI/Postgres" as one file path.
#  - HNSW is an approximate nearest-neighbour index for vectors; GIN is the index for full text.
#  - cv_chunks has no such indexes: a CV is a few dozen rows, and scanning them is exact and fast.
RAG_SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS embedding vector({VECTOR_SIZE});
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS search_text tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('simple', replace(title, '/', ' ')), 'A') ||
    to_tsvector('simple', replace(
        coalesce(company, '') || ' ' || coalesce(location, '') || ' ' || coalesce(description, ''),
        '/', ' '))
) STORED;
-- Parsed by app/rag/seniority.py. seniority NULL = not parsed yet
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS seniority TEXT;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS years_required INTEGER;
CREATE INDEX IF NOT EXISTS jobs_embedding_idx ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_search_text_idx ON jobs USING gin (search_text);

CREATE TABLE IF NOT EXISTS cv_chunks (
    id          SERIAL PRIMARY KEY,
    content     TEXT NOT NULL,
    embedding   vector({VECTOR_SIZE}) NOT NULL,
    search_text tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', replace(content, '/', ' '))
    ) STORED
);
"""


@contextmanager
def connect(conn: psycopg.Connection | None = None) -> Iterator[psycopg.Connection]:
    """Yield `conn` if given (tests), otherwise open a new connection from DATABASE_URL.

    A new connection commits on success and rolls back on error.
    """
    if conn is not None:
        yield conn
        return
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=5) as new_conn:
            yield new_conn
    except psycopg.OperationalError as e:
        raise ToolError(f"Database unavailable: {e}") from e


def init_db(conn: psycopg.Connection | None = None) -> None:
    """Create or upgrade our tables (safe to run many times)."""
    with connect(conn) as c:
        c.execute(SCHEMA_SQL)
        c.execute(RAG_SCHEMA_SQL)


# ---------- models ----------


class Job(BaseModel):
    """A job row as stored in the database."""

    id: int
    title: str
    company: str | None
    location: str | None
    url: str
    description: str | None
    status: JobStatus
    created_at: datetime


JOB_COLUMNS = ", ".join(Job.model_fields)  # constant: our own field names, never user input


# ---------- save_job ----------


class SaveJobArgs(BaseModel):
    """Save a job posting to the user's list. Only for jobs the user explicitly asked to save,
    never as a side step of searching or of writing a cover letter. Duplicate URLs are not
    saved twice.
    """

    title: str = Field(min_length=1, max_length=300, description="Job title.")
    url: str = Field(min_length=1, max_length=2000, description="Link to the job posting.")
    company: str | None = Field(default=None, max_length=300)
    location: str | None = Field(default=None, max_length=300, description="City or 'Remote'.")
    description: str | None = Field(
        default=None,
        max_length=10_000,
        description="Short summary. Include the required years of experience if stated.",
    )
    status: JobStatus = Field(default="new", description="Application status.")


def save_job(args: SaveJobArgs, conn: psycopg.Connection | None = None) -> str:
    embedding = embed_job(args.title, args.company, args.description)
    seniority = parse_seniority(args.title, args.description)
    with connect(conn) as c:
        row = c.execute(
            """
            INSERT INTO jobs (title, company, location, url, description, status, embedding,
                              seniority, years_required)
            VALUES (%(title)s, %(company)s, %(location)s, %(url)s, %(description)s, %(status)s,
                    %(embedding)s::vector, %(level)s, %(years_required)s)
            ON CONFLICT (url) DO NOTHING
            RETURNING id
            """,
            args.model_dump() | {"embedding": embedding} | seniority.model_dump(),
        ).fetchone()
    if row is None:
        return f"Already saved (duplicate URL): {args.url}"
    return f"Saved job #{row[0]}: {args.title}"


# ---------- query_jobs ----------


class QueryJobsArgs(BaseModel):
    """Search saved jobs. All filters are optional and combined with AND."""

    keyword: str | None = Field(
        default=None, max_length=200, description="Text to find in title, company or description."
    )
    company: str | None = Field(default=None, max_length=300)
    location: str | None = Field(default=None, max_length=300)
    status: JobStatus | None = None
    limit: int = Field(default=10, ge=1, le=50)


def _like(text: str) -> str:
    """Turn user text into a safe ILIKE pattern: escape the wildcards % and _."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def query_jobs(args: QueryJobsArgs, conn: psycopg.Connection | None = None) -> list[Job]:
    # Each filter adds a constant SQL fragment; its value goes in `params`.
    where: list[str] = []
    params: dict[str, object] = {"limit": args.limit}
    if args.keyword:
        where.append(
            "(title ILIKE %(kw)s OR company ILIKE %(kw)s OR description ILIKE %(kw)s)"
        )
        params["kw"] = _like(args.keyword)
    if args.company:
        where.append("company ILIKE %(company)s")
        params["company"] = _like(args.company)
    if args.location:
        where.append("location ILIKE %(location)s")
        params["location"] = _like(args.location)
    if args.status:
        where.append("status = %(status)s")
        params["status"] = args.status

    sql = f"SELECT {JOB_COLUMNS} FROM jobs"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC, id DESC LIMIT %(limit)s"

    with connect(conn) as c, c.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(sql, params).fetchall()
    return [Job(**row) for row in rows]
