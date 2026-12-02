"""Embeddings for saved jobs."""

import logging

import psycopg

from app.rag.embeddings import embed_long, to_pgvector
from app.rag.seniority import parse_seniority
from app.tools.base import ToolError

log = logging.getLogger("rag.jobs")


def job_text(title: str, company: str | None, description: str | None) -> str:
    """The text that represents a job in semantic search."""
    return "\n".join(part for part in (title, company, description) if part)


def embed_job(title: str, company: str | None, description: str | None) -> str | None:
    """The job's vector, or None if the model is unavailable: saving a job must still work.

    Jobs without a vector are filled in later by `embed_missing_jobs`.
    """
    try:
        return to_pgvector(embed_long(job_text(title, company, description)))
    except ToolError as e:
        log.warning("job %r saved without embedding: %s", title, e)
        return None


def embed_missing_jobs(conn: psycopg.Connection) -> int:
    """Embed jobs that have no vector yet (saved before step 3, or while the model was down)."""
    rows = conn.execute(
        "SELECT id, title, company, description FROM jobs WHERE embedding IS NULL"
    ).fetchall()
    for job_id, *fields in rows:
        conn.execute(
            "UPDATE jobs SET embedding = %s::vector WHERE id = %s",
            [to_pgvector(embed_long(job_text(*fields))), job_id],
        )
    if rows:
        log.info("embedded %d jobs that had no embedding", len(rows))
    return len(rows)


def parse_missing_seniority(conn: psycopg.Connection) -> None:
    """Fill in seniority for jobs saved before it existed."""
    rows = conn.execute(
        "SELECT id, title, description FROM jobs WHERE seniority IS NULL"
    ).fetchall()
    for job_id, title, description in rows:
        parsed = parse_seniority(title, description)
        conn.execute(
            "UPDATE jobs SET seniority = %s, years_required = %s WHERE id = %s",
            [parsed.level, parsed.years_required, job_id],
        )
