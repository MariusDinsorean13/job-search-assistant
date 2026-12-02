"""RAG tools: find relevant parts of the CV, and rank saved jobs by fit to it."""

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag.jobs import embed_missing_jobs, job_text, parse_missing_seniority
from app.rag.search import MAX_RRF, POOL, Hit, hybrid_search
from app.rag.seniority import effective_years
from app.tools.base import ToolError
from app.tools.db import connect

CHUNKS_PER_JOB = 2
MAX_YEARS_GAP = 2  # a job may ask for this many years more than the user has
MAX_DESCRIPTION_CHARS = 400  # results go into the prompt
NOT_INDEXED = (
    "The CV is not indexed yet. The user must run: uv run python -m app.rag.index_cv. "
    "Until then, use read_cv."
)


class CvChunk(BaseModel):
    content: str
    similarity: float
    keyword_match: bool


class JobMatch(BaseModel):
    id: int
    title: str
    company: str | None
    location: str | None
    url: str
    status: str
    seniority: str
    years_required: int | None
    too_senior: bool
    description: str | None
    score: float
    similarity: float | None
    matching_cv_chunks: list[CvChunk]


def _load_chunks(hits: list[Hit], conn: psycopg.Connection) -> list[CvChunk]:
    rows = conn.execute(
        "SELECT id, content FROM cv_chunks WHERE id = ANY(%s)", [[h.id for h in hits]]
    ).fetchall()
    content = dict(rows)
    return [
        CvChunk(
            content=content[h.id],
            similarity=round(h.similarity or 0, 2),
            keyword_match=h.keyword_match,
        )
        for h in hits
        if h.id in content
    ]


# ---------- search_cv ----------


class SearchCvArgs(BaseModel):
    """Find the parts of the user's CV about one topic. For a cover letter, use read_cv."""

    query: str = Field(
        min_length=2,
        max_length=500,
        description="Skills or experience to look for, e.g. 'Python backend, databases'.",
    )
    limit: int = Field(default=3, ge=1, le=8, description="Number of CV parts to return.")


def search_cv(args: SearchCvArgs, conn: psycopg.Connection | None = None) -> list[CvChunk]:
    with connect(conn) as c:
        chunks = _load_chunks(hybrid_search("cv_chunks", args.query, args.limit, c), c)
    if not chunks:
        raise ToolError(NOT_INDEXED)
    return chunks


# ---------- match_jobs ----------


class MatchJobsArgs(BaseModel):
    """Rank the user's saved jobs by fit to their CV, with the CV parts that match each job.

    score (0-1) only orders these jobs. similarity says how close the job's field is to the CV:
    0.3-0.5 is typical for a fit, below 0.25 is probably another field, even if ranked first.
    Jobs with too_senior=true ask for much more experience than the user has and come last,
    whatever their score. seniority and years_required are read from the posting's text.
    """

    limit: int = Field(default=5, ge=1, le=10)


def match_jobs(args: MatchJobsArgs, conn: psycopg.Connection | None = None) -> list[JobMatch]:
    with connect(conn) as c:
        # The whole CV is the query: its text for keywords, its average vector for meaning
        cv_text, cv_vector = c.execute(
            "SELECT string_agg(content, ' ' ORDER BY id), avg(embedding)::text FROM cv_chunks"
        ).fetchone()
        if cv_text is None:
            raise ToolError(NOT_INDEXED)
        embed_missing_jobs(c)
        parse_missing_seniority(c)
        # All candidates, not just `limit`: senior roles must not push out suitable ones
        hits = hybrid_search("jobs", cv_text, POOL, c, vector=cv_vector)

        with c.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                """
                SELECT id, title, company, location, url, status, description,
                       seniority, years_required,
                       embedding::text AS vector
                FROM jobs WHERE id = ANY(%s)
                """,
                [[h.id for h in hits]],
            ).fetchall()
        jobs = {row["id"]: row for row in rows}
        limit_years = get_settings().cv_years_experience + MAX_YEARS_GAP
        for job in jobs.values():
            years = effective_years(job["seniority"], job["years_required"])
            job["too_senior"] = years > limit_years
        # sorted() is stable: within both groups the hybrid search order stays
        hits = sorted(hits, key=lambda h: jobs[h.id]["too_senior"])[: args.limit]

        matches = []
        for hit in hits:
            job = jobs[hit.id]
            text = job_text(job["title"], job["company"], job["description"])
            job["description"] = (job["description"] or "")[:MAX_DESCRIPTION_CHARS] or None
            # Why does it match? Search the CV with the job as the query.
            chunk_hits = hybrid_search(
                "cv_chunks", text, CHUNKS_PER_JOB, c, vector=job.pop("vector")
            )
            matches.append(
                JobMatch(
                    **job,
                    score=round(hit.rrf / MAX_RRF, 2),
                    similarity=None if hit.similarity is None else round(hit.similarity, 2),
                    matching_cv_chunks=_load_chunks(chunk_hits, c),
                )
            )
        return matches
