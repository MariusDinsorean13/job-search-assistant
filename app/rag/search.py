"""Hybrid search: vector similarity + Postgres full-text, merged with RRF.

Why both: vectors find the same *meaning* in other words or another language
("programator" ~ "developer"), full text finds exact *words* (FastAPI, SAP, C++).

Why Reciprocal Rank Fusion: the two scores have different scales and can't be added.
RRF uses only positions: each list gives a row 1 / (60 + position), and the sums decide.
A row near the top of both lists beats a row that is first in only one.
"""

from typing import Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from app.rag.embeddings import embed_long, to_pgvector
from app.tools.db import connect

RRF_K = 60  # the usual constant: larger = the top positions matter less
POOL = 40  # candidates taken from each list (HNSW returns at most 40 by default)
MAX_RRF = 2 / (RRF_K + 1)  # first place in both lists

# Common words match everything and would add noise to the keyword ranking. Postgres has no
# Romanian stop-word list, so we filter the query here (the stored text can keep them).
STOP_WORDS = frozenset(
    "a an and are as at be by for from i in is it my me of on or that the to was we were what "
    "which with you your this have has do does can how any "
    "ai al ale am ar au ca care ce cel cu cum de din este eu fi in în la mai mea meu mei nu o "
    "pe pentru prin sa să sau se si și sunt un unei unui una".split()
)

Table = Literal["jobs", "cv_chunks"]

# {table} is only ever filled with the two constants above, never with user input.
# plainto_tsquery parses the text safely but requires ALL words; replacing & with | makes it
# "any word", which suits long queries. ts_rank then favours rows matching more words.
_SQL_TEMPLATE = """
WITH query AS (
    SELECT %(vector)s::vector AS vector,
           replace(plainto_tsquery('simple', %(words)s)::text, ' & ', ' | ')::tsquery AS words
),
semantic AS (
    SELECT id, row_number() OVER (ORDER BY distance, id) AS position
    FROM (
        SELECT id, embedding <=> %(vector)s::vector AS distance
        FROM {table} WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(vector)s::vector LIMIT %(pool)s
    ) nearest
),
keyword AS (
    SELECT t.id, row_number() OVER (ORDER BY ts_rank(t.search_text, q.words) DESC, t.id) AS position
    FROM {table} t, query q WHERE t.search_text @@ q.words
    ORDER BY position LIMIT %(pool)s
)
SELECT t.id,
       (coalesce(1.0 / (%(k)s + s.position), 0) + coalesce(1.0 / (%(k)s + w.position), 0))::float
           AS rrf,
       (1 - (t.embedding <=> q.vector))::float AS similarity,
       w.id IS NOT NULL AS keyword_match
FROM semantic s
FULL JOIN keyword w ON w.id = s.id
JOIN {table} t ON t.id = coalesce(s.id, w.id)
CROSS JOIN query q
ORDER BY rrf DESC, similarity DESC NULLS LAST, t.id
LIMIT %(limit)s
"""
_SQL: dict[Table, str] = {
    "jobs": _SQL_TEMPLATE.format(table="jobs"),
    "cv_chunks": _SQL_TEMPLATE.format(table="cv_chunks"),
}


class Hit(BaseModel):
    id: int
    rrf: float  # decides the order; only comparable within one search
    similarity: float | None  # cosine, about 0 (unrelated) to 1 (same meaning)
    keyword_match: bool


def keywords(text: str) -> str:
    """The query without stop words, with "/" split like in the stored search_text."""
    words = (w.strip(".,;:!?()[]\"'") for w in text.replace("/", " ").split())
    return " ".join(w for w in words if w and w.lower() not in STOP_WORDS)


def hybrid_search(
    table: Table,
    text: str,
    limit: int,
    conn: psycopg.Connection | None = None,
    vector: str | None = None,
) -> list[Hit]:
    """The best rows of `table` for `text`. Pass `vector` if the text is already embedded."""
    params = {
        "vector": vector or to_pgvector(embed_long(text)),
        "words": keywords(text),
        "pool": POOL,
        "k": RRF_K,
        "limit": limit,
    }
    with connect(conn) as c, c.cursor(row_factory=dict_row) as cur:
        return [Hit(**row) for row in cur.execute(_SQL[table], params).fetchall()]
