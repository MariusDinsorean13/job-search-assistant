"""Hybrid search (RRF). Vectors are set by hand, so each test controls the semantic order."""

import pytest

from app.rag.embeddings import VECTOR_SIZE, to_pgvector
from app.rag.search import MAX_RRF, RRF_K, hybrid_search, keywords


def vec(x: float, y: float) -> str:
    return to_pgvector([x, y] + [0.0] * (VECTOR_SIZE - 2))


QUERY = vec(1, 0)
CLOSE, MIDDLE, FAR = vec(1, 0.1), vec(1, 1), vec(0, 1)


def add(conn, title: str, vector: str | None) -> int:
    return conn.execute(
        "INSERT INTO jobs (title, url, embedding) VALUES (%s, %s, %s::vector) RETURNING id",
        [title, f"https://a/{title}", vector],
    ).fetchone()[0]


def test_good_in_both_lists_beats_best_in_one(conn):
    only_semantic = add(conn, "Unrelated words", CLOSE)
    both = add(conn, "FastAPI developer", MIDDLE)
    hits = hybrid_search("jobs", "fastapi", 10, conn, vector=QUERY)

    assert [h.id for h in hits] == [both, only_semantic]
    assert hits[0].rrf == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert hits[1].rrf == pytest.approx(1 / (RRF_K + 1))
    assert [h.keyword_match for h in hits] == [True, False]


def test_first_in_both_lists_gets_the_maximum_score(conn):
    add(conn, "FastAPI developer", CLOSE)
    assert hybrid_search("jobs", "fastapi", 1, conn, vector=QUERY)[0].rrf == pytest.approx(MAX_RRF)


def test_jobs_without_embedding_are_still_found_by_keyword(conn):
    job = add(conn, "FastAPI developer", None)
    hits = hybrid_search("jobs", "fastapi", 5, conn, vector=QUERY)
    assert [(h.id, h.similarity) for h in hits] == [(job, None)]


def test_any_word_matches_and_stop_words_do_not(conn):
    cook = add(conn, "Cook for the restaurant and the bar", FAR)
    dev = add(conn, "Python developer", FAR)
    hits = {h.id: h for h in hybrid_search("jobs", "python and the cloud", 5, conn, vector=QUERY)}
    assert hits[dev].keyword_match  # "cloud" is missing, "python" is enough
    assert not hits[cook].keyword_match  # shares only "and" and "the"


@pytest.mark.parametrize(
    "text",
    ["x' OR '1'='1", "'); DROP TABLE jobs; --", "a & | ! ( :* <->", "the and", "", "\\ '' %s"],
)
def test_odd_input_is_plain_text(conn, text):
    add(conn, "Python developer", CLOSE)
    assert len(hybrid_search("jobs", text, 5, conn, vector=QUERY)) == 1


def test_limit_and_empty_table(conn):
    assert hybrid_search("jobs", "python", 5, conn) == []
    for i in range(4):
        add(conn, f"Python {i}", MIDDLE)
    assert len(hybrid_search("jobs", "python", 3, conn)) == 3


def test_keywords_handles_romanian_stop_words_and_slashes():
    assert keywords("Programator pentru aplicații și API/REST, cu Python.") == (
        "Programator aplicații API REST Python"
    )
