"""Chunking, CV indexing and job embeddings (fake embedding model)."""

import pytest

from app.rag import embeddings
from app.rag.chunking import MAX_CHARS, chunk_text
from app.rag.index_cv import index_cv
from app.rag.jobs import embed_missing_jobs
from app.tools.base import ToolError
from app.tools.db import SaveJobArgs, save_job

# ---------- chunking ----------


def test_short_paragraphs_stay_whole_and_are_packed_together():
    assert chunk_text("Education\nUniversity\n\nSkills\nPython") == [
        "Education\nUniversity\nSkills\nPython"
    ]


def test_splits_between_paragraphs_with_overlap():
    first, second = "a" * 180 + " end of the first part", "Second paragraph " + "b" * 200
    one, two = chunk_text(f"{first}\n\n{second}")
    assert one == first
    assert two == f"end of the first part\n{second}"


@pytest.mark.parametrize(
    "text",
    [
        "\n".join(f"line {i} with some skills" for i in range(60)),  # PDF style: no blank lines
        "A sentence about work. " * 60,
        "word " * 400,
        "x" * 1000,
    ],
)
def test_long_text_is_split_within_the_limit_without_losing_content(text):
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= MAX_CHARS for c in chunks)
    joined = " ".join(chunks)
    assert all(word in joined for word in text.split() if len(word) <= MAX_CHARS)
    assert sum(len(c) for c in chunks) >= len(text.strip()) - len(chunks)


def test_empty_text_has_no_chunks():
    assert chunk_text("  \n\n ") == []


# ---------- CV index ----------


def test_reindexing_replaces_the_old_chunks(conn):
    index_cv("Old CV: cook", conn)
    assert index_cv("New CV: Python developer", conn) == 1
    assert conn.execute("SELECT content FROM cv_chunks").fetchall() == [
        ("New CV: Python developer",)
    ]


def test_failed_indexing_keeps_the_old_chunks(conn, monkeypatch):
    index_cv("Old CV", conn)

    def unavailable():
        raise OSError("offline")

    monkeypatch.setattr(embeddings, "get_model", unavailable)
    with pytest.raises(ToolError):
        index_cv("New CV", conn)
    assert conn.execute("SELECT content FROM cv_chunks").fetchall() == [("Old CV",)]


# ---------- job embeddings ----------


def job(**overrides) -> SaveJobArgs:
    return SaveJobArgs(**(dict(title="Python Developer", url="https://a/1") | overrides))


def missing(conn) -> int:
    return conn.execute("SELECT count(*) FROM jobs WHERE embedding IS NULL").fetchone()[0]


def test_save_job_stores_an_embedding(conn):
    save_job(job(), conn)
    assert missing(conn) == 0


def test_job_is_saved_without_embedding_if_the_model_fails_then_backfilled(conn, monkeypatch):
    def unavailable():
        raise OSError("offline")

    with monkeypatch.context() as m:
        m.setattr(embeddings, "get_model", unavailable)
        assert "Saved job" in save_job(job(), conn)
    assert missing(conn) == 1
    assert embed_missing_jobs(conn) == 1
    assert missing(conn) == 0
    assert embed_missing_jobs(conn) == 0


def test_the_end_of_a_long_text_still_counts():
    """The model ignores text after 128 tokens, so long texts are embedded in pieces."""
    intro = "general company introduction. " * 40
    assert embeddings.embed_long(intro + "python") != embeddings.embed_long(intro + "cook")
    assert len(embeddings.embed_long("")) == embeddings.VECTOR_SIZE
