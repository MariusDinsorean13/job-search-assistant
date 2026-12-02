"""Index the CV for search. Run again whenever the CV changes:

    uv run python -m app.rag.index_cv [filename]

Without a filename it uses the first CV in data/private (same rule as the read_cv tool).
"""

import sys

import psycopg

from app.rag.chunking import chunk_text
from app.rag.embeddings import embed, to_pgvector
from app.rag.jobs import embed_missing_jobs
from app.tools.base import ToolError
from app.tools.db import connect, init_db
from app.tools.files import ReadCvArgs, read_cv


def index_cv(text: str, conn: psycopg.Connection | None = None) -> int:
    """Replace all CV chunks with chunks of `text`; returns how many were stored."""
    chunks = chunk_text(text)
    vectors = embed(chunks)  # before the transaction: if this fails, the old chunks stay
    # One transaction: readers see the old chunks or the new ones, never an empty table
    with connect(conn) as c, c.transaction():
        c.execute("DELETE FROM cv_chunks")
        for chunk, vector in zip(chunks, vectors, strict=True):
            c.execute(
                "INSERT INTO cv_chunks (content, embedding) VALUES (%s, %s::vector)",
                [chunk, to_pgvector(vector)],
            )
    return len(chunks)


def main() -> None:
    try:
        init_db()
        text = read_cv(ReadCvArgs(filename=sys.argv[1] if len(sys.argv) > 1 else None))
        print(f"Stored {index_cv(text)} CV chunks ({len(text)} characters).")
        with connect() as c:
            print(f"Embedded {embed_missing_jobs(c)} saved jobs that had no embedding.")
    except ToolError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
