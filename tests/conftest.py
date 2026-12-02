"""Fixtures shared by all tests."""

import re
import uuid
import zlib
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest

from app.config import get_settings
from app.rag import embeddings
from app.tools.db import init_db


class FakeEmbeddingModel:
    """Bag-of-words vectors: texts sharing words are similar. No download, instant."""

    def embed(self, texts):
        for text in texts:
            vector = np.zeros(embeddings.VECTOR_SIZE)
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode()) % embeddings.VECTOR_SIZE] += 1
            yield vector


@pytest.fixture(autouse=True)
def fake_embeddings(request, monkeypatch):
    """Every test uses the fake model, except those marked `live`."""
    if not request.node.get_closest_marker("live"):
        monkeypatch.setattr(embeddings, "get_model", FakeEmbeddingModel)


@pytest.fixture(scope="session")
def db_url() -> str:
    """Check once per test run whether Postgres is up (avoids one timeout per test)."""
    url = get_settings().database_url
    try:
        psycopg.connect(url, connect_timeout=3).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable; run `docker compose up -d`")
    return url


@pytest.fixture
def empty_schema(db_url: str) -> Iterator[psycopg.Connection]:
    """A connection whose tables live in a throwaway schema, so real data is untouched."""
    c = psycopg.connect(db_url, autocommit=True)
    schema = f"test_{uuid.uuid4().hex[:8]}"
    c.execute(f'CREATE SCHEMA "{schema}"')  # schema name is generated here, not user input
    # `public` second: that's where the pgvector extension's types and operators live
    c.execute(f'SET search_path TO "{schema}", public')
    try:
        yield c
    finally:
        c.execute(f'DROP SCHEMA "{schema}" CASCADE')
        c.close()


@pytest.fixture
def conn(empty_schema: psycopg.Connection) -> psycopg.Connection:
    """Like empty_schema, with our tables created."""
    init_db(empty_schema)
    return empty_schema
