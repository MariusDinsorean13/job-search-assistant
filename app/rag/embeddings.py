"""Local text embeddings with fastembed (free, offline after the first download).

An embedding is a list of numbers that represents a text's meaning: texts with similar
meaning get vectors pointing in similar directions, even across languages.

Model: the smallest multilingual one fastembed supports (0.22 GB). It puts Romanian and
English texts in the same space. Its limit: only the first 128 tokens of a text count
(about 400 characters); the rest is silently ignored.
"""

import logging
import os
import threading
from typing import Any

import numpy as np

from app.rag.chunking import chunk_text
from app.tools.base import ToolError

log = logging.getLogger("rag.embeddings")

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Must match the model, and the vector(...) columns in app/tools/db.py are created with it.
# Changing it means migrating those columns and embedding everything again.
VECTOR_SIZE = 384
CACHE_DIR = ".cache/fastembed"  # gitignored; the default is the temp folder, which gets cleaned

_model: Any = None
_lock = threading.Lock()


def get_model() -> Any:
    """Load the model once per process, on first use (it takes seconds and ~600 MB of RAM)."""
    global _model
    with _lock:  # two parallel first requests must not both load it
        if _model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding  # slow import, so only when needed

            log.info("loading embedding model %s", MODEL_NAME)
            _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)
        return _model


def embed(texts: list[str]) -> list[list[float]]:
    """One unit-length vector per text. Raises ToolError if the model can't be loaded."""
    if not texts:
        return []
    try:
        vectors = np.array(list(get_model().embed(texts)))
    except Exception as e:  # e.g. first download without internet
        log.exception("embedding failed")
        raise ToolError(f"Embedding model unavailable: {type(e).__name__}") from e
    return _normalize(vectors).tolist()


def embed_long(text: str) -> list[float]:
    """One vector for a text of any length: the average of its chunks' vectors.

    Embedding a long job description directly would ignore everything after 128 tokens.
    """
    vectors = np.array(embed(chunk_text(text) or [text]))
    return _normalize(vectors.mean(axis=0)).tolist()


def to_pgvector(vector: list[float]) -> str:
    """pgvector's text format; pass it as a query parameter with a ::vector cast."""
    return "[" + ",".join(map(str, vector)) + "]"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale to length 1, so every text has equal weight when vectors are averaged."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
