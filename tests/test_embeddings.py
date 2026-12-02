import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.rag import embeddings
from app.tools.base import ToolError

real_get_model = embeddings.get_model  # before the autouse fixture replaces it


def test_vectors_have_the_right_size_and_unit_length():
    vectors = embeddings.embed(["python developer", "restaurant cook"])
    assert [len(v) for v in vectors] == [embeddings.VECTOR_SIZE] * 2
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1])
    assert embeddings.embed([]) == []


def test_model_is_loaded_once_even_by_parallel_threads(monkeypatch):
    loads = []

    def slow_constructor(*args, **kwargs):
        loads.append(args)
        time.sleep(0.05)
        return object()

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=slow_constructor))
    monkeypatch.setattr(embeddings, "_model", None)
    threads = [threading.Thread(target=real_get_model) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1


def test_load_failure_becomes_a_tool_error(monkeypatch):
    def offline():
        raise OSError("no internet")

    monkeypatch.setattr(embeddings, "get_model", offline)
    with pytest.raises(ToolError, match="Embedding model unavailable"):
        embeddings.embed(["x"])


@pytest.mark.live
def test_real_model_matches_romanian_with_english():
    """Downloads the model (0.22 GB) on first run. Free, no API quota."""
    en, ro, cook = np.array(
        embeddings.embed(
            [
                "Junior Python developer, FastAPI and PostgreSQL",
                "Programator Python junior, FastAPI și PostgreSQL",
                "Căutăm bucătar cu experiență pentru restaurant",
            ]
        )
    )
    assert len(en) == embeddings.VECTOR_SIZE
    assert en @ ro > 0.8
    assert en @ cook < 0.4
