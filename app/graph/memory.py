"""Conversation memory: a LangGraph checkpointer stored in our existing Postgres.

After every node, LangGraph saves a snapshot ("checkpoint") of the state under the
request's `thread_id`. The next request with the same thread_id starts from that
snapshot, so the model sees the whole earlier conversation. The checkpointer creates
and manages its own tables (checkpoints, checkpoint_blobs, ...); we only call setup().
"""

import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

log = logging.getLogger("graph.memory")

# Connection settings PostgresSaver requires (same as its own from_conn_string)
CONN_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


def open_checkpointer(database_url: str) -> tuple[BaseCheckpointSaver, ConnectionPool | None]:
    """Return (checkpointer, pool). Falls back to in-memory if Postgres is unreachable.

    The caller must close the pool on shutdown.
    """
    pool = ConnectionPool(database_url, min_size=1, max_size=5, kwargs=CONN_KWARGS, open=False)
    try:
        pool.open(wait=True, timeout=5)
        saver = PostgresSaver(pool)
        saver.setup()  # creates/migrates the checkpoint tables; safe to run every start
        log.info("conversation memory: Postgres")
        return saver, pool
    except Exception as e:
        pool.close()
        log.warning("Postgres unavailable (%s); memory is in-process only and lost on restart", e)
        return InMemorySaver(), None
