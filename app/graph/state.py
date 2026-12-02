"""The graph's state: everything a node can read, and everything it may update.

Each node returns a dict of *changes*. LangGraph merges them into the state:
fields with a reducer (like `operator.add`) are combined, all others are replaced.

The conversation is stored as plain JSON dicts (Gemini `Content.model_dump(mode="json")`),
so the checkpointer can save it in Postgres without needing to understand Gemini's classes.
"""

import operator
from typing import Annotated, Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    # Whole conversation for this thread. `operator.add` appends new turns to old ones,
    # so it keeps growing across requests (that is the memory).
    contents: Annotated[list[dict[str, Any]], operator.add]

    # Per-request fields: reset when a new user message arrives (no reducer = replaced).
    trace: list[dict[str, Any]]
    usage: dict[str, int]
    steps: int
    max_steps: int
    answer: str | None
    stop_reason: Literal["final_answer", "max_steps"] | None
    model_used: str | None
    # Human decisions for the current batch of tool calls: {"<call index>": approved}
    approvals: dict[str, bool]
    # Tools the human declined since the last user message: not asked about again
    declined: list[str]
