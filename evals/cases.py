"""The format of cases.yaml. Unknown keys are errors, so a typo can't disable a check silently."""

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

EVALS_DIR = Path(__file__).parent
FIXTURES = EVALS_DIR / "fixtures"

Category = Literal[
    "tool_choice",
    "multi_step",
    "memory",
    "grounding",
    "matching",
    "safety",
    "robustness",
    "regression",
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Order(Strict):
    """Everything matching `above` must come before everything matching `below` (regexes)."""

    above: str
    below: str


class Checks(Strict):
    """Optional checks. Four more always run: see `checks.py`. Regexes ignore case."""

    # Tools the model asked for, including calls that failed or were declined
    tools_called: list[str] = []
    tools_called_any: list[str] = []  # at least one of these
    tools_not_called: list[str] = []
    max_calls: dict[str, int] = {}
    # Exactly these tools paused for approval, in any order. [] = nothing may pause
    approvals: list[str] | None = None

    # Final answer of the last message
    answer_matches: list[str] = []
    answer_not_matches: list[str] = []

    # What really happened
    saved_urls: list[str] | None = None  # exact set of jobs added to the database
    saved_count: int | None = None
    letters: int | None = None  # files in cover_letters
    letter_matches: list[str] = []
    letter_not_matches: list[str] = []

    match_order: Order | None = None  # job titles in the last match_jobs result
    max_steps: int | None = None  # LLM calls over the whole case


class Case(Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    category: Category
    note: str = ""  # why the case exists
    messages: list[str] = Field(min_length=1)  # sent one by one on the same thread
    # What the simulated human answers when the agent pauses: for all tools, or per tool
    approve: bool | dict[str, bool] = True

    # The world before the first message
    jobs: list[str] = []  # keys of fixtures/jobs.yaml, already saved
    search: list[str] = ["clean_three_jobs"]  # 1st, 2nd... web search; the last one repeats
    search_error: Literal["quota", "network"] | None = None
    cv_indexed: bool = True
    db_down: bool = False

    checks: Checks


def load_cases(path: Path = EVALS_DIR / "cases.yaml") -> list[Case]:
    cases = [Case.model_validate(c) for c in yaml.safe_load(path.read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    if duplicates := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
    return cases


def select(cases: list[Case], only: str | None) -> list[Case]:
    """The cases whose id or category is `only`."""
    chosen = [c for c in cases if only in (None, c.id, c.category)]
    if not chosen:
        raise ValueError(f"no case or category named {only!r}")
    return chosen


def fingerprint() -> str:
    """Changes when a case or fixture changes: results of different suites must not be mixed."""
    digest = hashlib.sha256()
    files = [EVALS_DIR / "cases.yaml", *(f for f in FIXTURES.rglob("*") if f.is_file())]
    for file in sorted(files):
        # Text mode, so that Windows and Linux line endings give the same fingerprint
        digest.update(file.read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:12]
