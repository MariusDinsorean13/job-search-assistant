"""search_cv and match_jobs against real Postgres, with the fake embedding model."""

import pytest

from app.agent.loop import SYSTEM_PROMPT
from app.graph.agent import NEEDS_APPROVAL
from app.rag.index_cv import index_cv
from app.tools.base import ToolError
from app.tools.cv_match import MatchJobsArgs, SearchCvArgs, match_jobs, search_cv
from app.tools.db import SaveJobArgs, save_job
from app.tools.registry import TOOLS

PYTHON = "Python backend projects with FastAPI and Postgres. " + "python api " * 22
MUSIC = "Hobbies: guitar, hiking and photography. " + "guitar concerts " * 17
CV = f"{PYTHON}\n\n{MUSIC}"


def add_jobs(conn):
    for i, (title, description) in enumerate(
        [
            ("Cook", "Prepare meals in a restaurant kitchen"),
            ("Python developer", "FastAPI and Postgres backend"),
        ]
    ):
        save_job(SaveJobArgs(title=title, url=f"https://a/{i}", description=description), conn)


def test_search_cv_returns_only_the_relevant_part(conn):
    index_cv(CV, conn)
    [chunk] = search_cv(SearchCvArgs(query="fastapi postgres", limit=1), conn)
    assert "FastAPI" in chunk.content
    assert "Hobbies" not in chunk.content
    assert chunk.keyword_match


def test_match_jobs_ranks_by_fit_and_explains_with_cv_chunks(conn):
    index_cv(CV, conn)
    add_jobs(conn)
    matches = match_jobs(MatchJobsArgs(), conn)

    assert [m.title for m in matches] == ["Python developer", "Cook"]
    assert 1 >= matches[0].score > matches[1].score > 0
    assert "FastAPI" in matches[0].matching_cv_chunks[0].content


def test_match_jobs_embeds_older_jobs_first(conn):
    index_cv(CV, conn)
    conn.execute("INSERT INTO jobs (title, url) VALUES ('Old Python job', 'https://a/old')")
    [match] = match_jobs(MatchJobsArgs(), conn)
    assert match.similarity is not None


def test_without_cv_index_both_tools_say_what_to_do(conn):
    add_jobs(conn)
    with pytest.raises(ToolError, match="index_cv"):
        search_cv(SearchCvArgs(query="python"), conn)
    with pytest.raises(ToolError, match="index_cv"):
        match_jobs(MatchJobsArgs(), conn)


def test_no_saved_jobs_gives_an_empty_list(conn):
    index_cv(CV, conn)
    assert match_jobs(MatchJobsArgs(), conn) == []


def test_tools_are_registered_read_only_and_in_the_prompt():
    assert {"search_cv", "match_jobs", "read_cv"} <= TOOLS.keys()
    assert not {"search_cv", "match_jobs"} & NEEDS_APPROVAL
    assert "Before writing a cover letter, call read_cv" in SYSTEM_PROMPT
