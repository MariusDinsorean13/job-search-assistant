"""One place that lists every tool the agent may use.

Each tool = a name, a Pydantic args model, and a function taking that model.
The args model does double duty:
  1. its JSON schema (+ docstring) tells Gemini how to call the tool;
  2. it validates the arguments Gemini actually sends before we run anything.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from google.genai import types
from pydantic import BaseModel

from app.tools import cv_match, db, files, web_search


@dataclass(frozen=True)
class Tool:
    name: str
    args_model: type[BaseModel]
    fn: Callable[[Any], Any]

    @property
    def description(self) -> str:
        return (self.args_model.__doc__ or "").strip()

    def declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self.args_model.model_json_schema(),
        )


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("search_jobs", web_search.SearchJobsArgs, web_search.search_jobs),
        Tool("save_job", db.SaveJobArgs, db.save_job),
        Tool("query_jobs", db.QueryJobsArgs, db.query_jobs),
        Tool("match_jobs", cv_match.MatchJobsArgs, cv_match.match_jobs),
        Tool("search_cv", cv_match.SearchCvArgs, cv_match.search_cv),
        Tool("read_cv", files.ReadCvArgs, files.read_cv),
        Tool("write_cover_letter", files.WriteCoverLetterArgs, files.write_cover_letter),
    ]
}
