import pytest
from tavily import errors as tavily_errors

from app.config import get_settings
from app.tools.base import ToolError
from app.tools.web_search import JobResult, SearchJobsArgs, search_jobs


class FakeTavily:
    """Records the call and returns canned data, so tests are free and offline."""

    def __init__(self, response=None, error: Exception | None = None):
        self.response = response or {"results": []}
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.error:
            raise self.error
        return self.response


def test_maps_results_to_job_models():
    fake = FakeTavily(
        {
            "results": [
                {"title": "Junior Dev", "url": "https://x/1", "content": "a" * 2000, "score": 0.9},
                {"title": None, "url": "https://x/2", "content": None},
                {"title": "No URL is dropped", "url": ""},
            ]
        }
    )
    results = search_jobs(SearchJobsArgs(query="python", location="Remote"), client=fake)

    assert all(isinstance(r, JobResult) for r in results)
    assert [r.url for r in results] == ["https://x/1", "https://x/2"]
    assert len(results[0].snippet) == 500  # truncated
    assert results[1].title == "(untitled)"

    query, kwargs = fake.calls[0]
    assert "python" in query and "Remote" in query
    assert kwargs["max_results"] == 5


def test_quota_error_becomes_tool_error():
    fake = FakeTavily(error=tavily_errors.UsageLimitExceededError("limit"))
    with pytest.raises(ToolError, match="quota"):
        search_jobs(SearchJobsArgs(query="python"), client=fake)


def test_network_error_becomes_tool_error():
    fake = FakeTavily(error=ConnectionError("offline"))
    with pytest.raises(ToolError, match="Web search failed"):
        search_jobs(SearchJobsArgs(query="python"), client=fake)


def test_args_validation():
    with pytest.raises(ValueError):
        SearchJobsArgs(query="python", max_results=50)


@pytest.mark.live
def test_live_tavily_search():
    """Real API call (uses 1 credit). Run with: uv run pytest -m live"""
    if not get_settings().tavily_api_key.get_secret_value():
        pytest.skip("TAVILY_API_KEY not set")
    results = search_jobs(SearchJobsArgs(query="junior python developer", max_results=3))
    assert results and all(r.url.startswith("http") for r in results)
