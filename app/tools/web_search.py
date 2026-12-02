"""Web job search via Tavily (free tier: ~1000 searches/month)."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from tavily import TavilyClient
from tavily import errors as tavily_errors

from app.config import get_settings
from app.tools.base import ToolError
from app.tools.postings import is_posting

MAX_SNIPPET_CHARS = 500  # results go back into the prompt; keep them short


class SearchClient(Protocol):
    """Anything with Tavily's `search` method (lets tests pass in a fake)."""

    def search(self, query: str, **kwargs: Any) -> dict: ...


class JobResult(BaseModel):
    """One search hit. The model reads these to decide what to save."""

    title: str
    url: str
    snippet: str
    score: float | None = None


class SearchJobsArgs(BaseModel):
    """Search the web for job postings. Returns titles, links and short snippets."""

    query: str = Field(
        min_length=2,
        max_length=300,
        description="What to search for, e.g. 'junior Python developer FastAPI'.",
    )
    location: str | None = Field(
        default=None, max_length=100, description="City, country or 'remote'."
    )
    max_results: int = Field(default=5, ge=1, le=10)
    time_range: Literal["day", "week", "month", "year"] | None = Field(
        default="month", description="Only return pages published in this period."
    )
    include_domains: list[str] | None = Field(
        default=None,
        max_length=10,
        description="Restrict to these sites, e.g. ['linkedin.com', 'ejobs.ro'].",
    )


def _default_client() -> SearchClient:
    key = get_settings().tavily_api_key.get_secret_value()
    if not key:
        raise ToolError("TAVILY_API_KEY is not set in .env.")
    return TavilyClient(api_key=key)


def search_jobs(
    args: SearchJobsArgs, client: SearchClient | None = None
) -> list[JobResult] | str:
    """Job postings, or a sentence saying that there are none."""
    client = client or _default_client()
    query = f"{args.query} job opening"
    if args.location:
        query += f" in {args.location}"

    try:
        response = client.search(
            query,
            # Ask for more than we need, because the filter below drops some. Same price.
            max_results=args.max_results * 2,
            time_range=args.time_range,
            include_domains=args.include_domains,
            search_depth="basic",  # 1 credit; "advanced" costs 2
        )
    except (tavily_errors.InvalidAPIKeyError, tavily_errors.MissingAPIKeyError) as e:
        raise ToolError("Tavily API key is invalid or missing.") from e
    except tavily_errors.UsageLimitExceededError as e:
        raise ToolError("Tavily free-tier quota is used up for this month.") from e
    except Exception as e:  # network errors, timeouts, bad requests
        raise ToolError(f"Web search failed: {type(e).__name__}: {e}") from e

    found = [r for r in response.get("results", []) if r.get("url")]
    postings = [r for r in found if is_posting(r["url"], r.get("title") or "")]
    if not postings:
        return (
            f"No relevant postings found. Pages found: {len(found)}, all of them social media "
            "posts or generic listing pages."
            if found
            else "No relevant postings found: the search returned nothing."
        )
    return [
        JobResult(
            title=r.get("title") or "(untitled)",
            url=r["url"],
            snippet=(r.get("content") or "")[:MAX_SNIPPET_CHARS],
            score=r.get("score"),
        )
        for r in postings[: args.max_results]
    ]
