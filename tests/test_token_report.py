import pytest
from google.genai import errors

from app.graph.llm import GeminiCaller
from app.rag.token_report import RAG_TOOLS, measure, measure_with_patience, variants
from tests.fakes import FakeGemini, call, text


def test_variants_differ_only_in_rag_tools_and_prompt():
    (before_prompt, before), (after_prompt, after) = variants().values()
    assert set(after) - set(before) == RAG_TOOLS
    assert "search_cv" not in before_prompt
    assert "search_cv" in after_prompt


def test_measure_returns_usage_and_saves_nothing():
    fake = FakeGemini(call("write_cover_letter", filename="../x.md", content="hi"), text("done"))
    prompt, tools = variants()["after"]
    result = measure(GeminiCaller(fake, "fake"), prompt, tools)
    # The real tool rejects "../x.md"; the stub reports success without touching the disk
    assert result["tools"] == ["write_cover_letter"]
    assert fake.sent[1][2].parts[0].function_response.response == {"result": "Saved cover letter."}
    assert (result["input"], result["output"], result["total"]) == (10, 5, 15)


def rate_limited(delay: str) -> errors.APIError:
    return errors.ClientError(429, {"error": {"code": 429, "details": [{"retryDelay": delay}]}})


def test_waits_for_the_minute_limit_but_not_for_the_daily_one():
    prompt, tools = variants()["after"]
    waits: list[float] = []

    fake = FakeGemini(rate_limited("30s"), text("done"))
    result = measure_with_patience(GeminiCaller(fake, "fake"), prompt, tools, waits.append)
    assert result["steps"] == 1
    assert waits == [31]

    with pytest.raises(errors.APIError):
        fake = FakeGemini(rate_limited("80000s"))
        measure_with_patience(GeminiCaller(fake, "fake"), prompt, tools, waits.append)
    assert waits == [31]
