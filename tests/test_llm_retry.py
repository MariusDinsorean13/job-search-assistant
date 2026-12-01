"""Retry/backoff/fallback tests for GeminiCaller. A fake `sleep` records waits instantly."""

import logging

import pytest
from google.genai import errors, types

from app.graph.agent import build_graph, new_turn
from app.graph.llm import GeminiCaller
from tests.fakes import FAKE_TOOLS, FakeGemini, text

CONFIG = types.GenerateContentConfig(
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
)


def overloaded() -> errors.APIError:
    return errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}})


def rate_limited() -> errors.APIError:
    return errors.ClientError(429, {"error": {"code": 429, "message": "quota"}})


def bad_request() -> errors.APIError:
    return errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})


def make(fake: FakeGemini, fallback: str | None = "lite", rand: float = 0.5):
    waits: list[float] = []
    caller = GeminiCaller(
        fake, "main", fallback, sleep=waits.append, rand=lambda: rand, base_delay=1.0
    )
    return caller, waits


def test_retries_then_succeeds_on_primary():
    fake = FakeGemini(overloaded(), rate_limited(), text("ok"))
    caller, waits = make(fake)
    response, model = caller.generate([], CONFIG)

    assert response.text == "ok"
    assert model == "main"
    assert fake.models_called == ["main", "main", "main"]
    assert len(waits) == 2
    assert waits[0] < waits[1]  # exponential: ~1s then ~2s


def test_falls_back_after_three_failures(caplog):
    fake = FakeGemini(overloaded(), overloaded(), overloaded(), text("from lite"))
    caller, waits = make(fake)
    with caplog.at_level(logging.WARNING, logger="graph.llm"):
        response, model = caller.generate([], CONFIG)

    assert model == "lite"
    assert fake.models_called == ["main", "main", "main", "lite"]
    assert len(waits) == 2  # no wait before switching models
    log_text = caplog.text
    assert "retrying in" in log_text
    assert "falling back from main to lite" in log_text


def test_raises_last_error_when_everything_fails():
    fake = FakeGemini(*[overloaded() for _ in range(6)])
    caller, _ = make(fake)
    with pytest.raises(errors.APIError) as exc:
        caller.generate([], CONFIG)
    assert exc.value.code == 503
    assert len(fake.models_called) == 6


def test_non_retryable_error_is_raised_immediately():
    fake = FakeGemini(bad_request())
    caller, waits = make(fake)
    with pytest.raises(errors.APIError):
        caller.generate([], CONFIG)
    assert fake.models_called == ["main"]
    assert waits == []


def test_no_fallback_when_it_equals_primary():
    fake = FakeGemini(*[overloaded() for _ in range(3)])
    caller, _ = make(fake, fallback="main")
    with pytest.raises(errors.APIError):
        caller.generate([], CONFIG)
    assert len(fake.models_called) == 3


@pytest.mark.parametrize("attempt, low, high", [(1, 0.5, 1.0), (2, 1.0, 2.0), (3, 2.0, 4.0)])
def test_backoff_doubles_with_jitter_in_range(attempt, low, high):
    lowest = GeminiCaller(None, "m", rand=lambda: 0.0).backoff(attempt)
    highest = GeminiCaller(None, "m", rand=lambda: 1.0).backoff(attempt)
    assert (lowest, highest) == (low, high)


def test_backoff_is_capped():
    assert GeminiCaller(None, "m", max_delay=5, rand=lambda: 1.0).backoff(10) == 5


def test_graph_reports_the_model_that_answered():
    fake = FakeGemini(overloaded(), overloaded(), overloaded(), text("hi"))
    caller, _ = make(fake)
    result = build_graph(caller, tools=FAKE_TOOLS).invoke(new_turn("hello", 5))
    assert result["model_used"] == "lite"
