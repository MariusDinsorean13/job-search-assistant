"""Circuit breaker tests with a fake clock: time moves only when a test says so."""

import logging
import threading

import pytest
from google.genai import errors

from app.graph.circuit import CircuitBreaker, State
from app.graph.llm import GeminiCaller, retry_delay
from tests.fakes import FakeGemini, text
from tests.test_llm_retry import CONFIG, bad_request, overloaded, rate_limited


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(*replies, fallback: str | None = "lite"):
    fake, clock, waits = FakeGemini(*replies), FakeClock(), []
    caller = GeminiCaller(fake, "main", fallback, cooldown=300, sleep=waits.append, clock=clock)

    def ask() -> list[str]:
        """One generate() call; returns the models it called, in order."""
        before = len(fake.models_called)
        caller.generate([], CONFIG)
        return fake.models_called[before:]

    return ask, clock, waits, caller


FAIL_503 = [overloaded, overloaded, overloaded]


def opened(*replies, **kwargs):
    """A caller whose "main" circuit was just opened by three 503s."""
    ask, clock, waits, caller = make(*[f() for f in FAIL_503], text("lite"), *replies, **kwargs)
    assert ask() == ["main", "main", "main", "lite"]
    waits.clear()
    return ask, clock, waits, caller


# ---------- 503: open, skip, half-open, recover ----------


def test_open_circuit_skips_primary_without_waiting():
    ask, clock, waits, _ = opened(text("a"), text("b"))
    assert ask() == ["lite"]
    clock.now += 299
    assert ask() == ["lite"]
    assert waits == []


def test_successful_trial_closes_the_circuit(caplog):
    with caplog.at_level(logging.INFO, logger="graph.circuit"):
        ask, clock, _, _ = opened(text("trial"), overloaded(), text("retried"))
        clock.now += 300
        assert ask() == ["main"]
        assert ask() == ["main", "main"]  # closed again: normal retries are back
    for change in ("closed -> open", "open -> half-open", "half-open -> closed"):
        assert f"circuit main: {change}" in caplog.text


def test_failed_trial_is_not_retried_and_reopens_for_a_full_cooldown():
    ask, clock, waits, _ = opened(overloaded(), text("a"), text("b"), text("recovered"))
    clock.now += 300
    assert ask() == ["main", "lite"]
    assert waits == []
    clock.now += 299
    assert ask() == ["lite"]
    clock.now += 1
    assert ask() == ["main"]


@pytest.mark.parametrize("error", [bad_request(), ConnectionError("network")])
def test_inconclusive_trial_does_not_block_the_circuit_forever(error):
    ask, clock, _, _ = opened(error, text("recovered"))
    clock.now += 300
    with pytest.raises(type(error)):
        ask()
    assert ask() == ["main"]  # next call gets a new trial


# ---------- 429 ----------


def rate_limited_for(delay: str) -> errors.APIError:
    info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}
    return errors.ClientError(
        429, {"error": {"code": 429, "message": "quota", "details": [{"@type": "x"}, info]}}
    )


@pytest.mark.parametrize(
    "error, cooldown", [(rate_limited_for("37.5s"), 37.5), (rate_limited(), 300)]
)
def test_429_goes_straight_to_fallback_and_sets_the_cooldown(error, cooldown):
    ask, clock, waits, _ = make(error, text("a"), text("b"), text("main is back"))
    assert ask() == ["main", "lite"]
    assert waits == []
    clock.now += cooldown - 0.5
    assert ask() == ["lite"]
    clock.now += 0.5
    assert ask() == ["main"]


def test_429_after_a_503_stops_the_retries():
    ask, _, waits, _ = make(overloaded(), rate_limited(), text("a"))
    assert ask() == ["main", "main", "lite"]
    assert len(waits) == 1


def test_retry_delay_ignores_missing_or_odd_values():
    assert retry_delay(rate_limited_for("12s")) == 12
    assert retry_delay(rate_limited()) is None
    assert retry_delay(rate_limited_for("soon")) is None
    assert retry_delay(errors.ClientError(429, ["not", "a dict"])) is None


# ---------- the last model is never skipped ----------


def test_when_every_circuit_is_open_the_last_model_gets_one_attempt():
    ask, _, waits, caller = make(*[overloaded() for _ in range(7)], text("lite recovered"))
    with pytest.raises(errors.APIError):
        ask()  # 3x main, 3x lite: both circuits open
    waits.clear()
    with pytest.raises(errors.APIError):
        ask()
    assert caller.client.models_called[6:] == ["lite"]
    assert ask() == ["lite"]
    assert waits == []


# ---------- thread safety ----------


def test_only_one_thread_gets_the_trial():
    clock = FakeClock()
    circuit = CircuitBreaker("m", cooldown=10, clock=clock)
    circuit.failure()
    clock.now += 10

    barrier = threading.Barrier(20)
    results: list[State] = []

    def worker():
        barrier.wait()
        results.append(circuit.allow())

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count(State.HALF_OPEN) == 1
    assert results.count(State.OPEN) == 19


def test_late_failure_does_not_shorten_a_longer_cooldown():
    clock = FakeClock()
    circuit = CircuitBreaker("m", cooldown=10, clock=clock)
    circuit.failure(3600)
    circuit.failure()
    clock.now += 11
    assert circuit.allow() is State.OPEN
