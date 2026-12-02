"""The Gemini call used by the graph's agent node: retries, circuit breakers, fallback.

Free-tier Gemini often answers 503 (overloaded) or 429 (rate limit):
  - 503 may be over in a second: retry the same model up to `max_attempts` times, with
    exponential backoff + jitter. If all attempts fail, open the model's circuit.
  - 429 means our quota is used up, and retrying only wastes time: open the circuit at
    once, for as long as Google asks (RetryInfo) or the default cooldown.
Then the fallback model gets its turn. While a model's circuit is open, later calls skip it
without waiting; after the cooldown, one trial call checks whether it recovered.

The last model in the chain is never skipped: if its circuit is open too, it gets a single
attempt, because there is nothing better left to try.

Any other error (400 bad request, 401 bad key...) is raised immediately.

Note: the google-genai SDK does not retry by default (no `retry_options` set), so these
retries don't stack on top of hidden ones.
"""

import logging
import random
import time
from collections.abc import Callable
from typing import Any

from google.genai import errors, types

from app.graph.circuit import CircuitBreaker, State

log = logging.getLogger("graph.llm")

RATE_LIMITED = 429
OVERLOADED = 503


def retry_delay(error: errors.APIError) -> float | None:
    """Seconds Google asks us to wait, from the error's RetryInfo ("retryDelay": "37s")."""
    body = error.details if isinstance(error.details, dict) else {}
    info = body.get("error", body)
    details = info.get("details") if isinstance(info, dict) else None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and "retryDelay" in detail:
            try:
                return max(0.0, float(str(detail["retryDelay"]).removesuffix("s")))
            except ValueError:
                return None
    return None


class GeminiCaller:
    """Calls Gemini with retries and a fallback model; reports which model answered."""

    def __init__(
        self,
        client: Any,
        model: str,
        fallback_model: str | None = None,
        *,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 20.0,
        cooldown: float = 300.0,
        sleep: Callable[[float], None] = time.sleep,  # tests pass fakes: no real waiting
        rand: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.models = [model]
        if fallback_model and fallback_model != model:
            self.models.append(fallback_model)
        self.circuits = {m: CircuitBreaker(m, cooldown, clock) for m in self.models}
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleep = sleep
        self.rand = rand

    def backoff(self, attempt: int) -> float:
        """Wait before retry number `attempt` (1, 2, ...): ~1s, ~2s, ~4s... capped.

        "Equal jitter": half the delay is fixed, half is random. The random part spreads
        out clients that failed at the same moment, so they don't all retry together;
        the fixed part guarantees we actually wait.
        """
        cap = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return cap / 2 + self.rand() * cap / 2

    def generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> tuple[types.GenerateContentResponse, str]:
        last_error: errors.APIError | None = None
        for i, model in enumerate(self.models):
            next_model = self.models[i + 1] if i + 1 < len(self.models) else None
            circuit = self.circuits[model]
            state = circuit.allow()
            if state is State.OPEN and next_model:
                log.info("skipping %s (circuit open), using %s", model, next_model)
                continue

            # Retries only make sense for a model we believe is healthy
            attempts = self.max_attempts if state is State.CLOSED else 1
            try:
                return self._call(model, attempts, contents, config), model
            except errors.APIError as e:
                if e.code not in (RATE_LIMITED, OVERLOADED):
                    raise
                last_error = e
                if next_model:
                    log.warning("falling back from %s to %s", model, next_model)
            finally:
                if state is State.HALF_OPEN:
                    circuit.end_trial()

        assert last_error is not None  # the last model is always tried
        raise last_error

    def _call(
        self,
        model: str,
        attempts: int,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        """Call one model, retrying 503s, and report the outcome to its circuit breaker."""
        circuit = self.circuits[model]
        for attempt in range(1, attempts + 1):
            try:
                response = self.client.models.generate_content(
                    model=model, contents=contents, config=config
                )
            except errors.APIError as e:
                if e.code == RATE_LIMITED:
                    log.warning("%s returned 429 (rate limit); not retrying it", model)
                    circuit.failure(retry_delay(e))
                    raise
                if e.code != OVERLOADED:
                    raise
                if attempt == attempts:
                    log.warning("%s returned 503 (attempt %d/%d)", model, attempt, attempts)
                    circuit.failure()
                    raise
                delay = self.backoff(attempt)
                log.warning(
                    "%s returned 503 (attempt %d/%d); retrying in %.1fs",
                    model, attempt, attempts, delay,
                )  # fmt: skip
                self.sleep(delay)
            else:
                circuit.success()
                if attempt > 1:
                    log.info("%s succeeded on attempt %d", model, attempt)
                return response
        raise AssertionError("unreachable: the last attempt returns or raises")
