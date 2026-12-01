"""The Gemini call used by the graph's agent node: retries + model fallback.

Free-tier Gemini often answers 429 (rate limit) or 503 (model overloaded). Both are
temporary, so we:
  1. retry the primary model up to `max_attempts` times, waiting longer each time
     (exponential backoff) plus a random amount (jitter);
  2. if it still fails, try the fallback model the same way;
  3. if that fails too, raise the last error (the API turns it into a 429/502).
Any other error (400 bad request, 401 bad key...) is raised immediately: retrying
can't fix it.

Note: the google-genai SDK does not retry by default (no `retry_options` set), so these
retries don't stack on top of hidden ones.
"""

import logging
import random
import time
from collections.abc import Callable
from typing import Any

from google.genai import errors, types

log = logging.getLogger("graph.llm")

RETRYABLE_CODES = {429, 503}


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
        sleep: Callable[[float], None] = time.sleep,  # tests pass a fake: no real waiting
        rand: Callable[[], float] = random.random,
    ):
        self.client = client
        self.model = model
        self.fallback_model = fallback_model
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
        models = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            models.append(self.fallback_model)

        last_error: errors.APIError | None = None
        for i, model in enumerate(models):
            if i > 0:
                log.warning("falling back from %s to %s", models[i - 1], model)
            for attempt in range(1, self.max_attempts + 1):
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=contents, config=config
                    )
                    if i > 0 or attempt > 1:
                        log.info("%s succeeded on attempt %d", model, attempt)
                    return response, model
                except errors.APIError as e:
                    if e.code not in RETRYABLE_CODES:
                        raise
                    last_error = e
                    if attempt == self.max_attempts:
                        log.warning("%s failed %d times (last: %s)", model, attempt, e.code)
                        break
                    delay = self.backoff(attempt)
                    log.warning(
                        "%s returned %s (attempt %d/%d); retrying in %.1fs",
                        model, e.code, attempt, self.max_attempts, delay,
                    )
                    self.sleep(delay)

        assert last_error is not None
        raise last_error
