"""Circuit breaker: stop calling a model that is known to be failing.

        failure                  cooldown over
CLOSED ─────────▶ OPEN ─────────────────────────▶ HALF_OPEN (one trial call)
   ▲               ▲                                  │    │
   │               └───────── trial fails ────────────┘    │
   └───────────────────────── trial succeeds ──────────────┘

State lives in memory: it is shared by all requests of this process and lost on restart.
"""

import logging
import threading
import time
from collections.abc import Callable
from enum import Enum

log = logging.getLogger("graph.circuit")


class State(Enum):
    CLOSED = "closed"  # normal: calls go through
    OPEN = "open"  # failing: skip this model
    HALF_OPEN = "half-open"  # one trial call is running


class CircuitBreaker:
    """Thread-safe: FastAPI runs requests in parallel threads that share one breaker."""

    def __init__(
        self,
        name: str,
        cooldown: float = 300.0,
        clock: Callable[[], float] = time.monotonic,  # unaffected by system clock changes
    ):
        self.name = name
        self.cooldown = cooldown
        self._clock = clock
        self._lock = threading.Lock()
        self._state = State.CLOSED
        self._open_until = 0.0

    def allow(self) -> State:
        """Ask before calling. CLOSED: go ahead. HALF_OPEN: you have the single trial call
        (finish with `end_trial`). OPEN: skip, also while another thread runs the trial."""
        with self._lock:
            if self._state is State.OPEN and self._clock() >= self._open_until:
                self._set(State.HALF_OPEN, "cooldown over, allowing one trial call")
                return State.HALF_OPEN
            return State.CLOSED if self._state is State.CLOSED else State.OPEN

    def success(self) -> None:
        with self._lock:
            self._open_until = 0.0
            self._set(State.CLOSED, "call succeeded")

    def failure(self, cooldown: float | None = None) -> None:
        """Open the circuit for `cooldown` seconds (default: the configured cooldown)."""
        seconds = self.cooldown if cooldown is None else cooldown
        with self._lock:
            # max: a late failure from another thread must not shorten a longer cooldown
            self._open_until = max(self._open_until, self._clock() + seconds)
            self._set(State.OPEN, f"skipping it for {self._open_until - self._clock():.0f}s")

    def end_trial(self) -> None:
        """Call when a trial is over. If it gave no verdict (e.g. a 400 or a network error),
        go back to OPEN with the cooldown already over, so the next call is a new trial."""
        with self._lock:
            if self._state is State.HALF_OPEN:
                self._set(State.OPEN, "trial was inconclusive, next call tries again")

    def _set(self, new: State, reason: str) -> None:
        if new is not self._state:
            level = logging.INFO if new is State.CLOSED else logging.WARNING
            log.log(level, "circuit %s: %s -> %s (%s)",
                    self.name, self._state.value, new.value, reason)  # fmt: skip
            self._state = new
