"""Small concurrency primitives used by the parallel pipeline stages.

Currently exposes:

- ``TokenBucket`` — a thread-safe rate limiter that enforces a strict
  tokens-per-second cap across any number of caller threads.

The token bucket is used by ``run_enrich`` to keep Crossref outbound
traffic under the documented ``10 req/s`` single-DOI limit, on top of
the existing in-flight concurrency semaphore.
"""

from __future__ import annotations

import threading
import time
from typing import Optional


class TokenBucket:
    """Classic lazy-refill token bucket, safe for concurrent callers.

    - ``rate_per_sec`` tokens are added to the bucket per wall-clock
      second, clipped at ``burst`` (default: equal to ``rate_per_sec``).
    - ``acquire(n)`` blocks until ``n`` tokens are available and then
      consumes them.
    - Refill is computed lazily on every ``acquire`` — no background
      thread. This keeps the implementation trivial and avoids adding
      another thing that needs to shut down cleanly on SIGINT.
    - The internal lock is held only for the token accounting; the
      ``time.sleep`` that waits out a deficit runs **outside** the
      lock so other threads can still observe refills.

    Thread-safety: two callers racing an ``acquire`` are serialized by
    ``threading.Lock`` — exactly one updates ``_tokens`` at a time. If
    the second caller still can't satisfy its request after the first
    returns, it re-enters the wait loop (because another thread might
    have consumed tokens in between).
    """

    def __init__(
        self,
        rate_per_sec: float,
        *,
        burst: Optional[float] = None,
        monotonic=time.monotonic,
        sleep=time.sleep,
    ):
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")
        self._rate = float(rate_per_sec)
        self._capacity = float(burst if burst is not None else rate_per_sec)
        if self._capacity < 1:
            # A capacity below 1 token would make every acquire block
            # on the refill even when the bucket is full; forbid it.
            raise ValueError(
                f"burst must be >= 1, got {self._capacity}"
            )
        self._tokens = self._capacity  # buckets start full
        self._last = monotonic()
        self._lock = threading.Lock()
        self._monotonic = monotonic
        self._sleep = sleep

    @property
    def rate_per_sec(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def _refill_locked(self) -> None:
        now = self._monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(
                self._capacity, self._tokens + elapsed * self._rate
            )
            self._last = now

    def acquire(self, n: float = 1.0) -> None:
        """Block until ``n`` tokens are available, then consume them.

        ``n`` must not exceed the bucket capacity — otherwise the
        caller would wait forever (the bucket never holds more than
        ``burst`` tokens). ``ValueError`` is raised in that case.
        """
        if n <= 0:
            return
        if n > self._capacity:
            raise ValueError(
                f"requested {n} tokens exceeds bucket capacity {self._capacity}"
            )
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= n:
                    self._tokens -= n
                    return
                deficit = n - self._tokens
                wait = deficit / self._rate
            # Sleep OUTSIDE the lock so other threads can refill /
            # acquire while we wait.
            self._sleep(wait)

    def try_acquire(self, n: float = 1.0) -> bool:
        """Non-blocking acquire. Returns ``True`` if the tokens were
        consumed, ``False`` if insufficient tokens are currently
        available. Useful for tests and for callers that want to skip
        rather than wait.
        """
        if n <= 0:
            return True
        if n > self._capacity:
            return False
        with self._lock:
            self._refill_locked()
            if self._tokens >= n:
                self._tokens -= n
                return True
            return False
