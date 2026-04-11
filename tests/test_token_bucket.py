"""Unit tests for ``plp.concurrency.TokenBucket``.

We inject a fake clock via the ``monotonic`` + ``sleep`` hooks on the
constructor so tests run in ~milliseconds and aren't flaky under CI
scheduling variance. A separate stress test uses a real clock with a
generous tolerance to catch threading bugs that mock clocks can hide.
"""

from __future__ import annotations

import threading
import time

import pytest

from plp.concurrency import TokenBucket


# ---------------------------------------------------------------------------
# helpers


class _FakeClock:
    """Advance-on-demand monotonic clock with a drop-in ``sleep``.

    ``sleep(x)`` simply advances the clock by ``x`` instead of
    blocking. This keeps the tests deterministic and instantaneous.
    """

    def __init__(self, start: float = 1000.0):
        self.now = float(start)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.now += seconds


# ---------------------------------------------------------------------------
# constructor validation


def test_rate_must_be_positive():
    with pytest.raises(ValueError):
        TokenBucket(0.0)
    with pytest.raises(ValueError):
        TokenBucket(-1.0)


def test_burst_must_be_at_least_one():
    with pytest.raises(ValueError):
        TokenBucket(10.0, burst=0.5)


# ---------------------------------------------------------------------------
# behavioral unit tests with a fake clock


def test_new_bucket_starts_full():
    clk = _FakeClock()
    b = TokenBucket(5.0, burst=5, monotonic=clk.monotonic, sleep=clk.sleep)
    # Consume the full burst without waiting.
    start = clk.now
    for _ in range(5):
        b.acquire()
    assert clk.now == start  # no sleep occurred


def test_exhausted_bucket_blocks_for_deficit_duration():
    clk = _FakeClock()
    b = TokenBucket(10.0, burst=10, monotonic=clk.monotonic, sleep=clk.sleep)
    # Drain the bucket.
    for _ in range(10):
        b.acquire()
    # Next acquire needs 1 token; at 10 tokens/sec, deficit = 0.1s.
    start = clk.now
    b.acquire()
    # Fake clock advanced by exactly the computed wait (0.1s).
    assert clk.now == pytest.approx(start + 0.1, abs=1e-9)


def test_refill_respects_capacity():
    clk = _FakeClock()
    b = TokenBucket(10.0, burst=10, monotonic=clk.monotonic, sleep=clk.sleep)
    # Drain.
    for _ in range(10):
        b.acquire()
    # Wait "5 seconds" — would add 50 tokens if uncapped, but capacity is 10.
    clk.sleep(5.0)
    # Drain again; should succeed for exactly capacity tokens.
    drained_fast = 0
    for _ in range(10):
        start = clk.now
        b.acquire()
        if clk.now == start:
            drained_fast += 1
    assert drained_fast == 10  # every acquire hit a full bucket
    # Next acquire has to wait again.
    start = clk.now
    b.acquire()
    assert clk.now > start


def test_try_acquire_nonblocking():
    clk = _FakeClock()
    b = TokenBucket(10.0, burst=10, monotonic=clk.monotonic, sleep=clk.sleep)
    # Drain the bucket.
    assert b.try_acquire(10) is True
    # Bucket empty — non-blocking acquire returns False.
    assert b.try_acquire(1) is False
    # Advance 0.2s → 2 tokens refill → one acquire succeeds.
    clk.sleep(0.2)
    assert b.try_acquire(1) is True
    assert b.try_acquire(1) is True
    assert b.try_acquire(1) is False


def test_acquire_more_than_capacity_raises():
    clk = _FakeClock()
    b = TokenBucket(10.0, burst=10, monotonic=clk.monotonic, sleep=clk.sleep)
    with pytest.raises(ValueError):
        b.acquire(11)


# ---------------------------------------------------------------------------
# concurrency: multiple threads respect the same bucket


def test_concurrent_threads_respect_rate_cap():
    """Eight threads each making 10 acquires against a 20 rps bucket
    must take at least ~(8*10 - burst) / 20 seconds total, measured
    with a real clock. We allow a 30% tolerance for scheduling jitter.
    """
    bucket = TokenBucket(rate_per_sec=20.0, burst=5)
    N_THREADS = 8
    PER_THREAD = 10
    total = N_THREADS * PER_THREAD

    barrier = threading.Barrier(N_THREADS)
    start_wall: list[float] = []
    end_wall: list[float] = []

    def _worker():
        barrier.wait()
        with threading.Lock():
            pass  # no-op, release barrier promptly
        t0 = time.monotonic()
        for _ in range(PER_THREAD):
            bucket.acquire()
        end_wall.append(time.monotonic())
        start_wall.append(t0)

    threads = [threading.Thread(target=_worker) for _ in range(N_THREADS)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - start

    # Theoretical minimum after the initial burst:
    #   burst = 5 tokens consumed instantly
    #   remaining = total - burst = 75 tokens at 20/s = 3.75 s
    expected_min = (total - bucket.capacity) / bucket.rate_per_sec
    assert elapsed >= expected_min * 0.85, (
        f"elapsed={elapsed:.3f}s below expected_min={expected_min:.3f}s"
    )


def test_concurrent_try_acquire_never_double_consumes():
    """Race many threads against try_acquire; the sum of ``True``
    returns must never exceed the initial capacity. This is the
    single most important invariant of the bucket under contention.
    """
    CAPACITY = 100
    bucket = TokenBucket(rate_per_sec=1.0, burst=CAPACITY)
    successes = [0]
    lock = threading.Lock()

    def _worker():
        # Each worker bangs try_acquire repeatedly until it fails.
        while True:
            if bucket.try_acquire(1):
                with lock:
                    successes[0] += 1
            else:
                return

    threads = [threading.Thread(target=_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Starting from a full bucket of CAPACITY tokens and a refill
    # rate of 1/s across a run that takes <<1s, no more than
    # CAPACITY + 1 successes should ever be observed.
    assert successes[0] <= CAPACITY + 1
