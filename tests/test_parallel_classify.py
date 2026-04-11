"""Parallel classification tests.

These tests swap the real ``Classifier`` for a thread-safe fake so we
don't touch a real GPT endpoint, then exercise the ThreadPoolExecutor
path end-to-end: worker claims, shared semaphore, idempotent writes,
interruption, and resumability.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from plp import db, pipeline
from plp.classifier import ClassifierInputs
from plp.config import Config
from plp.models import Classification, PaperRecord


class _ThreadSafeFakeClassifier:
    """Mimics ``plp.classifier.Classifier`` for parallel-run tests.

    Thread-safe counters so we can assert exactly how many calls fired.
    Optional ``fail_ids`` / ``sleep`` / ``barrier`` hooks for specific
    tests.
    """

    instances: list["_ThreadSafeFakeClassifier"] = []

    def __init__(
        self,
        cfg,
        *,
        taxonomy,
        api_key,
        http_client=None,
        fail_ids: set[str] | None = None,
        sleep: float = 0.0,
        barrier: threading.Barrier | None = None,
    ):
        self.cfg = cfg
        self.taxonomy = taxonomy
        self.api_key = api_key
        self._lock = threading.Lock()
        self.calls = 0
        self.call_log: list[ClassifierInputs] = []
        self.fail_titles: set[str] = fail_ids or set()
        self.sleep = sleep
        self.barrier = barrier
        _ThreadSafeFakeClassifier.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def close(self):
        pass

    def classify(self, inputs: ClassifierInputs):
        with self._lock:
            self.calls += 1
            self.call_log.append(inputs)
        if self.barrier is not None:
            self.barrier.wait(timeout=5.0)
        if self.sleep:
            time.sleep(self.sleep)
        if inputs.normalized_title in self.fail_titles:
            return None, "forced failure"
        return (
            Classification(
                topic="type-systems",
                secondary_topics=[],
                confidence=0.9,
                reason="fake",
                keywords=[],
            ),
            None,
        )


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "parallel.sqlite")
    yield c
    c.close()


def _insert_papers(conn, n: int) -> list[int]:
    ids = []
    for i in range(n):
        pid, _ = db.upsert_paper(
            conn,
            PaperRecord(
                title=f"Paper {i}",
                year=2024,
                doi=f"10.1/p{i}",
                sources=["t"],
            ),
        )
        ids.append(pid)
    return ids


def _make_cfg(workers: int = 4, inflight: int = 4) -> Config:
    cfg = Config()
    cfg.classifier.api_key = "fake"
    cfg.classifier.max_workers = workers
    cfg.classifier.max_inflight_requests = inflight
    cfg.classifier.lease_timeout_seconds = 60
    return cfg


# ---------------------------------------------------------------------------


def test_parallel_classify_processes_every_paper_exactly_once(conn, monkeypatch):
    """N workers × M papers: each paper ends up classified, no
    duplicate GPT calls (because claims prevent collisions)."""
    N_PAPERS = 10
    N_WORKERS = 4

    _ThreadSafeFakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _ThreadSafeFakeClassifier)

    _insert_papers(conn, N_PAPERS)
    cfg = _make_cfg(workers=N_WORKERS, inflight=N_WORKERS)

    out = pipeline.run_classify(conn, cfg)
    assert out["classified"] == N_PAPERS
    assert out["failed"] == 0
    assert out["workers"] == N_WORKERS

    # The fake classifier was called exactly N_PAPERS times (no wasted
    # work from duplicate claims because each paper is claimed once
    # by exactly one worker).
    fake = _ThreadSafeFakeClassifier.instances[-1]
    assert fake.calls == N_PAPERS

    # Every paper has a topic + a stored input hash.
    rows = conn.execute(
        "SELECT topic, classification_input_hash FROM papers"
    ).fetchall()
    assert len(rows) == N_PAPERS
    for r in rows:
        assert r["topic"] == "type-systems"
        assert r["classification_input_hash"] is not None


def test_parallel_classify_idempotent_on_rerun(conn, monkeypatch):
    """Second run with unchanged inputs does no work."""
    _ThreadSafeFakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _ThreadSafeFakeClassifier)

    _insert_papers(conn, 5)
    cfg = _make_cfg(workers=3, inflight=3)

    pipeline.run_classify(conn, cfg)
    calls_after_first = _ThreadSafeFakeClassifier.instances[-1].calls
    assert calls_after_first == 5

    out2 = pipeline.run_classify(conn, cfg)
    assert out2["classified"] == 0
    # The second run shouldn't even have a Classifier instance created
    # if there's no pending work — the loop exits before constructing one.
    # If it *did* create one, calls should be 0.
    if len(_ThreadSafeFakeClassifier.instances) > 1:
        assert _ThreadSafeFakeClassifier.instances[-1].calls == 0


def test_parallel_classify_force_reclassifies_everything(conn, monkeypatch):
    _ThreadSafeFakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _ThreadSafeFakeClassifier)

    _insert_papers(conn, 4)
    cfg = _make_cfg(workers=4, inflight=4)

    pipeline.run_classify(conn, cfg)
    out = pipeline.run_classify(conn, cfg, force=True)
    assert out["classified"] == 4
    # Latest instance made 4 fresh calls.
    assert _ThreadSafeFakeClassifier.instances[-1].calls == 4


def test_parallel_classify_records_failures_per_paper(conn, monkeypatch):
    """One bad paper doesn't poison the whole run."""
    _ThreadSafeFakeClassifier.instances.clear()

    class _FailingFake(_ThreadSafeFakeClassifier):
        def __init__(self, *a, **kw):
            kw["fail_ids"] = {"paper 2"}
            super().__init__(*a, **kw)

    monkeypatch.setattr(pipeline, "Classifier", _FailingFake)

    _insert_papers(conn, 5)
    cfg = _make_cfg(workers=4, inflight=4)
    out = pipeline.run_classify(conn, cfg)
    # 4 successes, 1 failure.
    assert out["classified"] == 4
    assert out["failed"] == 1
    # The failed paper should have an error recorded but no topic.
    row = conn.execute(
        "SELECT topic, classification_error FROM papers WHERE title='Paper 2'"
    ).fetchone()
    assert row["topic"] is None
    assert row["classification_error"]


def test_parallel_classify_honors_stop_flag(conn, monkeypatch):
    """Stop flag flipped mid-run halts further work; committed results
    remain durable; unfinished papers stay unclassified."""
    _ThreadSafeFakeClassifier.instances.clear()

    stop_flag = pipeline.StopFlag()

    # Barrier (count=2) makes each call wait until its paired "stop trigger"
    # thread fires. We'll use the barrier as a coordination point:
    # the fake sleeps for 0.05s inside classify so the main thread
    # can set the stop flag after a few calls complete.
    class _SlowFake(_ThreadSafeFakeClassifier):
        def __init__(self, *a, **kw):
            kw["sleep"] = 0.05
            super().__init__(*a, **kw)

    monkeypatch.setattr(pipeline, "Classifier", _SlowFake)

    _insert_papers(conn, 30)
    cfg = _make_cfg(workers=2, inflight=2)
    # Keep lease long enough that nothing expires mid-test.
    cfg.classifier.lease_timeout_seconds = 60

    # Arm a timer thread to set the stop flag after a short delay.
    def _flip():
        time.sleep(0.15)
        stop_flag.set()

    trip = threading.Thread(target=_flip, daemon=True)
    trip.start()

    out = pipeline.run_classify(conn, cfg, stop_flag=stop_flag)
    trip.join(timeout=2.0)

    classified = out["classified"]
    stopped = out.get("stopped", 0)
    # We expect some work done (at least a few) and some stopped.
    # Under thread scheduling variance we can't assert exact numbers,
    # but the sum of classified + failed + fresh + busy + stopped +
    # gone must account for every pending paper.
    total_accounted = (
        out.get("classified", 0)
        + out.get("failed", 0)
        + out.get("fresh", 0)
        + out.get("busy", 0)
        + out.get("stopped", 0)
        + out.get("gone", 0)
    )
    assert total_accounted == out["pending"] == 30
    # Some papers should have been processed before the stop.
    assert classified >= 1
    # Some papers should have been skipped by the stop flag.
    assert stopped >= 1

    # All committed classifications are durable.
    committed = conn.execute(
        "SELECT COUNT(*) FROM papers WHERE topic IS NOT NULL"
    ).fetchone()[0]
    assert committed == classified


def test_parallel_classify_resumes_after_interruption(conn, monkeypatch):
    """After an interrupted run, a follow-up run classifies the rest."""
    _ThreadSafeFakeClassifier.instances.clear()

    class _SlowFake(_ThreadSafeFakeClassifier):
        def __init__(self, *a, **kw):
            kw["sleep"] = 0.02
            super().__init__(*a, **kw)

    monkeypatch.setattr(pipeline, "Classifier", _SlowFake)

    _insert_papers(conn, 20)
    cfg = _make_cfg(workers=2, inflight=2)
    cfg.classifier.lease_timeout_seconds = 60

    stop = pipeline.StopFlag()

    def _flip():
        time.sleep(0.08)
        stop.set()

    t = threading.Thread(target=_flip, daemon=True)
    t.start()
    out1 = pipeline.run_classify(conn, cfg, stop_flag=stop)
    t.join(timeout=2.0)

    committed_1 = out1["classified"]
    assert committed_1 < 20  # we interrupted before completion

    # Second run with a fresh (unset) stop flag finishes the job.
    out2 = pipeline.run_classify(conn, cfg)
    committed_total = conn.execute(
        "SELECT COUNT(*) FROM papers WHERE topic IS NOT NULL"
    ).fetchone()[0]
    assert committed_total == 20
    # Second run only had to process what wasn't done yet.
    assert out2["classified"] == 20 - committed_1
