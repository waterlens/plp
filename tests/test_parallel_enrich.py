"""Parallel Crossref enrichment tests.

We swap the shared ``httpx.Client`` with a fake that returns
deterministic responses and counts calls. The fake is thread-safe.
This exercises the per-paper claim, shared-semaphore rate limiting,
and the per-worker ``CrossrefClient`` wrappers.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from plp import db, pipeline
from plp.config import Config
from plp.models import PaperRecord


# ---------------------------------------------------------------------------
# a minimal httpx-compatible fake


class _FakeResponse:
    def __init__(self, text: str, status_code: int = 200, headers=None):
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}
        self.request = None

    def raise_for_status(self):
        if self.status_code >= 400 and self.status_code != 404:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=None, response=None
            )

    def json(self):
        return json.loads(self.text)


class _FakeHttpClient:
    """Thread-safe fake for ``httpx.Client``.

    Serves pre-canned JSON for any URL, returns 404 for unknowns.
    Tracks concurrent in-flight calls so tests can assert the semaphore
    actually bounds them.
    """

    def __init__(self, route_body: str, delay: float = 0.0):
        self._body = route_body
        self._delay = delay
        self._lock = threading.Lock()
        self.total_calls = 0
        self._inflight = 0
        self.max_observed_inflight = 0
        self.calls: list[tuple[str, str]] = []

    def get(self, url, params=None):
        with self._lock:
            self.total_calls += 1
            self._inflight += 1
            if self._inflight > self.max_observed_inflight:
                self.max_observed_inflight = self._inflight
            self.calls.append(("GET", url))
        try:
            if self._delay:
                time.sleep(self._delay)
            return _FakeResponse(self._body, status_code=200)
        finally:
            with self._lock:
                self._inflight -= 1

    def close(self):
        pass


# ---------------------------------------------------------------------------


_CROSSREF_BODY = json.dumps(
    {
        "status": "ok",
        "message-type": "work",
        "message": {
            "DOI": "10.1145/abcd.1234",
            "URL": "https://doi.org/10.1145/abcd.1234",
            "member": "320",
            "publisher": "Association for Computing Machinery",
            "container-title": ["Proc. ACM Program. Lang."],
            "type": "journal-article",
            "title": ["Example Paper"],
            "issued": {"date-parts": [[2024, 1]]},
            "indexed": {"date-time": "2024-06-01T00:00:00Z"},
            "abstract": "<jats:p>A useful abstract.</jats:p>",
        },
    }
)


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "enrich.sqlite")
    yield c
    c.close()


def _make_cfg(workers=4, inflight=4) -> Config:
    cfg = Config()
    cfg.crossref.enabled = True
    cfg.crossref.enrich_from_doi = True
    cfg.crossref.max_workers = workers
    cfg.crossref.max_inflight_requests = inflight
    cfg.crossref.lease_timeout_seconds = 60
    # Tests don't need the built-in politeness delay — the fake HTTP
    # client is already local.
    cfg.crossref.request_delay_seconds = 0.0
    return cfg


def _insert_papers_with_dois(conn, n: int) -> list[int]:
    ids = []
    for i in range(n):
        pid, _ = db.upsert_paper(
            conn,
            PaperRecord(
                title=f"Paper {i}",
                year=2024,
                doi=f"10.1145/abcd.{i}",
                sources=["dblp"],
            ),
        )
        ids.append(pid)
    return ids


def test_parallel_enrich_runs_and_writes_per_paper(conn, monkeypatch):
    """Every paper ends up with a crossref row; each DOI is fetched
    exactly once (no duplicate work from the claim race)."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    N = 8
    _insert_papers_with_dois(conn, N)
    cfg = _make_cfg(workers=4, inflight=4)

    top = pipeline.run_enrich(conn, cfg, sources=["crossref"])
    out = top["crossref"]
    assert out["status"] == "ok"
    assert out["enriched"] == N
    assert out["failed"] == 0
    assert out["workers"] == 4
    assert fake.total_calls == N

    # Each paper has a crossref_enrichment row with status=enriched.
    rows = conn.execute(
        "SELECT status FROM crossref_enrichment"
    ).fetchall()
    assert len(rows) == N
    assert all(r["status"] == "enriched" for r in rows)

    # Each paper now has a crossref-sourced abstract (none had one before).
    abs_rows = conn.execute(
        "SELECT abstract, abstract_source FROM papers WHERE abstract IS NOT NULL"
    ).fetchall()
    assert len(abs_rows) == N
    for r in abs_rows:
        assert r["abstract"] == "A useful abstract."
        assert r["abstract_source"] == "crossref"


def test_parallel_enrich_respects_inflight_limit(conn, monkeypatch):
    """The global in-flight semaphore bounds concurrent HTTP calls
    regardless of worker count."""
    fake = _FakeHttpClient(_CROSSREF_BODY, delay=0.03)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 20)
    cfg = _make_cfg(workers=8, inflight=2)

    pipeline.run_enrich(conn, cfg, sources=["crossref"])
    # No more than 2 requests in flight simultaneously, despite 8 workers.
    assert fake.max_observed_inflight <= 2


def test_parallel_enrich_idempotent_on_rerun(conn, monkeypatch):
    """Second run with unchanged inputs does no HTTP work."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 5)
    cfg = _make_cfg(workers=3, inflight=3)

    pipeline.run_enrich(conn, cfg, sources=["crossref"])
    first_calls = fake.total_calls
    assert first_calls == 5

    out2 = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    assert out2["enriched"] == 0
    # Second-run main thread recognized all papers as fresh; no new
    # HTTP calls were made.
    assert fake.total_calls == first_calls


def test_parallel_enrich_token_bucket_caps_rate(conn, monkeypatch):
    """With ``max_rps`` set, the total number of requests per wall-
    clock second must never exceed the cap — even when more workers
    than the rate would allow are available."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    # Wrap fake.get to record a timestamp per call for rate analysis.
    real_get = fake.get
    import time

    call_times: list[float] = []
    call_lock = threading.Lock()

    def _timed_get(url, params=None):
        with call_lock:
            call_times.append(time.monotonic())
        return real_get(url, params=params)

    fake.get = _timed_get

    N = 30
    _insert_papers_with_dois(conn, N)
    cfg = _make_cfg(workers=8, inflight=8)
    cfg.crossref.max_rps = 10.0
    cfg.crossref.rps_burst = 10.0

    start = time.monotonic()
    out = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    elapsed = time.monotonic() - start

    assert out["enriched"] == N
    assert fake.total_calls == N
    assert len(call_times) == N

    # Core invariant: no 1-second window contains more than
    # (burst + rate) calls. Sliding window over every call:
    for i, t in enumerate(call_times):
        window = [u for u in call_times if t <= u < t + 1.0]
        assert len(window) <= cfg.crossref.rps_burst + cfg.crossref.max_rps, (
            f"too many calls in 1s window: {len(window)} at call {i}"
        )

    # Steady-state lower bound: we made 30 calls with a burst of 10
    # and refill at 10/s. The first 10 can fire instantly, the next
    # 20 must wait at 10/s = 2s. Expect elapsed >= ~1.8s (with a 10%
    # slack for wall-clock jitter).
    expected_min = (N - cfg.crossref.rps_burst) / cfg.crossref.max_rps
    assert elapsed >= expected_min * 0.9, (
        f"elapsed={elapsed:.3f}s below expected_min={expected_min:.3f}s"
    )


def test_parallel_enrich_max_rps_zero_disables_bucket(conn, monkeypatch):
    """Setting ``max_rps = 0`` disables the token bucket entirely.
    With a fast fake and no bucket, concurrency is purely governed
    by ``max_inflight_requests`` and the run finishes quickly."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 20)
    cfg = _make_cfg(workers=8, inflight=8)
    cfg.crossref.max_rps = 0.0  # disable bucket

    import time

    start = time.monotonic()
    out = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    elapsed = time.monotonic() - start

    assert out["enriched"] == 20
    # With no bucket and fast fake responses, this completes in well
    # under 1 second even with 20 calls.
    assert elapsed < 1.0


def test_is_enrich_fresh_cooldown_rules():
    """Unit test for the pure decision function driving skip logic."""
    from plp.pipeline import _is_enrich_fresh

    # 1. Nothing in the DB → not fresh.
    assert _is_enrich_fresh(None, "hash-a", None) is False

    # 2. Hash mismatch → not fresh.
    class _Row:
        def __init__(self, hash_, status, enriched_at):
            self._d = {
                "input_hash": hash_,
                "status": status,
                "enriched_at": enriched_at,
            }
        def __getitem__(self, k):
            return self._d[k]

    assert (
        _is_enrich_fresh(_Row("hash-a", "enriched", "2026-04-01"), "hash-b", None)
        is False
    )

    # 3. Hash match, terminal statuses → fresh.
    for terminal in ("enriched", "no-doi", "ambiguous"):
        assert (
            _is_enrich_fresh(_Row("h", terminal, "2026-04-01"), "h", None) is True
        ), terminal

    # 4. Hash match, status failed or not-found, no cooldown → not fresh (always retry).
    for retryable in ("failed", "not-found"):
        assert (
            _is_enrich_fresh(_Row("h", retryable, "2026-04-01"), "h", None) is False
        ), retryable

    # 5. Hash match, status failed/not-found, within cooldown → fresh.
    # enriched_at (2026-04-10T13:00) is AFTER cutoff (2026-04-10T12:00)
    for retryable in ("failed", "not-found"):
        assert (
            _is_enrich_fresh(
                _Row("h", retryable, "2026-04-10T13:00:00Z"),
                "h",
                "2026-04-10T12:00:00Z",
            )
            is True
        ), retryable

    # 6. Hash match, status failed/not-found, cooldown elapsed → not fresh (retry).
    # enriched_at (2026-04-10T11:00) is BEFORE cutoff (2026-04-10T12:00)
    for retryable in ("failed", "not-found"):
        assert (
            _is_enrich_fresh(
                _Row("h", retryable, "2026-04-10T11:00:00Z"),
                "h",
                "2026-04-10T12:00:00Z",
            )
            is False
        ), retryable


def test_parallel_enrich_failed_row_in_cooldown_is_skipped(conn, monkeypatch):
    """A stuck ``failed`` row with a recent ``enriched_at`` should NOT
    be retried while the cooldown window is active."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 1)
    # Plant a failed row stamped with NOW (i.e. well within cooldown).
    from plp.sources.dblp.dump import _utcnow
    from plp.sources.crossref import enrichment_input_hash

    paper = conn.execute("SELECT * FROM papers WHERE id=1").fetchone()
    input_hash = enrichment_input_hash(
        doi=paper["doi"],
        title=paper["title"],
        year=paper["year"],
        fallback_enabled=False,
    )
    db.upsert_crossref_enrichment(
        conn,
        paper_id=1,
        doi=paper["doi"],
        work_url=None,
        member=None,
        publisher=None,
        container_title=None,
        type_=None,
        published_date=None,
        crossref_indexed_at=None,
        input_hash=input_hash,
        status="failed",
        note="pretend-429",
    )
    # enriched_at is "now" (just stamped by upsert), so cooldown active.
    cfg = _make_cfg(workers=2, inflight=2)
    cfg.crossref.retry_cooldown_seconds = 3600

    out = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    assert out["enriched"] == 0
    assert out["skipped"] == 1  # stuck failed row was skipped in cooldown
    assert fake.total_calls == 0  # no HTTP call issued

    row = conn.execute(
        "SELECT status FROM crossref_enrichment WHERE paper_id=1"
    ).fetchone()
    assert row["status"] == "failed"  # untouched


def test_parallel_enrich_failed_row_retried_after_cooldown(conn, monkeypatch):
    """Once the cooldown elapses, a ``failed`` row is retried on the
    next enrich pass even though its input_hash still matches."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 1)
    from plp.sources.crossref import enrichment_input_hash

    paper = conn.execute("SELECT * FROM papers WHERE id=1").fetchone()
    input_hash = enrichment_input_hash(
        doi=paper["doi"],
        title=paper["title"],
        year=paper["year"],
        fallback_enabled=False,
    )
    # Seed a failed row whose enriched_at is far in the past.
    db.upsert_crossref_enrichment(
        conn,
        paper_id=1,
        doi=paper["doi"],
        work_url=None,
        member=None,
        publisher=None,
        container_title=None,
        type_=None,
        published_date=None,
        crossref_indexed_at=None,
        input_hash=input_hash,
        status="failed",
        note="pretend-429",
    )
    # Backdate enriched_at so it's clearly outside any reasonable cooldown.
    conn.execute(
        "UPDATE crossref_enrichment SET enriched_at=? WHERE paper_id=1",
        ("2020-01-01T00:00:00Z",),
    )

    cfg = _make_cfg(workers=2, inflight=2)
    cfg.crossref.retry_cooldown_seconds = 3600  # 1 hour, any reasonable value

    out = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    # The previously-stuck row should now be retried and succeed.
    assert out["enriched"] == 1
    assert fake.total_calls == 1

    row = conn.execute(
        "SELECT status FROM crossref_enrichment WHERE paper_id=1"
    ).fetchone()
    assert row["status"] == "enriched"


def test_parallel_enrich_no_doi_writes_no_doi_status(conn, monkeypatch):
    """Papers without DOIs get a no-doi enrichment row without hitting
    the wire at all. This runs entirely in the main thread."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="No DOI paper",
            year=2024,
            sources=["arxiv"],
        ),
    )
    cfg = _make_cfg()

    out = pipeline.run_enrich(conn, cfg, sources=["crossref"])["crossref"]
    assert out["enriched"] == 0
    assert out["skipped"] == 1
    assert fake.total_calls == 0

    row = conn.execute(
        "SELECT status FROM crossref_enrichment"
    ).fetchone()
    assert row["status"] == "no-doi"
