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

    out = pipeline.run_enrich(conn, cfg)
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

    pipeline.run_enrich(conn, cfg)
    # No more than 2 requests in flight simultaneously, despite 8 workers.
    assert fake.max_observed_inflight <= 2


def test_parallel_enrich_idempotent_on_rerun(conn, monkeypatch):
    """Second run with unchanged inputs does no HTTP work."""
    fake = _FakeHttpClient(_CROSSREF_BODY)
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    _insert_papers_with_dois(conn, 5)
    cfg = _make_cfg(workers=3, inflight=3)

    pipeline.run_enrich(conn, cfg)
    first_calls = fake.total_calls
    assert first_calls == 5

    out2 = pipeline.run_enrich(conn, cfg)
    assert out2["enriched"] == 0
    # Second-run main thread recognized all papers as fresh; no new
    # HTTP calls were made.
    assert fake.total_calls == first_calls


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

    out = pipeline.run_enrich(conn, cfg)
    assert out["enriched"] == 0
    assert out["skipped"] == 1
    assert fake.total_calls == 0

    row = conn.execute(
        "SELECT status FROM crossref_enrichment"
    ).fetchone()
    assert row["status"] == "no-doi"
