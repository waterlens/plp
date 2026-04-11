"""Tests for the OpenAlex enricher."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from plp import db, pipeline
from plp.cache import RequestCache
from plp.config import CacheConfig, Config, OpenAlexConfig
from plp.models import PaperRecord
from plp.sources.openalex import (
    OpenAlexClient,
    OpenAlexWork,
    enrichment_input_hash,
    parse_search_response,
    parse_work_response,
    pick_unambiguous_match,
    reconstruct_abstract,
)


FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# pure parsing + reconstruction


def test_reconstruct_inverted_index_round_trips():
    inv = {
        "We": [0],
        "present": [1],
        "a": [2, 5],
        "linear": [3],
        "type.": [4],
        "new": [6],
        "system.": [7],
    }
    out = reconstruct_abstract(inv)
    assert out == "We present a linear type. a new system."


def test_reconstruct_handles_missing_and_malformed():
    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({}) is None
    # Junk values should be silently skipped.
    assert reconstruct_abstract({"word": "not a list"}) is None
    assert reconstruct_abstract({"word": [None]}) is None


def test_parse_work_response_from_fixture():
    body = (FIXTURES / "openalex_doi.json").read_text()
    work = parse_work_response(body)
    assert work is not None
    assert work.openalex_id == "W4390210001"
    assert work.doi == "10.1145/3632843"
    assert work.title == "Ramsey Quantifiers in Linear Arithmetics"
    assert work.venue_name == "Proc. ACM Program. Lang."
    assert work.publisher == "Association for Computing Machinery"
    assert work.type == "journal-article"
    assert work.year == 2024
    assert work.abstract is not None
    assert "linear type system" in work.abstract
    assert "resource" in work.abstract


def test_parse_search_response_wraps_results():
    body = (FIXTURES / "openalex_search.json").read_text()
    hits = parse_search_response(body)
    assert len(hits) == 1
    assert hits[0].title == "Ramsey Quantifiers in Linear Arithmetics"
    assert hits[0].abstract == "An abstract from the search response."


def test_pick_unambiguous_match_exact_title():
    candidates = parse_search_response(
        (FIXTURES / "openalex_search.json").read_text()
    )
    match, reason = pick_unambiguous_match(
        candidates,
        query_title="Ramsey Quantifiers in Linear Arithmetics",
        query_year=2024,
    )
    assert reason == "enriched"
    assert match is not None
    assert match.doi == "10.1145/3632843"


def test_pick_unambiguous_match_title_mismatch():
    candidates = parse_search_response(
        (FIXTURES / "openalex_search.json").read_text()
    )
    match, reason = pick_unambiguous_match(
        candidates,
        query_title="Something Completely Different",
        query_year=2024,
    )
    assert match is None
    assert reason == "not-found"


def test_pick_unambiguous_match_ambiguous():
    # Two candidates with the exact same title → ambiguous.
    candidates = [
        OpenAlexWork(
            openalex_id="A",
            doi="10.1/a",
            work_url=None,
            title="Ramsey Quantifiers in Linear Arithmetics",
            venue_name=None,
            publisher=None,
            type=None,
            year=2024,
        ),
        OpenAlexWork(
            openalex_id="B",
            doi="10.1/b",
            work_url=None,
            title="Ramsey Quantifiers in Linear Arithmetics",
            venue_name=None,
            publisher=None,
            type=None,
            year=2024,
        ),
    ]
    match, reason = pick_unambiguous_match(
        candidates,
        query_title="Ramsey Quantifiers in Linear Arithmetics",
        query_year=2024,
    )
    assert match is None
    assert reason == "ambiguous"


def test_enrichment_input_hash_stability_and_sensitivity():
    h1 = enrichment_input_hash(
        doi="10.1/x", title="t", year=2024, fallback_enabled=False
    )
    h2 = enrichment_input_hash(
        doi="10.1/x", title="t", year=2024, fallback_enabled=False
    )
    assert h1 == h2
    # Any field change flips the hash.
    assert h1 != enrichment_input_hash(
        doi="10.1/y", title="t", year=2024, fallback_enabled=False
    )
    assert h1 != enrichment_input_hash(
        doi="10.1/x", title="tt", year=2024, fallback_enabled=False
    )
    assert h1 != enrichment_input_hash(
        doi="10.1/x", title="t", year=2025, fallback_enabled=False
    )
    assert h1 != enrichment_input_hash(
        doi="10.1/x", title="t", year=2024, fallback_enabled=True
    )


# ---------------------------------------------------------------------------
# end-to-end fetch via a fake httpx client


class _FakeResp:
    def __init__(self, body: str, status_code: int = 200):
        self.text = body
        self.status_code = status_code
        self.request = None
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400 and self.status_code != 404:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=None, response=None
            )

    def json(self):
        return json.loads(self.text)


class _FakeHttp:
    """Route OpenAlex URLs to fixture bodies."""

    def __init__(self, routes: dict[str, _FakeResp]):
        self._routes = routes
        self.calls = []
        self._lock = threading.Lock()

    def get(self, url, params=None):
        with self._lock:
            self.calls.append((url, dict(params or {})))
        for needle, resp in self._routes.items():
            if needle in url:
                return resp
        return _FakeResp("{}", status_code=404)

    def close(self):
        pass


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


def _doi_body():
    return (FIXTURES / "openalex_doi.json").read_text()


def test_openalex_client_caches_doi_lookups(conn):
    rc = RequestCache(conn, CacheConfig())
    fake = _FakeHttp({"works/doi:10.1145/3632843": _FakeResp(_doi_body())})
    cfg = OpenAlexConfig(enabled=True, mailto="me@x.com", request_delay_seconds=0.0)
    with OpenAlexClient(cfg, rc, http_client=fake) as client:
        w1 = client.lookup_doi("10.1145/3632843")
        assert w1 is not None and w1.doi == "10.1145/3632843"
        # Second call served from cache.
        w2 = client.lookup_doi("10.1145/3632843")
        assert w2 is not None
    assert len(fake.calls) == 1


def test_openalex_client_404_cached(conn):
    rc = RequestCache(conn, CacheConfig(empty_ttl_seconds=3600))
    fake = _FakeHttp({"works/doi:10.1/missing": _FakeResp("", status_code=404)})
    cfg = OpenAlexConfig(enabled=True, request_delay_seconds=0.0)
    with OpenAlexClient(cfg, rc, http_client=fake) as client:
        assert client.lookup_doi("10.1/missing") is None
        assert client.lookup_doi("10.1/missing") is None
    assert len(fake.calls) == 1


def test_run_enrich_openalex_end_to_end(conn, monkeypatch):
    """The full pipeline path: insert a paper, run the enricher with a
    fake HTTP client, verify abstract lands on the paper row."""
    fake = _FakeHttp({"works/doi:10.1145/3632843": _FakeResp(_doi_body())})
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="Ramsey Quantifiers in Linear Arithmetics",
            year=2024,
            doi="10.1145/3632843",
            sources=["dblp"],
        ),
    )

    cfg = Config()
    cfg.openalex.enabled = True
    cfg.openalex.mailto = "tester@example.com"
    cfg.openalex.request_delay_seconds = 0.0
    cfg.openalex.max_rps = 0.0  # disable bucket for deterministic timing
    cfg.openalex.max_workers = 2
    cfg.openalex.max_inflight_requests = 2

    out = pipeline.run_enrich(conn, cfg, sources=["openalex"])["openalex"]
    assert out["status"] == "ok"
    assert out["enriched"] == 1
    assert out["abstracts_applied"] == 1

    row = conn.execute("SELECT abstract, abstract_source FROM papers WHERE id=1").fetchone()
    assert row["abstract_source"] == "openalex"
    assert "linear type system" in row["abstract"]

    # Enrichment row is also there.
    oa = conn.execute(
        "SELECT status, venue_name, year FROM openalex_enrichment WHERE paper_id=1"
    ).fetchone()
    assert oa["status"] == "enriched"
    assert oa["venue_name"] == "Proc. ACM Program. Lang."
    assert oa["year"] == 2024


def test_run_enrich_openalex_idempotent_on_rerun(conn, monkeypatch):
    fake = _FakeHttp({"works/doi:10.1145/3632843": _FakeResp(_doi_body())})
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="Ramsey Quantifiers in Linear Arithmetics",
            year=2024,
            doi="10.1145/3632843",
            sources=["dblp"],
        ),
    )
    cfg = Config()
    cfg.openalex.enabled = True
    cfg.openalex.request_delay_seconds = 0.0
    cfg.openalex.max_rps = 0.0

    pipeline.run_enrich(conn, cfg, sources=["openalex"])
    calls_after_first = len(fake.calls)
    assert calls_after_first == 1

    # Second run: hash matches, no HTTP call.
    out2 = pipeline.run_enrich(conn, cfg, sources=["openalex"])["openalex"]
    assert out2["enriched"] == 0
    assert len(fake.calls) == calls_after_first


def test_openalex_abstract_does_not_downgrade_arxiv(conn, monkeypatch):
    """Paper already has an arXiv abstract; OpenAlex must not overwrite."""
    fake = _FakeHttp({"works/doi:10.1145/3632843": _FakeResp(_doi_body())})
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="Ramsey Quantifiers in Linear Arithmetics",
            year=2024,
            doi="10.1145/3632843",
            abstract="Authoritative arxiv abstract",
            abstract_source="arxiv",
            sources=["arxiv", "dblp"],
        ),
    )
    cfg = Config()
    cfg.openalex.enabled = True
    cfg.openalex.request_delay_seconds = 0.0
    cfg.openalex.max_rps = 0.0

    out = pipeline.run_enrich(conn, cfg, sources=["openalex"])["openalex"]
    # Enrichment ran (we got a crossref_enrichment row equivalent)...
    assert out["enriched"] == 1
    # ... but the arxiv abstract is not downgraded.
    assert out["abstracts_applied"] == 0

    row = conn.execute("SELECT abstract, abstract_source FROM papers WHERE id=1").fetchone()
    assert row["abstract_source"] == "arxiv"
    assert row["abstract"] == "Authoritative arxiv abstract"


def test_openalex_fills_missing_abstract_and_triggers_reclassify(conn, monkeypatch):
    """When OpenAlex fills a missing abstract, classification_input_hash
    gets cleared so the classifier reconsiders the paper next run."""
    fake = _FakeHttp({"works/doi:10.1145/3632843": _FakeResp(_doi_body())})
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    pid, _ = db.upsert_paper(
        conn,
        PaperRecord(
            title="Ramsey Quantifiers in Linear Arithmetics",
            year=2024,
            doi="10.1145/3632843",
            sources=["dblp"],
        ),
    )
    # Simulate a prior classification based on the abstract-less state.
    conn.execute(
        """
        UPDATE papers
           SET topic = 'uncategorized',
               classification_input_hash = 'old-hash-from-before'
         WHERE id = ?
        """,
        (pid,),
    )

    cfg = Config()
    cfg.openalex.enabled = True
    cfg.openalex.request_delay_seconds = 0.0
    cfg.openalex.max_rps = 0.0

    pipeline.run_enrich(conn, cfg, sources=["openalex"])

    row = conn.execute(
        "SELECT abstract, abstract_source, topic, classification_input_hash "
        "FROM papers WHERE id = ?",
        (pid,),
    ).fetchone()
    # The abstract got filled via OpenAlex.
    assert row["abstract_source"] == "openalex"
    assert "linear type system" in row["abstract"]
    # The classification hash was cleared, so next classify run will
    # reconsider the paper — but the topic stays until reclassification.
    assert row["classification_input_hash"] is None
    assert row["topic"] == "uncategorized"
