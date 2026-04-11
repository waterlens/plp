"""Tests for the arXiv title-search enricher."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx
import pytest

from plp import db, pipeline
from plp.cache import RequestCache
from plp.config import ArxivEnrichConfig, CacheConfig, Config
from plp.models import PaperRecord
from plp.sources.arxiv_enrich import (
    ArxivEnrichClient,
    ArxivMatch,
    enrichment_input_hash,
    parse_search_response,
    pick_unambiguous_match,
)


FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# parsing + matcher


def test_parse_search_response_from_fixture():
    text = (FIXTURES / "arxiv_title_search.xml").read_text()
    matches = parse_search_response(text)
    assert len(matches) == 1
    m = matches[0]
    assert m.arxiv_id == "2308.12345"
    assert m.title == "A Linear Type System for Foo"
    assert m.year == 2023
    assert m.published == "2023-08-24T00:00:00Z"
    assert m.pdf_url and "2308.12345" in m.pdf_url
    assert m.abstract and "linear type system" in m.abstract


def test_pick_unambiguous_match_exact_title():
    matches = parse_search_response(
        (FIXTURES / "arxiv_title_search.xml").read_text()
    )
    m, reason = pick_unambiguous_match(
        matches,
        query_title="A Linear Type System for Foo",
        query_year=2023,
    )
    assert reason == "enriched"
    assert m is not None
    assert m.arxiv_id == "2308.12345"


def test_pick_unambiguous_match_year_tolerance():
    """arXiv preprint at year N, published paper at year N+1 — still
    counts as a match because our ±1 year window accepts it."""
    matches = parse_search_response(
        (FIXTURES / "arxiv_title_search.xml").read_text()
    )
    m, reason = pick_unambiguous_match(
        matches,
        query_title="A Linear Type System for Foo",
        query_year=2024,  # preprint was 2023
    )
    assert reason == "enriched"


def test_pick_unambiguous_match_year_too_far():
    matches = parse_search_response(
        (FIXTURES / "arxiv_title_search.xml").read_text()
    )
    m, reason = pick_unambiguous_match(
        matches,
        query_title="A Linear Type System for Foo",
        query_year=2026,  # too far from preprint's 2023
    )
    assert m is None
    assert reason == "not-found"


def test_pick_unambiguous_match_title_mismatch():
    matches = parse_search_response(
        (FIXTURES / "arxiv_title_search.xml").read_text()
    )
    m, reason = pick_unambiguous_match(
        matches,
        query_title="Something Completely Unrelated",
        query_year=2023,
    )
    assert m is None
    assert reason == "not-found"


def test_pick_unambiguous_match_ambiguous():
    candidates = [
        ArxivMatch(
            arxiv_id="2301.00001",
            title="A Linear Type System for Foo",
            abstract="abs1",
            year=2023,
            published="2023-01-01",
            pdf_url=None,
            authors=[],
        ),
        ArxivMatch(
            arxiv_id="2302.00002",
            title="A Linear Type System for Foo",
            abstract="abs2",
            year=2023,
            published="2023-02-01",
            pdf_url=None,
            authors=[],
        ),
    ]
    m, reason = pick_unambiguous_match(
        candidates,
        query_title="A Linear Type System for Foo",
        query_year=2023,
    )
    assert m is None
    assert reason == "ambiguous"


def test_enrichment_input_hash_sensitivity():
    h = enrichment_input_hash(title="t", year=2024, arxiv_id=None)
    assert h == enrichment_input_hash(title="t", year=2024, arxiv_id=None)
    assert h != enrichment_input_hash(title="t", year=2024, arxiv_id="2301.1")
    assert h != enrichment_input_hash(title="t", year=2025, arxiv_id=None)
    assert h != enrichment_input_hash(title="tt", year=2024, arxiv_id=None)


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


class _FakeHttp:
    def __init__(self, body: str):
        self._body = body
        self.calls = []
        self._lock = threading.Lock()

    def get(self, url, params=None):
        with self._lock:
            self.calls.append((url, dict(params or {})))
        return _FakeResp(self._body)

    def close(self):
        pass


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


def _search_body():
    return (FIXTURES / "arxiv_title_search.xml").read_text()


def test_arxiv_enrich_client_cache(conn):
    rc = RequestCache(conn, CacheConfig())
    fake = _FakeHttp(_search_body())
    cfg = ArxivEnrichConfig(enabled=True, request_delay_seconds=0.0)
    with ArxivEnrichClient(cfg, rc, http_client=fake) as client:
        hits1 = client.search_by_title("A Linear Type System for Foo", year=2023)
        assert len(hits1) == 1
        # Second call served from cache — no additional HTTP hit.
        hits2 = client.search_by_title("A Linear Type System for Foo", year=2023)
        assert len(hits2) == 1
    assert len(fake.calls) == 1


def test_run_enrich_arxiv_title_end_to_end(conn, monkeypatch):
    fake = _FakeHttp(_search_body())
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="A Linear Type System for Foo",
            year=2024,  # published version is a year after the preprint
            doi="10.1145/abcd.1234",
            sources=["dblp"],
        ),
    )

    cfg = Config()
    cfg.arxiv.enrich.enabled = True
    cfg.arxiv.enrich.request_delay_seconds = 0.0
    cfg.arxiv.enrich.max_rps = 0.0  # disable bucket for deterministic timing

    out = pipeline.run_enrich(conn, cfg, sources=["arxiv"])["arxiv"]
    assert out["status"] == "ok"
    assert out["enriched"] == 1
    assert out["abstracts_applied"] == 1

    row = conn.execute(
        "SELECT abstract, abstract_source, arxiv_id FROM papers WHERE id = 1"
    ).fetchone()
    assert row["abstract_source"] == "arxiv"
    assert row["arxiv_id"] == "2308.12345"  # backfilled from the preprint
    assert "linear type system" in row["abstract"]

    ae = conn.execute(
        "SELECT status, arxiv_id FROM arxiv_enrichment WHERE paper_id=1"
    ).fetchone()
    assert ae["status"] == "enriched"
    assert ae["arxiv_id"] == "2308.12345"


def test_arxiv_enrich_skips_papers_with_existing_arxiv_id(conn, monkeypatch):
    """Papers already known to arXiv aren't re-searched — no wasted
    3-second request."""
    fake = _FakeHttp(_search_body())
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper we already know",
            year=2024,
            arxiv_id="2401.00001",
            sources=["arxiv"],
        ),
    )

    cfg = Config()
    cfg.arxiv.enrich.enabled = True
    cfg.arxiv.enrich.request_delay_seconds = 0.0
    cfg.arxiv.enrich.max_rps = 0.0

    out = pipeline.run_enrich(conn, cfg, sources=["arxiv"])["arxiv"]
    assert out["enriched"] == 0
    assert out["skipped"] == 1
    assert len(fake.calls) == 0  # never hit the wire


def test_arxiv_enrich_overwrites_crossref_abstract(conn, monkeypatch):
    """arXiv priority (4) > crossref priority (3), so an arXiv-provided
    abstract replaces an existing crossref one."""
    fake = _FakeHttp(_search_body())
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="A Linear Type System for Foo",
            year=2024,
            doi="10.1145/abcd.1234",
            abstract="Less authoritative crossref abstract.",
            abstract_source="crossref",
            sources=["dblp"],
        ),
    )

    cfg = Config()
    cfg.arxiv.enrich.enabled = True
    cfg.arxiv.enrich.request_delay_seconds = 0.0
    cfg.arxiv.enrich.max_rps = 0.0

    out = pipeline.run_enrich(conn, cfg, sources=["arxiv"])["arxiv"]
    assert out["enriched"] == 1
    assert out["abstracts_applied"] == 1

    row = conn.execute(
        "SELECT abstract, abstract_source FROM papers WHERE id = 1"
    ).fetchone()
    assert row["abstract_source"] == "arxiv"
    assert "linear type system" in row["abstract"]


def test_arxiv_enrich_idempotent_on_rerun(conn, monkeypatch):
    fake = _FakeHttp(_search_body())
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="A Linear Type System for Foo",
            year=2024,
            doi="10.1145/abcd.1234",
            sources=["dblp"],
        ),
    )
    cfg = Config()
    cfg.arxiv.enrich.enabled = True
    cfg.arxiv.enrich.request_delay_seconds = 0.0
    cfg.arxiv.enrich.max_rps = 0.0

    pipeline.run_enrich(conn, cfg, sources=["arxiv"])
    first_calls = len(fake.calls)
    assert first_calls == 1

    # Second run: paper now has arxiv_id (just backfilled), so its
    # input hash changed; the enricher writes an "already has arxiv_id"
    # terminal row in the main thread and does NOT hit the wire.
    out2 = pipeline.run_enrich(conn, cfg, sources=["arxiv"])["arxiv"]
    assert out2["enriched"] == 0
    assert len(fake.calls) == first_calls  # no new HTTP


def test_run_enrich_all_sources_in_sequence(conn, monkeypatch):
    """Top-level dispatcher runs enabled enrichers in order. With
    only arxiv enabled + a DBLP paper, only the arxiv pass fires."""
    fake = _FakeHttp(_search_body())
    monkeypatch.setattr(pipeline.httpx, "Client", lambda **kwargs: fake)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="A Linear Type System for Foo",
            year=2024,
            doi="10.1145/abcd.1234",
            sources=["dblp"],
        ),
    )
    cfg = Config()
    # crossref stays disabled (default)
    # openalex stays disabled (default)
    cfg.arxiv.enrich.enabled = True
    cfg.arxiv.enrich.request_delay_seconds = 0.0
    cfg.arxiv.enrich.max_rps = 0.0

    top = pipeline.run_enrich(conn, cfg)  # no sources= → run all
    # Crossref disabled → status=disabled.
    assert top["crossref"]["status"] == "disabled"
    # OpenAlex disabled → status=disabled.
    assert top["openalex"]["status"] == "disabled"
    # arXiv enabled → ran.
    assert top["arxiv"]["status"] == "ok"
    assert top["arxiv"]["enriched"] == 1
