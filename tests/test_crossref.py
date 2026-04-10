import json
from pathlib import Path

import pytest

from plp import db
from plp.cache import RequestCache, make_key
from plp.config import CacheConfig, CrossrefConfig
from plp.sources.crossref import (
    CrossrefClient,
    enrichment_input_hash,
    parse_search_response,
    parse_work_response,
    pick_unambiguous_match,
)


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


# ---------------------------------------------------------------------------
# parsing


def test_parse_work_response_from_fixture():
    body = (FIXTURES / "crossref_doi.json").read_text()
    work = parse_work_response(body)
    assert work is not None
    assert work.doi == "10.1145/abcd.1234"
    assert work.publisher == "Association for Computing Machinery"
    assert work.member == "320"
    assert work.container_title == "Proc. ACM Program. Lang."
    assert work.type == "journal-article"
    assert work.published_date == "2024-01-05"  # prefers published-online
    assert work.crossref_indexed_at == "2024-06-01T00:00:00Z"
    assert work.title == "A Linear Type System for Foo"
    # Abstract is parsed and JATS-stripped.
    assert work.abstract is not None
    assert "<jats:" not in work.abstract
    assert "&amp;" not in work.abstract
    assert "linear type system" in work.abstract
    assert "resource safety & memory safety" in work.abstract


def test_parse_search_single_candidate():
    body = (FIXTURES / "crossref_search_single.json").read_text()
    hits = parse_search_response(body)
    assert len(hits) == 1
    match, reason = pick_unambiguous_match(
        hits, query_title="A Linear Type System for Foo", query_year=2024
    )
    assert reason == "enriched"
    assert match is not None
    assert match.doi == "10.1145/abcd.1234"


def test_parse_search_ambiguous():
    body = (FIXTURES / "crossref_search_ambiguous.json").read_text()
    hits = parse_search_response(body)
    assert len(hits) == 2
    match, reason = pick_unambiguous_match(
        hits, query_title="A Linear Type System for Foo", query_year=2024
    )
    assert match is None
    assert reason == "ambiguous"


def test_pick_unambiguous_not_found_when_title_differs():
    body = (FIXTURES / "crossref_search_single.json").read_text()
    hits = parse_search_response(body)
    match, reason = pick_unambiguous_match(
        hits, query_title="A Completely Unrelated Title", query_year=2024
    )
    assert match is None
    assert reason == "not-found"


# ---------------------------------------------------------------------------
# hash invalidation


def test_enrichment_hash_changes_on_doi_change():
    h1 = enrichment_input_hash(doi="10.1/a", title="t", year=2024, fallback_enabled=False)
    h2 = enrichment_input_hash(doi="10.1/b", title="t", year=2024, fallback_enabled=False)
    assert h1 != h2


def test_enrichment_hash_changes_on_fallback_flag():
    h1 = enrichment_input_hash(doi=None, title="t", year=2024, fallback_enabled=False)
    h2 = enrichment_input_hash(doi=None, title="t", year=2024, fallback_enabled=True)
    assert h1 != h2


def test_enrichment_hash_stable():
    h1 = enrichment_input_hash(doi="10.1/x", title="t", year=2024, fallback_enabled=True)
    h2 = enrichment_input_hash(doi="10.1/x", title="t", year=2024, fallback_enabled=True)
    assert h1 == h2


# ---------------------------------------------------------------------------
# cache key generation


def test_cache_key_includes_doi_and_mailto():
    k1 = make_key("crossref", "works/doi", {"doi": "10.1/a"})
    k2 = make_key("crossref", "works/doi", {"doi": "10.1/a", "mailto": "me@ex.com"})
    assert k1 != k2  # mailto-presence changes the key if we put it in params
    k3 = make_key("crossref", "works/doi", {"doi": "10.1/a"})
    assert k1 == k3


# ---------------------------------------------------------------------------
# Client integration (no real network)


class _FakeResponse:
    def __init__(self, body: str, status_code: int = 200):
        self.text = body
        self.status_code = status_code
        self.request = None

    def raise_for_status(self):
        if self.status_code >= 400 and self.status_code != 404:
            raise RuntimeError(f"status {self.status_code}")

    def json(self):
        return json.loads(self.text)


class _FakeHttpClient:
    def __init__(self, routes: dict[str, _FakeResponse]):
        self._routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None):
        self.calls.append((url, dict(params or {})))
        for needle, resp in self._routes.items():
            if needle in url or (params and needle in (params.get("query.bibliographic") or "")):
                return resp
        # default
        return _FakeResponse("{}", status_code=404)

    def post(self, *a, **k):
        raise NotImplementedError

    def close(self):
        pass


def test_client_doi_lookup_uses_cache(conn, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    cache = RequestCache(conn, CacheConfig())
    body = (FIXTURES / "crossref_doi.json").read_text()
    fake = _FakeHttpClient({"10.1145/abcd.1234": _FakeResponse(body)})
    cfg = CrossrefConfig(enabled=True, mailto=None)
    with CrossrefClient(cfg, cache, http_client=fake) as client:
        w1 = client.lookup_doi("10.1145/abcd.1234")
        assert w1 is not None
        # Second call: should be served from cache (no HTTP call).
        w2 = client.lookup_doi("10.1145/abcd.1234")
        assert w2 is not None
    assert len(fake.calls) == 1


def test_client_doi_404_cached(conn, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    cache = RequestCache(conn, CacheConfig(empty_ttl_seconds=3600))
    fake = _FakeHttpClient({"10.1/notfound": _FakeResponse("{}", status_code=404)})
    cfg = CrossrefConfig(enabled=True)
    with CrossrefClient(cfg, cache, http_client=fake) as client:
        assert client.lookup_doi("10.1/notfound") is None
        assert client.lookup_doi("10.1/notfound") is None
    assert len(fake.calls) == 1  # 404 cached
