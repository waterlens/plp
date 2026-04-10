"""Tests for the dump-mode DBLP ingester."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import httpx
import pytest

from plp import db
from plp.cache import RequestCache
from plp.config import Config, DblpConfig, DblpVenueRule
from plp.sources.dblp import dump as dblp_dump


FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "dblp_dump_sample.xml"


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "plp.sqlite")
    yield c
    c.close()


def _default_venues() -> list[DblpVenueRule]:
    return [
        DblpVenueRule(name="POPL", key_prefixes=["conf/popl/"], pacmpl_numbers=["POPL"]),
        DblpVenueRule(
            name="OOPSLA",
            key_prefixes=["conf/oopsla/"],
            pacmpl_numbers=["OOPSLA", "OOPSLA1", "OOPSLA2"],
        ),
        DblpVenueRule(name="ESOP", key_prefixes=["conf/esop/"], pacmpl_numbers=[]),
        DblpVenueRule(name="ECOOP", key_prefixes=["conf/ecoop/"], pacmpl_numbers=[]),
    ]


# ---------------------------------------------------------------------------
# entity resolution


def test_resolve_entities_preserves_xml_builtins():
    s = "AT&amp;T &lt;x&gt; &quot;quoted&quot; &apos;apos&apos;"
    assert dblp_dump.resolve_entities(s) == s


def test_resolve_entities_expands_html_entities():
    assert dblp_dump.resolve_entities("Bergstr&auml;&szlig;er") == "Bergsträßer"
    # numeric refs left alone (expat handles them)
    assert dblp_dump.resolve_entities("&#228;") == "&#228;"


def test_resolve_entities_leaves_unknown_alone():
    # unknown entity name: kept as-is (expat will raise, which is what we want)
    assert dblp_dump.resolve_entities("&notAThing;") == "&notAThing;"


# ---------------------------------------------------------------------------
# streaming parser


def test_iter_records_yields_only_wanted_tags():
    recs = list(dblp_dump.iter_records(SAMPLE, gzipped=False))
    kinds = [r.kind for r in recs]
    # 2 articles + 3 inproceedings; the <www> record is excluded.
    assert kinds.count("article") == 2
    assert kinds.count("inproceedings") == 3
    assert "www" not in kinds


def test_iter_records_from_gzip(tmp_path):
    gz_path = tmp_path / "dblp_sample.xml.gz"
    with SAMPLE.open("rb") as src, gzip.open(gz_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    recs = list(dblp_dump.iter_records(gz_path, gzipped=True))
    assert len(recs) == 5
    # Entity resolution happened end-to-end: &auml;&szlig; → äß
    assert "Pascal Bergsträßer" in recs[0].authors


def test_iter_records_extracts_doi_and_number():
    recs = list(dblp_dump.iter_records(SAMPLE, gzipped=False))
    first = recs[0]  # PACMPL POPL
    assert first.kind == "article"
    assert first.key == "journals/pacmpl/BergstrasserGLZ24"
    assert first.title == "Ramsey Quantifiers in Linear Arithmetics"
    assert first.year == 2024
    assert first.number == "POPL"
    assert first.journal == "Proc. ACM Program. Lang."
    assert first.doi == "10.1145/3632843"
    assert "https://www.wikidata.org/entity/Q130972766" in first.ee_urls
    assert first.url and first.url.startswith("https://dblp.org/")


# ---------------------------------------------------------------------------
# venue matching


def test_classify_pacmpl_article_by_number():
    # POPL article in PACMPL → classified as POPL
    rec = dblp_dump.DumpRecord(
        kind="article",
        key="journals/pacmpl/Anything24",
        title="Foo",
        authors=[],
        year=2024,
        journal="Proc. ACM Program. Lang.",
        booktitle=None,
        number="POPL",
        doi=None,
    )
    assert dblp_dump.classify_record(rec, _default_venues()) == "POPL"
    # OOPSLA2 → OOPSLA
    rec2 = dblp_dump.DumpRecord(
        kind="article",
        key="journals/pacmpl/Whatever24",
        title="Foo",
        authors=[],
        year=2024,
        journal="Proc. ACM Program. Lang.",
        booktitle=None,
        number="OOPSLA2",
        doi=None,
    )
    assert dblp_dump.classify_record(rec2, _default_venues()) == "OOPSLA"


def test_classify_inproceedings_by_key_prefix():
    rec = dblp_dump.DumpRecord(
        kind="inproceedings",
        key="conf/esop/FooB24",
        title="Foo",
        authors=[],
        year=2024,
        journal=None,
        booktitle="ESOP",
        number=None,
        doi=None,
    )
    assert dblp_dump.classify_record(rec, _default_venues()) == "ESOP"


def test_classify_returns_none_for_unwanted_venue():
    rec = dblp_dump.DumpRecord(
        kind="inproceedings",
        key="conf/sas/AnonymousS24",
        title="Foo",
        authors=[],
        year=2024,
        journal=None,
        booktitle="SAS",
        number=None,
        doi=None,
    )
    assert dblp_dump.classify_record(rec, _default_venues()) is None


# ---------------------------------------------------------------------------
# ingestion hash


def test_ingestion_hash_stable_and_sensitive():
    venues = _default_venues()
    h1 = dblp_dump.ingestion_hash(
        dump_identity="etag-foo", venues=venues, year_from=2020, year_to=2024
    )
    h2 = dblp_dump.ingestion_hash(
        dump_identity="etag-foo", venues=venues, year_from=2020, year_to=2024
    )
    assert h1 == h2
    # Year change → different hash
    h3 = dblp_dump.ingestion_hash(
        dump_identity="etag-foo", venues=venues, year_from=2021, year_to=2024
    )
    assert h1 != h3
    # Dump identity change → different hash
    h4 = dblp_dump.ingestion_hash(
        dump_identity="etag-bar", venues=venues, year_from=2020, year_to=2024
    )
    assert h1 != h4
    # Venue config change → different hash
    venues2 = _default_venues() + [
        DblpVenueRule(name="SAS", key_prefixes=["conf/sas/"], pacmpl_numbers=[])
    ]
    h5 = dblp_dump.ingestion_hash(
        dump_identity="etag-foo", venues=venues2, year_from=2020, year_to=2024
    )
    assert h1 != h5


# ---------------------------------------------------------------------------
# end-to-end fetch against a local fixture


@pytest.fixture()
def dump_cfg(tmp_path):
    """DblpConfig pointing at the local fixture (no HTTP)."""
    cfg = DblpConfig()
    # Bypass the download machinery entirely: we pre-populate the
    # local_xml_path and store a dump-meta row with a downloaded_at
    # timestamp so ensure_dump_downloaded takes the fast path.
    cfg.local_xml_gz_path = str(tmp_path / "dblp.xml.gz")
    cfg.local_xml_path = str(SAMPLE)
    cfg.local_dtd_path = str(tmp_path / "dblp.dtd")
    cfg.year_from = 2023
    cfg.year_to = 2024
    return cfg


def _seed_dump_meta(conn, cfg, *, identity="test-etag-1"):
    """Pre-store dump metadata so ensure_dump_downloaded skips HTTP."""
    meta = dblp_dump.DumpMetadata(
        url=cfg.dump_url,
        path=cfg.local_xml_gz_path,
        size=12345,
        sha256="dead" * 16,
        etag=identity,
        last_modified=None,
        downloaded_at=dblp_dump._utcnow(),
        checked_at=dblp_dump._utcnow(),
    )
    # Also create the gz path so the fast-path existence check passes.
    Path(cfg.local_xml_gz_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.local_xml_gz_path).write_bytes(b"")
    dblp_dump._save_dump_meta(conn, meta)
    return meta


def test_fetch_end_to_end_upserts_filtered_records(conn, dump_cfg):
    _seed_dump_meta(conn, dump_cfg)
    seen: list = []

    def _upsert(rec):
        seen.append(rec)
        return db.upsert_paper(conn, rec)

    result = dblp_dump.fetch(
        cfg=dump_cfg,
        conn=conn,
        cache=RequestCache(conn, Config().cache),
        upsert=_upsert,
        load_checkpoint=lambda qk: db.load_source_checkpoint(conn, "dblp", qk),
        save_checkpoint=lambda qk, ckpt, err: db.save_source_state(
            conn, source="dblp", query_key=qk, checkpoint=ckpt, last_error=err
        ),
        bypass_cache=False,
        force_download=False,
        reindex=False,
    )
    assert result.stopped_reason == "ok"
    # 2024 records that match a venue: PACMPL POPL, PACMPL OOPSLA2→OOPSLA,
    # inproceedings conf/esop. The 2022 ECOOP record is filtered by year,
    # and the SAS inproceedings has no matching venue rule.
    venues = sorted([r.venue for r in seen])
    assert venues == ["ESOP", "OOPSLA", "POPL"]


def test_fetch_skip_on_unchanged_hash(conn, dump_cfg):
    _seed_dump_meta(conn, dump_cfg)
    calls = {"n": 0}

    def _upsert(rec):
        calls["n"] += 1
        return db.upsert_paper(conn, rec)

    def _load(qk):
        return db.load_source_checkpoint(conn, "dblp", qk)

    def _save(qk, ckpt, err):
        db.save_source_state(
            conn, source="dblp", query_key=qk, checkpoint=ckpt, last_error=err
        )

    kwargs = dict(
        cfg=dump_cfg,
        conn=conn,
        cache=RequestCache(conn, Config().cache),
        upsert=_upsert,
        load_checkpoint=_load,
        save_checkpoint=_save,
        bypass_cache=False,
        force_download=False,
    )
    r1 = dblp_dump.fetch(**kwargs, reindex=False)
    first_count = calls["n"]
    assert first_count == 3

    # Second run: dump identity unchanged, venue config unchanged,
    # year range unchanged → hash match → skip re-parse.
    r2 = dblp_dump.fetch(**kwargs, reindex=False)
    assert r2.stopped_reason == "skipped"
    assert calls["n"] == first_count  # no new upserts


def test_fetch_reindex_forces_reparse(conn, dump_cfg):
    _seed_dump_meta(conn, dump_cfg)
    calls = {"n": 0}

    def _upsert(rec):
        calls["n"] += 1
        return db.upsert_paper(conn, rec)

    def _load(qk):
        return db.load_source_checkpoint(conn, "dblp", qk)

    def _save(qk, ckpt, err):
        db.save_source_state(
            conn, source="dblp", query_key=qk, checkpoint=ckpt, last_error=err
        )

    kwargs = dict(
        cfg=dump_cfg,
        conn=conn,
        cache=RequestCache(conn, Config().cache),
        upsert=_upsert,
        load_checkpoint=_load,
        save_checkpoint=_save,
        bypass_cache=False,
        force_download=False,
    )
    dblp_dump.fetch(**kwargs, reindex=False)
    first_count = calls["n"]
    dblp_dump.fetch(**kwargs, reindex=True)
    assert calls["n"] == first_count * 2  # every paper reprocessed


def test_fetch_stale_hash_on_venue_config_change(conn, dump_cfg):
    _seed_dump_meta(conn, dump_cfg)

    def _upsert(rec):
        return db.upsert_paper(conn, rec)

    def _load(qk):
        return db.load_source_checkpoint(conn, "dblp", qk)

    def _save(qk, ckpt, err):
        db.save_source_state(
            conn, source="dblp", query_key=qk, checkpoint=ckpt, last_error=err
        )

    kwargs = dict(
        conn=conn,
        cache=RequestCache(conn, Config().cache),
        upsert=_upsert,
        load_checkpoint=_load,
        save_checkpoint=_save,
        bypass_cache=False,
        force_download=False,
        reindex=False,
    )
    # First run with default venues.
    dblp_dump.fetch(cfg=dump_cfg, **kwargs)
    # Now mutate venue config by dropping ESOP. The hash should change,
    # triggering a re-parse.
    dump_cfg.venues = [
        v for v in dump_cfg.venues if v.name != "ESOP"
    ]
    r = dblp_dump.fetch(cfg=dump_cfg, **kwargs)
    assert r.stopped_reason != "skipped"


def test_fetch_handles_stop_event_between_records(conn, dump_cfg):
    _seed_dump_meta(conn, dump_cfg)

    class _Stop:
        def __init__(self):
            self._n = 0

        def is_set(self):
            self._n += 1
            # Trip the flag once we've seen at least one record.
            return self._n > 3

    stop = _Stop()

    def _upsert(rec):
        return db.upsert_paper(conn, rec)

    result = dblp_dump.fetch(
        cfg=dump_cfg,
        conn=conn,
        cache=RequestCache(conn, Config().cache),
        upsert=_upsert,
        load_checkpoint=lambda qk: db.load_source_checkpoint(conn, "dblp", qk),
        save_checkpoint=lambda qk, ckpt, err: db.save_source_state(
            conn, source="dblp", query_key=qk, checkpoint=ckpt, last_error=err
        ),
        bypass_cache=False,
        force_download=False,
        reindex=False,
        stop_event=stop,
    )
    assert result.stopped_reason == "interrupted"


# ---------------------------------------------------------------------------
# atomic download via fake HTTP client


class _FakeHttpResponse:
    def __init__(self, *, status_code: int, body: bytes, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.request = None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=None, response=None
            )

    def iter_bytes(self):
        # Split into small chunks to exercise streaming.
        chunk = 4096
        for i in range(0, len(self._body), chunk):
            yield self._body[i : i + chunk]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None


class _FakeHttpClient:
    def __init__(self, routes: dict[str, _FakeHttpResponse]):
        self._routes = routes
        self.calls: list[tuple[str, str, dict]] = []

    def stream(self, method, url, headers=None):
        self.calls.append((method, url, dict(headers or {})))
        for needle, resp in self._routes.items():
            if needle in url:
                return resp
        return _FakeHttpResponse(status_code=404, body=b"")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None


def test_ensure_dump_downloaded_atomic(tmp_path, conn):
    cfg = DblpConfig()
    cfg.local_xml_gz_path = str(tmp_path / "dblp.xml.gz")
    cfg.local_dtd_path = str(tmp_path / "dblp.dtd")
    cfg.dump_url = "https://example.invalid/dblp.xml.gz"
    cfg.dtd_url = "https://example.invalid/dblp.dtd"

    body = b"fake gzip body contents"
    fake = _FakeHttpClient(
        {
            "dblp.xml.gz": _FakeHttpResponse(
                status_code=200,
                body=body,
                headers={"ETag": 'W/"abc"', "Last-Modified": "Wed, 01 Jan 2025 00:00:00 GMT"},
            ),
            "dblp.dtd": _FakeHttpResponse(status_code=200, body=b"<!-- dtd -->"),
        }
    )
    meta, state = dblp_dump.ensure_dump_downloaded(
        cfg,
        conn,
        force_download=False,
        bypass_cache=False,
        http_client=fake,
    )
    assert state == "downloaded"
    assert meta.size == len(body)
    assert meta.etag == 'W/"abc"'
    # File actually landed at the target path (no .part leftovers).
    assert Path(cfg.local_xml_gz_path).read_bytes() == body
    assert not any(p.name.endswith(".part") for p in Path(cfg.local_xml_gz_path).parent.iterdir())


def test_ensure_dump_downloaded_304_reuses_existing(tmp_path, conn):
    cfg = DblpConfig()
    cfg.local_xml_gz_path = str(tmp_path / "dblp.xml.gz")
    cfg.local_dtd_path = str(tmp_path / "dblp.dtd")
    cfg.dump_url = "https://example.invalid/dblp.xml.gz"
    cfg.refresh_ttl_days = 0  # force the conditional GET path

    # Seed a prior dump + meta.
    Path(cfg.local_xml_gz_path).write_bytes(b"existing")
    prior = dblp_dump.DumpMetadata(
        url=cfg.dump_url,
        path=cfg.local_xml_gz_path,
        size=len(b"existing"),
        sha256=None,
        etag='W/"prior"',
        last_modified=None,
        downloaded_at="2025-01-01T00:00:00Z",
        checked_at="2025-01-01T00:00:00Z",
    )
    dblp_dump._save_dump_meta(conn, prior)

    fake = _FakeHttpClient(
        {"dblp.xml.gz": _FakeHttpResponse(status_code=304, body=b"")}
    )
    meta, state = dblp_dump.ensure_dump_downloaded(
        cfg,
        conn,
        force_download=False,
        bypass_cache=False,
        http_client=fake,
    )
    assert state == "not_modified"
    # Conditional header propagated
    assert any(
        h.get("If-None-Match") == 'W/"prior"'
        for _, _, h in fake.calls
    )
    # File on disk is untouched
    assert Path(cfg.local_xml_gz_path).read_bytes() == b"existing"
