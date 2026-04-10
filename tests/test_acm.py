import json

import pytest

from plp import acm as acm_module
from plp import db
from plp.config import AcmConfig
from plp.models import PaperRecord


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


def _insert_paper(conn, **kwargs):
    rec = PaperRecord(
        title=kwargs.get("title", "A paper"),
        year=kwargs.get("year", 2024),
        doi=kwargs.get("doi"),
        dblp_key=kwargs.get("dblp_key"),
        source_urls=kwargs.get("source_urls") or [],
        sources=kwargs.get("sources") or ["test"],
    )
    pid, _ = db.upsert_paper(conn, rec)
    return pid


def _set_crossref(conn, paper_id, **kwargs):
    db.upsert_crossref_enrichment(
        conn,
        paper_id=paper_id,
        doi=kwargs.get("doi"),
        work_url=kwargs.get("work_url"),
        member=kwargs.get("member"),
        publisher=kwargs.get("publisher"),
        container_title=kwargs.get("container_title"),
        type_=kwargs.get("type_"),
        published_date=None,
        crossref_indexed_at=None,
        input_hash="fake",
        status=kwargs.get("status", "enriched"),
    )


# ---------------------------------------------------------------------------
# decide()


def test_detect_from_1145_doi_only(conn):
    pid = _insert_paper(conn, doi="10.1145/abc.1234", dblp_key="conf/popl/Foo24")
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    cfg = AcmConfig()
    decision = acm_module.decide(row, crossref_row=None, cfg=cfg)
    assert decision.status == "indexed"
    assert decision.acm_doi_url == "https://doi.org/10.1145/abc.1234"
    assert decision.acm_dl_url == "https://dl.acm.org/doi/10.1145/abc.1234"
    assert decision.acm_article_id == "abc.1234"
    assert decision.crossref_verified is False
    assert "doi_prefix" in decision.reason


def test_detect_from_dblp_dl_acm_url_without_crossref(conn):
    pid = _insert_paper(
        conn,
        doi="10.5555/other",  # not ACM prefix
        source_urls=["https://dl.acm.org/doi/10.5555/other"],
    )
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    decision = acm_module.decide(row, crossref_row=None, cfg=AcmConfig())
    assert decision.status == "ambiguous"
    assert decision.acm_dl_url is None  # don't invent


def test_non_acm_doi_is_not_indexed(conn):
    pid = _insert_paper(conn, doi="10.5555/not-acm")
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    decision = acm_module.decide(row, crossref_row=None, cfg=AcmConfig())
    assert decision.status == "no-acm-link"
    assert decision.acm_dl_url is None


def test_crossref_assisted_verification(conn):
    pid = _insert_paper(conn, doi="10.1145/xyz.99")
    _set_crossref(conn, pid, member="320", publisher="Association for Computing Machinery")
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    crossref_row = db.get_crossref_row(conn, pid)
    decision = acm_module.decide(row, crossref_row, AcmConfig())
    assert decision.status == "indexed"
    assert decision.crossref_verified is True
    assert "crossref_verified" in decision.reason


def test_crossref_alone_is_ambiguous(conn):
    pid = _insert_paper(conn, doi="10.5555/other")
    _set_crossref(conn, pid, member="320", publisher="Association for Computing Machinery")
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    crossref_row = db.get_crossref_row(conn, pid)
    decision = acm_module.decide(row, crossref_row, AcmConfig())
    assert decision.status == "ambiguous"
    assert decision.crossref_verified is True
    assert decision.acm_dl_url is None


# ---------------------------------------------------------------------------
# index_all()


def test_index_all_skips_when_hash_matches(conn):
    pid = _insert_paper(conn, doi="10.1145/xyz")
    stats1 = acm_module.index_all(conn, AcmConfig())
    assert stats1.indexed == 1
    row = db.get_acm_row(conn, pid)
    assert row["status"] == "indexed"

    # Re-run: hash unchanged, should skip.
    stats2 = acm_module.index_all(conn, AcmConfig())
    assert stats2.indexed == 0
    assert stats2.skipped == 1


def test_index_stale_when_doi_changes(conn):
    pid = _insert_paper(conn, doi="10.5555/not-acm")
    acm_module.index_all(conn, AcmConfig())
    row_before = db.get_acm_row(conn, pid)
    assert row_before["status"] == "no-acm-link"

    # Simulate enrichment: change DOI to an ACM prefix via a new upsert
    # (pretending DBLP corrected the DOI).
    db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper",
            year=2024,
            doi="10.1145/now.acm",
            dblp_key=None,
            sources=["test"],
        ),
    )
    # The normalized_title matches so the previous row is merged.
    stats = acm_module.index_all(conn, AcmConfig())
    assert stats.indexed == 1
    row_after = db.get_acm_row(conn, pid)
    assert row_after["status"] == "indexed"


def test_index_stale_when_crossref_arrives(conn):
    pid = _insert_paper(
        conn,
        doi="10.5555/other",
        source_urls=["https://dl.acm.org/doi/10.5555/other"],
    )
    stats_before = acm_module.index_all(conn, AcmConfig())
    assert stats_before.ambiguous == 1
    # Crossref enrichment confirms ACM membership.
    _set_crossref(conn, pid, member="320", publisher="Association for Computing Machinery")
    stats_after = acm_module.index_all(conn, AcmConfig())
    assert stats_after.indexed == 1
    row = db.get_acm_row(conn, pid)
    assert row["status"] == "indexed"
    assert row["crossref_verified"] == 1
