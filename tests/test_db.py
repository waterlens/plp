import json

import pytest

from plp import db
from plp.models import PaperRecord


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "test.sqlite")
    yield c
    c.close()


def test_insert_then_skip(conn):
    rec = PaperRecord(
        title="Linear Types for Foo",
        authors=["Alice", "Bob"],
        year=2023,
        doi="10.1/abc",
        sources=["arxiv"],
    )
    pid, action = db.upsert_paper(conn, rec)
    assert action == "inserted"
    assert pid > 0
    # Second insert with identical content should be a skip.
    pid2, action2 = db.upsert_paper(conn, rec)
    assert pid2 == pid
    assert action2 == "skipped"


def test_merge_by_doi_prefers_richer(conn):
    base = PaperRecord(
        title="Linear Types for Foo",
        doi="10.1/abc",
        year=2023,
        authors=["Alice"],
        sources=["dblp"],
    )
    enriched = PaperRecord(
        title="Linear Types for Foo",
        doi="10.1/abc",
        year=2023,
        abstract="An abstract about linear types.",
        authors=["Alice", "Bob"],
        sources=["arxiv"],
        arxiv_id="2301.00001",
        pdf_url="https://arxiv.org/pdf/2301.00001",
    )
    pid1, _ = db.upsert_paper(conn, base)
    pid2, action2 = db.upsert_paper(conn, enriched)
    assert pid1 == pid2
    assert action2 == "updated"

    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid1,)).fetchone()
    assert row["abstract"] == "An abstract about linear types."
    assert row["arxiv_id"] == "2301.00001"
    assert row["pdf_url"].endswith("2301.00001")
    sources = json.loads(row["sources"])
    assert set(sources) == {"dblp", "arxiv"}


def test_merge_by_normalized_title_when_no_ids(conn):
    a = PaperRecord(title="Linear Types: A Survey!", year=2020, sources=["arxiv"])
    b = PaperRecord(title="linear types  a survey", year=2020, sources=["dblp"])
    pid1, _ = db.upsert_paper(conn, a)
    pid2, _ = db.upsert_paper(conn, b)
    assert pid1 == pid2
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid1,)).fetchone()
    assert set(json.loads(row["sources"])) == {"arxiv", "dblp"}


def test_changing_title_clears_classification_hash(conn):
    rec = PaperRecord(title="Original Title", year=2023, doi="10.1/x")
    pid, _ = db.upsert_paper(conn, rec)
    # Simulate a classification having been written.
    conn.execute(
        "UPDATE papers SET topic=?, classification_input_hash=? WHERE id=?",
        ("type-systems", "oldhash", pid),
    )
    updated = PaperRecord(title="A New, Better Title", year=2023, doi="10.1/x")
    _, action = db.upsert_paper(conn, updated)
    assert action == "updated"
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    assert row["classification_input_hash"] is None
    # topic label itself remains until reclassification
    assert row["topic"] == "type-systems"


def test_source_state_roundtrip(conn):
    db.save_source_state(
        conn,
        source="arxiv",
        query_key="arxiv:cs.PL",
        checkpoint={"latest_arxiv_id": "2301.00001"},
    )
    assert db.load_source_checkpoint(conn, "arxiv", "arxiv:cs.PL") == {
        "latest_arxiv_id": "2301.00001"
    }


def test_arxiv_abstract_wins_over_crossref(conn):
    # Existing row has a Crossref-sourced abstract (from earlier enrichment).
    pid, _ = db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper",
            year=2024,
            doi="10.1/abs",
            abstract="Crossref abstract",
            abstract_source="crossref",
            sources=["crossref"],
        ),
    )
    # arXiv brings a different (canonical) abstract — should win.
    db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper",
            year=2024,
            doi="10.1/abs",
            abstract="Arxiv abstract (preferred)",
            abstract_source="arxiv",
            sources=["arxiv"],
        ),
    )
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    assert row["abstract"] == "Arxiv abstract (preferred)"
    assert row["abstract_source"] == "arxiv"


def test_update_paper_abstract_never_clobbers_arxiv(conn):
    pid, _ = db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper",
            year=2024,
            doi="10.1/keep",
            abstract="The arXiv abstract",
            abstract_source="arxiv",
            sources=["arxiv"],
        ),
    )
    # Simulate classification already written.
    conn.execute(
        "UPDATE papers SET topic='compilers', classification_input_hash='old' WHERE id=?",
        (pid,),
    )
    replaced = db.update_paper_abstract(
        conn,
        paper_id=pid,
        abstract="A Crossref abstract",
        source="crossref",
    )
    assert replaced is False
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    assert row["abstract"] == "The arXiv abstract"
    assert row["abstract_source"] == "arxiv"
    # classification hash untouched because we did not replace
    assert row["classification_input_hash"] == "old"


def test_update_paper_abstract_fills_when_missing_and_clears_hash(conn):
    pid, _ = db.upsert_paper(
        conn,
        PaperRecord(
            title="A paper",
            year=2024,
            doi="10.1/fill",
            sources=["dblp"],
        ),
    )
    # Pretend the paper was already classified using only title/venue.
    conn.execute(
        "UPDATE papers SET topic='compilers', classification_input_hash='stale' WHERE id=?",
        (pid,),
    )
    replaced = db.update_paper_abstract(
        conn,
        paper_id=pid,
        abstract="A freshly enriched Crossref abstract.",
        source="crossref",
    )
    assert replaced is True
    row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    assert row["abstract"] == "A freshly enriched Crossref abstract."
    assert row["abstract_source"] == "crossref"
    # Classification must become stale so the next classify run reconsiders.
    assert row["classification_input_hash"] is None


def test_update_paper_abstract_ignores_empty(conn):
    pid, _ = db.upsert_paper(
        conn,
        PaperRecord(
            title="Empty test",
            year=2024,
            doi="10.1/empty",
            sources=["dblp"],
        ),
    )
    assert db.update_paper_abstract(conn, paper_id=pid, abstract="", source="crossref") is False
    assert db.update_paper_abstract(conn, paper_id=pid, abstract=None, source="crossref") is False


def test_stats(conn):
    rec = PaperRecord(title="A paper", year=2023, sources=["arxiv"])
    pid, _ = db.upsert_paper(conn, rec)
    conn.execute(
        "UPDATE papers SET topic='type-systems' WHERE id=?", (pid,)
    )
    s = db.stats(conn)
    assert s["papers"] == 1
    assert s["classified"] == 1
    assert s["by_topic"] == {"type-systems": 1}
    assert s["by_source"] == {"arxiv": 1}
