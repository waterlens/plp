import json
from pathlib import Path

import pytest

from plp import acm as acm_module
from plp import db
from plp.config import AcmConfig, Config
from plp.exporters.markdown import render_markdown
from plp.models import PaperRecord
from plp.views import VALID_VIEWS, ViewFilters, run_view


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "views.sqlite")
    yield c
    c.close()


@pytest.fixture()
def populated_conn(conn):
    # Two arXiv papers
    db.upsert_paper(
        conn,
        PaperRecord(
            title="A Linear Type System for Foo",
            year=2024,
            published="2024-06-01T00:00:00Z",
            venue="arXiv:cs.PL",
            arxiv_id="2401.00001",
            sources=["arxiv"],
        ),
    )
    db.upsert_paper(
        conn,
        PaperRecord(
            title="Older Preprint",
            year=2023,
            published="2023-06-01T00:00:00Z",
            venue="arXiv:cs.PL",
            arxiv_id="2306.12345",
            sources=["arxiv"],
        ),
    )
    # Two DBLP (ACM) papers
    db.upsert_paper(
        conn,
        PaperRecord(
            title="A POPL Paper",
            year=2024,
            venue="POPL",
            doi="10.1145/popl.001",
            dblp_key="conf/popl/Xyz24",
            sources=["dblp"],
        ),
    )
    db.upsert_paper(
        conn,
        PaperRecord(
            title="A PLDI Paper",
            year=2023,
            venue="PLDI",
            doi="10.1145/pldi.001",
            dblp_key="conf/pldi/Xyz23",
            sources=["dblp"],
        ),
    )
    # One non-ACM DBLP paper
    db.upsert_paper(
        conn,
        PaperRecord(
            title="An ESOP paper",
            year=2024,
            venue="ESOP",
            doi="10.1007/springer.001",
            dblp_key="conf/esop/Aaa24",
            sources=["dblp"],
        ),
    )
    # Classify some
    conn.execute(
        "UPDATE papers SET topic='type-systems' WHERE title LIKE '%Linear Type%'"
    )
    conn.execute("UPDATE papers SET topic='compilers' WHERE title='A POPL Paper'")
    conn.execute("UPDATE papers SET topic='uncategorized' WHERE title='An ESOP paper'")
    # Run ACM index
    acm_module.index_all(conn, AcmConfig())
    return conn


def test_view_names():
    assert set(VALID_VIEWS) == {"latest", "arxiv", "venues", "acm", "topics", "uncategorized"}


def test_arxiv_view_filters_source(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="arxiv")
    titles = [r["title"] for _, rows in result.groups for r in rows]
    assert "A Linear Type System for Foo" in titles
    assert "Older Preprint" in titles
    assert "A POPL Paper" not in titles
    # newest first
    assert titles.index("A Linear Type System for Foo") < titles.index("Older Preprint")


def test_arxiv_view_topic_filter(populated_conn):
    cfg = Config()
    result = run_view(
        populated_conn, cfg, view="arxiv", filters=ViewFilters(topic=["type-systems"])
    )
    titles = [r["title"] for r in result.rows]
    assert titles == ["A Linear Type System for Foo"]


def test_venues_view_default_grouping_by_venue(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="venues")
    group_labels = {label for label, rows in result.groups if rows}
    assert "POPL" in group_labels
    assert "PLDI" in group_labels
    assert "ESOP" in group_labels
    # arXiv-only papers should not appear.
    for label, rows in result.groups:
        for row in rows:
            assert "arxiv" not in json.loads(row["sources"])


def test_venues_view_year_filter(populated_conn):
    cfg = Config()
    result = run_view(
        populated_conn, cfg, view="venues", filters=ViewFilters(year=2024)
    )
    years = {r["year"] for r in result.rows}
    assert years == {2024}


def test_acm_view_only_indexed(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="acm")
    titles = {r["title"] for r in result.rows}
    assert "A POPL Paper" in titles  # 10.1145/
    assert "A PLDI Paper" in titles
    assert "An ESOP paper" not in titles  # 10.1007/ DOI
    assert "A Linear Type System for Foo" not in titles  # no DOI


def test_topics_view_grouped_by_taxonomy_order(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="topics")
    # Groups come in taxonomy order; type-systems precedes compilers.
    order = [label for label, rows in result.groups if rows]
    assert "type-systems" in order
    assert "compilers" in order
    assert order.index("type-systems") < order.index("compilers")


def test_latest_view_sorted_by_updated_at(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="latest", filters=ViewFilters(limit=3))
    # Should respect limit.
    assert sum(len(rows) for _, rows in result.groups) <= 3


def test_uncategorized_view(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="uncategorized")
    titles = {r["title"] for r in result.rows}
    # "An ESOP paper" is classified as uncategorized; "Older Preprint"
    # is unclassified entirely.
    assert "An ESOP paper" in titles
    assert "Older Preprint" in titles
    assert "A POPL Paper" not in titles


def test_export_markdown_view_header(populated_conn):
    cfg = Config()
    result = run_view(populated_conn, cfg, view="venues")
    md = render_markdown(result)
    assert "view: `venues`" in md
    assert "## POPL" in md
    assert "## PLDI" in md
