import json
from pathlib import Path

import pytest

from plp import db
from plp.config import Config
from plp.exporters import atomic_write_text
from plp.exporters.markdown import render_markdown, write_markdown
from plp.exporters.json_export import render_json, write_json
from plp.models import PaperRecord
from plp.views import ViewFilters, run_view


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "e.sqlite")
    yield c
    c.close()


def _insert_classified(conn, **overrides):
    rec = PaperRecord(
        title=overrides.get("title", "A paper"),
        authors=overrides.get("authors", ["Alice"]),
        year=overrides.get("year", 2024),
        published=overrides.get("published", "2024-01-01T00:00:00Z"),
        venue=overrides.get("venue", "POPL"),
        doi=overrides.get("doi"),
        arxiv_id=overrides.get("arxiv_id"),
        sources=overrides.get("sources", ["test"]),
    )
    pid, _ = db.upsert_paper(conn, rec)
    conn.execute(
        "UPDATE papers SET topic=?, secondary_topics=?, confidence=?, reason=?, keywords=? WHERE id=?",
        (
            overrides.get("topic", "type-systems"),
            json.dumps(overrides.get("secondary", [])),
            overrides.get("confidence", 0.9),
            overrides.get("reason", "it's a thing"),
            json.dumps(overrides.get("keywords", ["k"])),
            pid,
        ),
    )
    return pid


def test_atomic_write_creates_no_tmp_residue(tmp_path):
    target = tmp_path / "out" / "papers.md"
    atomic_write_text(target, "hello")
    assert target.read_text() == "hello"
    # tmp files should have been cleaned up
    residue = [p for p in target.parent.iterdir() if p.name != target.name]
    assert residue == []


def test_atomic_write_replaces_existing(tmp_path):
    target = tmp_path / "out.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("old content")
    atomic_write_text(target, "new content")
    assert target.read_text() == "new content"


def test_atomic_write_cleans_tmp_on_error(tmp_path, monkeypatch):
    target = tmp_path / "x" / "t.md"

    def _boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr("os.replace", _boom)
    with pytest.raises(RuntimeError):
        atomic_write_text(target, "whatever")
    # target must not exist, and no .tmp residue either
    if target.parent.exists():
        residue = list(target.parent.iterdir())
        assert residue == []


def test_markdown_export_deterministic(conn):
    _insert_classified(
        conn,
        title="Newer paper",
        year=2024,
        published="2024-06-01T00:00:00Z",
        doi="10.1/a",
        topic="type-systems",
    )
    _insert_classified(
        conn,
        title="Older paper",
        year=2023,
        published="2023-06-01T00:00:00Z",
        doi="10.1/b",
        topic="type-systems",
    )
    _insert_classified(
        conn,
        title="A compiler paper",
        year=2024,
        published="2024-02-01T00:00:00Z",
        doi="10.1/c",
        topic="compilers",
    )

    cfg = Config()
    result = run_view(conn, cfg, view="topics")
    out1 = render_markdown(result)
    out2 = render_markdown(result)
    assert out1 == out2
    # Newer paper should precede older within type-systems
    ts_idx_newer = out1.index("Newer paper")
    ts_idx_older = out1.index("Older paper")
    assert ts_idx_newer < ts_idx_older
    # type-systems comes before compilers in the default taxonomy
    ts_header = out1.index("## type-systems")
    comp_header = out1.index("## compilers")
    assert ts_header < comp_header


def test_export_default_output_paths_by_view(conn, tmp_path, monkeypatch):
    from plp.pipeline import run_export

    monkeypatch.chdir(tmp_path)
    _insert_classified(conn, title="A paper", doi="10.1/x")
    cfg = Config()
    out = run_export(conn, cfg, view="arxiv")
    assert out["markdown_path"].endswith("out/arxiv.md")
    assert out["json_path"].endswith("out/arxiv.json")

    # "topics" view falls back to cfg.output paths (unchanged default).
    out2 = run_export(conn, cfg, view="topics")
    assert out2["markdown_path"].endswith("out/papers.md")
    assert out2["json_path"].endswith("out/papers.json")


def test_export_respects_output_and_format_override(conn, tmp_path):
    from plp.pipeline import run_export

    _insert_classified(conn, title="A paper", doi="10.1/y")
    cfg = Config()
    target = tmp_path / "custom" / "report"
    out = run_export(
        conn,
        cfg,
        view="venues",
        output=str(target),
        formats=["markdown"],
    )
    assert "markdown_path" in out
    assert "json_path" not in out  # json suppressed
    md = Path(out["markdown_path"])
    assert md.exists()
    assert md.suffix == ".md"


def test_json_export_includes_classification_fields(conn, tmp_path):
    _insert_classified(conn, title="A paper", doi="10.1/x")
    cfg = Config()
    result = run_view(conn, cfg, view="topics")
    text = render_json(result)
    data = json.loads(text)
    assert data["count"] == 1
    paper = data["papers"][0]
    assert paper["classification"]["topic"] == "type-systems"
    assert paper["classification"]["confidence"] == 0.9
    # determinism
    assert render_json(result) == text
    # Abstract is NOT included by default.
    assert "abstract" not in paper

    target = tmp_path / "out.json"
    write_json(result, target)
    assert json.loads(target.read_text())["count"] == 1


def test_export_abstract_flag_opt_in(conn, tmp_path):
    # Insert a paper with an arxiv-sourced abstract.
    rec = PaperRecord(
        title="A paper with an abstract",
        authors=["Alice"],
        year=2024,
        published="2024-01-01T00:00:00Z",
        venue="POPL",
        abstract="We present a lovely linear type system.",
        abstract_source="arxiv",
        doi="10.1145/with.abs",
        sources=["arxiv"],
    )
    pid, _ = db.upsert_paper(conn, rec)
    conn.execute(
        "UPDATE papers SET topic='type-systems' WHERE id=?", (pid,)
    )
    cfg = Config()
    result = run_view(conn, cfg, view="topics")

    # Default: no abstract in either output.
    md_plain = render_markdown(result)
    assert "linear type system" not in md_plain.lower()
    js_plain = json.loads(render_json(result))
    assert "abstract" not in js_plain["papers"][0]

    # Opt-in: abstract + provenance appear.
    md_rich = render_markdown(result, include_abstract=True)
    assert "linear type system" in md_rich.lower()
    assert "source: arxiv" in md_rich
    js_rich = json.loads(render_json(result, include_abstract=True))
    p = js_rich["papers"][0]
    assert p["abstract"] == "We present a lovely linear type system."
    assert p["abstract_source"] == "arxiv"
