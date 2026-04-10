from pathlib import Path

from plp.sources import arxiv, dblp


FIXTURES = Path(__file__).parent / "fixtures"


def test_arxiv_parse_feed():
    text = (FIXTURES / "arxiv_sample.xml").read_text(encoding="utf-8")
    papers, total = arxiv.parse_feed(text)
    assert total == 2
    assert len(papers) == 2

    first = papers[0]
    assert first.title == "A Linear Type System for Foo"
    assert first.arxiv_id == "2401.00001"  # version stripped
    assert first.authors == ["Alice Example", "Bob Example"]
    assert first.published.startswith("2024-01-01")
    assert first.year == 2024
    assert first.doi == "10.1145/abcd.1234"
    assert "arxiv" in first.sources
    assert first.pdf_url.endswith("2401.00001v2")
    assert first.venue == "arXiv:cs.PL"

    second = papers[1]
    assert second.arxiv_id == "2312.00123"


def test_dblp_hit_to_record_list_authors():
    import json

    text = (FIXTURES / "dblp_sample.json").read_text(encoding="utf-8")
    hits = dblp.parse_hits(text)
    assert len(hits) == 2

    rec = dblp.hit_to_record(hits[0], venue_label="POPL")
    assert rec is not None
    assert rec.title == "A Linear Type System for Foo"  # trailing dot stripped
    assert rec.year == 2024
    assert rec.authors == ["Alice Example", "Bob Example"]
    assert rec.dblp_key == "conf/popl/ExampleE24"
    assert rec.doi == "10.1145/abcd.1234"
    assert rec.venue == "POPL"
    assert rec.sources == ["dblp"]


def test_dblp_hit_to_record_single_author():
    import json
    text = (FIXTURES / "dblp_sample.json").read_text(encoding="utf-8")
    hits = dblp.parse_hits(text)
    rec = dblp.hit_to_record(hits[1], venue_label="PLDI")
    assert rec is not None
    assert rec.authors == ["Carol Example"]
    assert rec.year == 2023
    assert rec.venue == "PLDI"


def test_dblp_parse_empty_on_bad_json():
    assert dblp.parse_hits("not json") == []
    assert dblp.parse_hits('{"result": {}}') == []
