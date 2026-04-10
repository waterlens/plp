from pathlib import Path

from plp.config import DblpPacmplConfig
from plp.sources import arxiv
from plp.sources.dblp import api as dblp_api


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


def test_dblp_parse_pacmpl_bht_xml():
    text = (FIXTURES / "dblp_pacmpl_sample.xml").read_text(encoding="utf-8")
    pubs = dblp_api.parse_bht_xml(text)
    # 4 <article> elements in the fixture.
    assert len(pubs) == 4
    first = pubs[0]
    assert first.kind == "article"
    assert first.key == "journals/pacmpl/BergstrasserGLZ24"
    # Trailing period stripped.
    assert first.title == "Ramsey Quantifiers in Linear Arithmetics"
    # Three authors, unicode preserved.
    assert first.authors == [
        "Pascal Bergsträßer",
        "Moses Ganardi",
        "Anthony W. Lin",
    ]
    assert first.year == 2024
    assert first.number == "POPL"
    # DOI extracted from the <ee type="oa"> element, not the Wikidata one.
    assert first.doi == "10.1145/3632843"
    # Non-DOI EE URLs survive in ee_urls.
    assert "https://www.wikidata.org/entity/Q130972766" in first.ee_urls
    assert first.dblp_url == "https://dblp.org/db/journals/pacmpl/pacmpl8.html#BergstrasserGLZ24"


def test_dblp_parse_conf_bht_xml():
    text = (FIXTURES / "dblp_conf_sample.xml").read_text(encoding="utf-8")
    pubs = dblp_api.parse_bht_xml(text)
    assert len(pubs) == 2
    first = pubs[0]
    assert first.kind == "inproceedings"
    assert first.key == "conf/esop/FooB24"
    assert first.title == "Typed Foo for ESOP"
    assert first.booktitle == "ESOP (1)"
    assert first.number is None  # conf entries don't carry <number>
    assert first.doi == "10.1007/978-3-031-00000-0_1"
    assert first.authors == ["Alice Foo", "Bob Bar"]


def test_dblp_raw_to_record_stamps_venue_and_sources():
    text = (FIXTURES / "dblp_pacmpl_sample.xml").read_text(encoding="utf-8")
    pubs = dblp_api.parse_bht_xml(text)
    rec = dblp_api.raw_to_record(pubs[0], venue_label="POPL")
    assert rec.venue == "POPL"
    assert rec.dblp_key == "journals/pacmpl/BergstrasserGLZ24"
    assert rec.doi == "10.1145/3632843"
    assert rec.sources == ["dblp"]
    # DBLP HTML URL comes through as a source_url.
    assert any("dblp.org" in u for u in rec.source_urls)
    # published is derived from year.
    assert rec.published == "2024-01-01"


def test_dblp_pacmpl_section_venue_mapping():
    cfg = DblpPacmplConfig()
    # Default sections map OOPSLA/OOPSLA1/OOPSLA2 all to "OOPSLA".
    assert dblp_api._match_venue_for_number("OOPSLA2", cfg.sections) == "OOPSLA"
    assert dblp_api._match_venue_for_number("POPL", cfg.sections) == "POPL"
    assert dblp_api._match_venue_for_number("SAS", cfg.sections) is None
    # Unknown / None fall through.
    assert dblp_api._match_venue_for_number(None, cfg.sections) is None


def test_dblp_pacmpl_volume_range():
    cfg = DblpPacmplConfig(first_volume=1, first_year=2017)
    rng = dblp_api._pacmpl_volume_range(cfg, year_min=2022, year_max=2024)
    assert list(rng) == [6, 7, 8]


def test_dblp_slug_from_stream():
    assert dblp_api._slug_from_stream("conf/esop") == "esop"
    assert dblp_api._slug_from_stream("conf/esop/") == "esop"
    assert dblp_api._slug_from_stream("journals/pacmpl") == "pacmpl"


def test_dblp_parse_bad_xml_returns_empty():
    assert dblp_api.parse_bht_xml("not xml") == []
    # Well-formed XML with no article/inproceedings → empty list.
    assert dblp_api.parse_bht_xml("<bht><h1>empty</h1></bht>") == []
