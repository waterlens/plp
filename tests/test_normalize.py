from plp.normalize import (
    dedupe_key,
    normalize_arxiv_id,
    normalize_dblp_key,
    normalize_doi,
    normalize_title,
    strip_jats_markup,
)


def test_normalize_title_strips_punct_and_articles():
    assert normalize_title("The Next 700 Programming Languages!") == "next 700 programming languages"
    assert normalize_title("  A  Nice\tTitle  ") == "nice title"
    assert normalize_title("An example of semantics") == "example of semantics"


def test_normalize_title_unicode():
    assert normalize_title("Café Latté") == "café latté"


def test_normalize_title_empty():
    assert normalize_title(None) == ""
    assert normalize_title("") == ""


def test_normalize_arxiv_id_strips_version_and_url():
    assert normalize_arxiv_id("2301.12345v2") == "2301.12345"
    assert normalize_arxiv_id("http://arxiv.org/abs/2301.12345v1") == "2301.12345"
    assert normalize_arxiv_id("arXiv:2301.12345") == "2301.12345"
    assert normalize_arxiv_id(None) is None
    assert normalize_arxiv_id("") is None


def test_normalize_doi_lowercases_and_strips_prefix():
    assert normalize_doi("https://doi.org/10.1145/ABCD.1234") == "10.1145/abcd.1234"
    assert normalize_doi("doi:10.1/2") == "10.1/2"
    assert normalize_doi(None) is None


def test_normalize_dblp_key_strips_suffix_and_prefix():
    assert normalize_dblp_key("https://dblp.org/rec/conf/popl/Foo23.html") == "conf/popl/Foo23"
    assert normalize_dblp_key("conf/popl/Foo23") == "conf/popl/Foo23"
    assert normalize_dblp_key(None) is None


def test_strip_jats_markup_basic():
    raw = "<jats:p>Hello <jats:italic>world</jats:italic>.</jats:p>"
    assert strip_jats_markup(raw) == "Hello world."


def test_strip_jats_markup_decodes_entities():
    raw = "<jats:p>A &amp; B &ndash; see &#8220;foo&#8221;.</jats:p>"
    out = strip_jats_markup(raw)
    assert "A & B" in out
    assert "see" in out


def test_strip_jats_markup_joins_paragraphs_with_space():
    raw = "<jats:p>First.</jats:p><jats:p>Second.</jats:p>"
    assert strip_jats_markup(raw) == "First. Second."


def test_strip_jats_markup_strips_leading_abstract_prefix():
    raw = "Abstract <jats:p>We prove X.</jats:p>"
    assert strip_jats_markup(raw) == "We prove X."


def test_strip_jats_markup_empty_and_none():
    assert strip_jats_markup(None) is None
    assert strip_jats_markup("") is None
    assert strip_jats_markup("<jats:p></jats:p>") is None


def test_dedupe_key_precedence():
    assert dedupe_key(
        doi="10.1/x", arxiv_id="2301.1", dblp_key="conf/p/Foo23",
        normalized_title="t", year=2023,
    ) == ("doi", "10.1/x")
    assert dedupe_key(
        doi=None, arxiv_id="2301.1", dblp_key="conf/p/Foo23",
        normalized_title="t", year=2023,
    ) == ("arxiv", "2301.1")
    assert dedupe_key(
        doi=None, arxiv_id=None, dblp_key="conf/p/Foo23",
        normalized_title="t", year=2023,
    ) == ("dblp", "conf/p/Foo23")
    assert dedupe_key(
        doi=None, arxiv_id=None, dblp_key=None,
        normalized_title="a title", year=2023,
    ) == ("title", "a title|2023")
