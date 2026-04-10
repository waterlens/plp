"""Normalization helpers used for matching/dedup across sources."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Optional


_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_ARXIV_VERSION_RE = re.compile(r"v\d+$")
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_XML_TAG_RE = re.compile(r"<[^>]+>")
# Common JATS paragraph-ish tags that should end up as whitespace, not nothing.
_JATS_BLOCK_TAG_RE = re.compile(
    r"</?(?:jats:)?(?:p|sec|title|list-item|abstract|br)\b[^>]*>",
    re.IGNORECASE,
)


def normalize_title(title: Optional[str]) -> str:
    """Return a canonical form of a title suitable for equality matching.

    - Unicode-normalized (NFKC)
    - lowercased
    - leading article stripped
    - punctuation stripped
    - whitespace collapsed
    """
    if not title:
        return ""
    t = unicodedata.normalize("NFKC", title)
    t = t.strip().lower()
    t = _LEADING_ARTICLE_RE.sub("", t)
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def strip_jats_markup(text: Optional[str]) -> Optional[str]:
    """Return ``text`` with JATS/XML tags stripped and entities decoded.

    Crossref ``abstract`` fields routinely arrive as JATS-like fragments
    (``<jats:p>...</jats:p>``, sometimes with nested ``<jats:italic>``,
    ``<jats:sub>``, etc.) which aren't well-formed XML documents. We
    therefore do a conservative regex strip:

    1. Replace block-level JATS tags with a space (so adjacent paragraphs
       don't fuse).
    2. Remove any remaining tags.
    3. Decode HTML/XML entities (``&amp;``, ``&#8211;``, ...).
    4. Collapse whitespace.

    Returns ``None`` for falsy input.
    """
    if not text:
        return None
    s = _JATS_BLOCK_TAG_RE.sub(" ", text)
    s = _XML_TAG_RE.sub("", s)
    s = html.unescape(s)
    s = _WS_RE.sub(" ", s).strip()
    # Many Crossref entries start with a literal "Abstract " prefix.
    if s.lower().startswith("abstract "):
        s = s[len("abstract "):].lstrip()
    return s or None


def normalize_arxiv_id(arxiv_id: Optional[str]) -> Optional[str]:
    """Strip the version suffix (``v2``) from an arXiv id.

    Accepts URLs, bare ids, old-style ``cs.PL/0101001`` form, or ``None``.
    Returns ``None`` when ``arxiv_id`` is falsy.
    """
    if not arxiv_id:
        return None
    s = arxiv_id.strip()
    # Strip URL prefix if present.
    for prefix in ("http://arxiv.org/abs/", "https://arxiv.org/abs/", "arXiv:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    # Drop version suffix (e.g. "2301.12345v2" -> "2301.12345").
    s = _ARXIV_VERSION_RE.sub("", s)
    return s or None


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Return a lowercased DOI without URL prefix."""
    if not doi:
        return None
    s = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return s.lower() or None


def normalize_dblp_key(key: Optional[str]) -> Optional[str]:
    """Return a stripped DBLP key (``conf/popl/Foo23``)."""
    if not key:
        return None
    s = key.strip()
    for prefix in ("https://dblp.org/rec/", "http://dblp.org/rec/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s.endswith(".html"):
        s = s[: -len(".html")]
    return s or None


def dedupe_key(
    *,
    doi: Optional[str],
    arxiv_id: Optional[str],
    dblp_key: Optional[str],
    normalized_title: str,
    year: Optional[int],
) -> tuple[str, str]:
    """Return a ``(kind, value)`` tuple used as the canonical match key.

    Precedence order follows the spec:
    DOI > arXiv id > DBLP key > normalized title (+ year).
    """
    if doi:
        return ("doi", doi)
    if arxiv_id:
        return ("arxiv", arxiv_id)
    if dblp_key:
        return ("dblp", dblp_key)
    if normalized_title:
        year_tag = str(year) if year is not None else "?"
        return ("title", f"{normalized_title}|{year_tag}")
    return ("title", "")
