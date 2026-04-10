"""Internal data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PaperRecord:
    """A normalized paper record prior to DB upsert.

    Values default to ``None``/empty so merges never overwrite richer data
    already in SQLite with nothing.
    """

    title: str
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    published: Optional[str] = None  # ISO date string
    venue: Optional[str] = None
    abstract: Optional[str] = None
    abstract_source: Optional[str] = None  # "arxiv" | "crossref" | ...
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None  # normalized, no version suffix
    dblp_key: Optional[str] = None
    source_urls: list[str] = field(default_factory=list)
    pdf_url: Optional[str] = None
    sources: list[str] = field(default_factory=list)


@dataclass
class Classification:
    """Validated classifier output."""

    topic: str
    secondary_topics: list[str]
    confidence: float
    reason: str
    keywords: list[str]
