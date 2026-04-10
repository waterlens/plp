"""Markdown exporter.

Given a ``ViewResult``, render a deterministic Markdown document with
the view's groups already ordered. Output is written atomically via
``atomic_write_text``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from plp.exporters import atomic_write_text
from plp.views import ViewResult


def _row_list(row: sqlite3.Row, key: str) -> list[str]:
    if key not in row.keys():
        return []
    raw = row[key]
    if not raw:
        return []
    try:
        value = json.loads(raw)
        return [str(v) for v in value if v]
    except json.JSONDecodeError:
        return []


def _fmt_authors(authors: list[str]) -> str:
    if not authors:
        return ""
    if len(authors) <= 5:
        return ", ".join(authors)
    return ", ".join(authors[:5]) + ", et al."


def _fmt_links(row: sqlite3.Row) -> str:
    links: list[tuple[str, str]] = []
    if row["pdf_url"]:
        links.append(("pdf", row["pdf_url"]))
    if row["doi"]:
        links.append(("doi", f"https://doi.org/{row['doi']}"))
    if row["arxiv_id"]:
        links.append(("arxiv", f"https://arxiv.org/abs/{row['arxiv_id']}"))
    if row["dblp_key"]:
        links.append(("dblp", f"https://dblp.org/rec/{row['dblp_key']}.html"))
    # ACM DL link if the paper has a joined ACM row.
    if "acm_dl_url" in row.keys() and row["acm_dl_url"]:
        links.append(("acm", row["acm_dl_url"]))
    for url in _row_list(row, "source_urls"):
        if not any(u == url for _, u in links):
            links.append(("link", url))
    return " · ".join(f"[{label}]({url})" for label, url in links)


def _render_paper(row: sqlite3.Row, *, include_abstract: bool) -> list[str]:
    title = row["title"] or "(untitled)"
    authors = _fmt_authors(_row_list(row, "authors"))
    year = row["year"]
    venue = row["venue"] or ""
    header = f"- **{title}**"
    if authors or year or venue:
        meta_parts: list[str] = []
        if authors:
            meta_parts.append(authors)
        if year:
            meta_parts.append(str(year))
        if venue:
            meta_parts.append(venue)
        header += f"  \n  _{' · '.join(meta_parts)}_"
    links = _fmt_links(row)
    if links:
        header += f"  \n  {links}"
    secondary = _row_list(row, "secondary_topics")
    if secondary:
        header += f"  \n  secondary: {', '.join(secondary)}"
    # When not grouped by topic, surface the primary topic inline.
    topic = row["topic"]
    if topic:
        header += f"  \n  topic: {topic}"
    confidence = row["confidence"]
    if confidence is not None:
        header += f"  \n  confidence: {confidence:.2f}"
    reason = row["reason"]
    if reason:
        header += f"  \n  reason: {reason}"
    # Abstracts are opt-in. When included, we also stamp the
    # provenance so the reader knows whether it came from arXiv or
    # Crossref (reuse terms vary by publisher).
    if include_abstract:
        abstract = row["abstract"]
        if abstract:
            source = (
                row["abstract_source"]
                if "abstract_source" in row.keys() and row["abstract_source"]
                else "unknown"
            )
            header += f"  \n  abstract _(source: {source})_: {abstract}"
    return [header, ""]


def render_markdown(view_result: ViewResult, *, include_abstract: bool = False) -> str:
    spec = view_result.spec
    filters = view_result.filters
    lines: list[str] = []
    titles = {
        "latest": "Latest Papers",
        "arxiv": "Latest arXiv Preprints",
        "venues": "Conference Papers",
        "acm": "ACM-Indexed Papers",
        "topics": "Programming Languages Papers",
        "uncategorized": "Uncategorized / Unclassified Papers",
    }
    lines.append(f"# {titles.get(spec.name, spec.name.title())}")
    lines.append("")
    total = sum(len(rows) for _, rows in view_result.groups)
    meta_bits = [f"view: `{spec.name}`", f"total: {total}"]
    if filters.source:
        meta_bits.append(f"source: {', '.join(filters.source)}")
    if filters.venue:
        meta_bits.append(f"venue: {', '.join(filters.venue)}")
    if filters.year:
        meta_bits.append(f"year: {filters.year}")
    if filters.year_min or filters.year_max:
        meta_bits.append(
            f"year: {filters.year_min or '*'}..{filters.year_max or '*'}"
        )
    if filters.topic:
        meta_bits.append(f"topic: {', '.join(filters.topic)}")
    if filters.since:
        meta_bits.append(f"since: {filters.since}")
    if filters.limit:
        meta_bits.append(f"limit: {filters.limit}")
    lines.append(" · ".join(meta_bits))
    lines.append("")

    group_by = filters.group_by or spec.default_group_by
    for label, rows in view_result.groups:
        if not rows:
            continue
        if group_by != "none" and label:
            lines.append(f"## {label}")
            lines.append("")
            lines.append(f"_{len(rows)} paper(s)_")
            lines.append("")
        for row in rows:
            lines.extend(_render_paper(row, include_abstract=include_abstract))
        lines.append("")

    return "\n".join(lines) + "\n"


def write_markdown(
    view_result: ViewResult,
    path: str | Path,
    *,
    include_abstract: bool = False,
) -> Path:
    return atomic_write_text(
        path, render_markdown(view_result, include_abstract=include_abstract)
    )
