"""View modes: compose filters + sort + grouping for read-only queries.

Views never mutate paper records. Each view returns a list of groups
in presentation order, where each group is ``(label, [Row, ...])``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from plp.config import Config


VALID_VIEWS = ("latest", "arxiv", "venues", "acm", "topics", "uncategorized")
VALID_GROUP_BY = ("none", "topic", "venue", "year")


@dataclass
class ViewFilters:
    """User-provided filters. Any field left ``None`` is not applied."""

    source: Optional[list[str]] = None
    venue: Optional[list[str]] = None
    year: Optional[int] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    topic: Optional[list[str]] = None
    since: Optional[str] = None  # YYYY-MM-DD or ISO
    limit: Optional[int] = None
    classified: Optional[bool] = None  # True=only classified, False=only unclassified
    group_by: Optional[str] = None  # override the view's default grouping


@dataclass
class ViewSpec:
    """Default behavior for each named view."""

    name: str
    # Defaults; user filters override these where meaningful.
    default_source: Optional[list[str]] = None
    default_group_by: str = "none"
    default_sort: str = "newest"  # "newest" | "taxonomy" | "updated"
    require_acm_indexed: bool = False
    only_uncategorized: bool = False
    output_basename: str = "papers"


VIEWS: dict[str, ViewSpec] = {
    "latest": ViewSpec(
        name="latest",
        default_sort="updated",
        output_basename="latest",
    ),
    "arxiv": ViewSpec(
        name="arxiv",
        default_source=["arxiv"],
        default_sort="newest",
        output_basename="arxiv",
    ),
    "venues": ViewSpec(
        name="venues",
        default_source=["dblp"],
        default_sort="newest",
        default_group_by="venue",
        output_basename="venues",
    ),
    "acm": ViewSpec(
        name="acm",
        default_sort="newest",
        default_group_by="venue",
        require_acm_indexed=True,
        output_basename="acm",
    ),
    "topics": ViewSpec(
        name="topics",
        default_sort="taxonomy",
        default_group_by="topic",
        output_basename="topics",
    ),
    "uncategorized": ViewSpec(
        name="uncategorized",
        default_sort="updated",
        only_uncategorized=True,
        output_basename="uncategorized",
    ),
}


# ---------------------------------------------------------------------------
# query building


def _source_like(source: str) -> str:
    """SQL LIKE pattern matching a JSON-encoded sources list entry."""
    return f'%"{source}"%'


def build_filter_sql(
    spec: ViewSpec, filters: ViewFilters
) -> tuple[str, list[Any]]:
    """Compose WHERE clauses + params for a query joining papers with acm_index."""
    clauses: list[str] = []
    params: list[Any] = []

    # Source filter (view default + user override).
    effective_sources: Optional[list[str]] = (
        filters.source if filters.source else spec.default_source
    )
    if effective_sources:
        src_clauses: list[str] = []
        for s in effective_sources:
            src_clauses.append("p.sources LIKE ?")
            params.append(_source_like(s))
        clauses.append("(" + " OR ".join(src_clauses) + ")")

    # Venue filter.
    if filters.venue:
        placeholders = ",".join("?" * len(filters.venue))
        clauses.append(f"p.venue IN ({placeholders})")
        params.extend(filters.venue)

    # Year / year range filters.
    if filters.year is not None:
        clauses.append("p.year = ?")
        params.append(filters.year)
    if filters.year_min is not None:
        clauses.append("p.year >= ?")
        params.append(filters.year_min)
    if filters.year_max is not None:
        clauses.append("p.year <= ?")
        params.append(filters.year_max)

    # Topic filter.
    if filters.topic:
        placeholders = ",".join("?" * len(filters.topic))
        clauses.append(f"p.topic IN ({placeholders})")
        params.extend(filters.topic)

    # Since filter (applies to published and, as fallback, updated_at).
    if filters.since:
        clauses.append("(COALESCE(p.published, p.updated_at) >= ?)")
        params.append(filters.since)

    # Classified/unclassified.
    if filters.classified is True:
        clauses.append("p.topic IS NOT NULL AND p.topic != 'uncategorized'")
    elif filters.classified is False:
        clauses.append("(p.topic IS NULL OR p.topic = 'uncategorized')")

    # View-specific.
    if spec.only_uncategorized:
        clauses.append("(p.topic IS NULL OR p.topic = 'uncategorized')")
    if spec.require_acm_indexed:
        clauses.append("a.status = 'indexed'")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def _order_sql(spec: ViewSpec) -> str:
    if spec.default_sort == "updated":
        return "ORDER BY COALESCE(p.updated_at, '') DESC, p.id DESC"
    if spec.default_sort == "taxonomy":
        # Taxonomy order is applied by the group builder; within a group
        # we sort newest first.
        return "ORDER BY COALESCE(p.year, 0) DESC, COALESCE(p.published, '') DESC, p.id DESC"
    # "newest"
    return "ORDER BY COALESCE(p.year, 0) DESC, COALESCE(p.published, '') DESC, p.id DESC"


def fetch_rows(
    conn: sqlite3.Connection, spec: ViewSpec, filters: ViewFilters
) -> list[sqlite3.Row]:
    where_sql, params = build_filter_sql(spec, filters)
    order_sql = _order_sql(spec)
    limit_sql = ""
    if filters.limit and filters.limit > 0:
        limit_sql = " LIMIT ?"
        params = list(params) + [filters.limit]
    sql = f"""
        SELECT p.*,
               a.status       AS acm_status,
               a.acm_doi_url  AS acm_doi_url,
               a.acm_dl_url   AS acm_dl_url,
               a.acm_article_id AS acm_article_id,
               c.member       AS crossref_member,
               c.publisher    AS crossref_publisher,
               c.container_title AS crossref_container,
               c.status       AS crossref_status
          FROM papers p
     LEFT JOIN acm_index a          ON a.paper_id = p.id
     LEFT JOIN crossref_enrichment c ON c.paper_id = p.id
        {where_sql}
        {order_sql}{limit_sql}
    """
    return conn.execute(sql, params).fetchall()


# ---------------------------------------------------------------------------
# grouping


def _group_key(row: sqlite3.Row, group_by: str) -> str:
    if group_by == "topic":
        return row["topic"] or "uncategorized"
    if group_by == "venue":
        return row["venue"] or "(unknown venue)"
    if group_by == "year":
        return str(row["year"]) if row["year"] is not None else "(unknown year)"
    return ""


def group_rows(
    rows: list[sqlite3.Row],
    spec: ViewSpec,
    filters: ViewFilters,
    taxonomy_labels: list[str],
) -> list[tuple[str, list[sqlite3.Row]]]:
    group_by = filters.group_by or spec.default_group_by
    if group_by == "none":
        return [("", list(rows))]

    buckets: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        buckets.setdefault(_group_key(row, group_by), []).append(row)

    if group_by == "topic":
        # Use taxonomy order for stable presentation.
        ordered: list[tuple[str, list[sqlite3.Row]]] = []
        for label in taxonomy_labels:
            if label in buckets:
                ordered.append((label, buckets.pop(label)))
        # Anything left (custom/legacy topics, or "uncategorized") goes
        # at the end in name order.
        for label in sorted(buckets):
            ordered.append((label, buckets[label]))
        return ordered

    if group_by == "year":
        return sorted(
            buckets.items(),
            key=lambda kv: (kv[0] != "(unknown year)", kv[0]),
            reverse=True,
        )

    if group_by == "venue":
        return sorted(
            buckets.items(), key=lambda kv: kv[0].lower()
        )

    return [("", list(rows))]


# ---------------------------------------------------------------------------
# top-level entry point


@dataclass
class ViewResult:
    spec: ViewSpec
    filters: ViewFilters
    rows: list[sqlite3.Row]
    groups: list[tuple[str, list[sqlite3.Row]]]

    def flat(self) -> list[sqlite3.Row]:
        out: list[sqlite3.Row] = []
        for _, group_rows in self.groups:
            out.extend(group_rows)
        return out


def get_view_spec(name: str) -> ViewSpec:
    if name not in VIEWS:
        raise ValueError(
            f"unknown view: {name!r} (expected one of {sorted(VIEWS)})"
        )
    return VIEWS[name]


def run_view(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    view: str,
    filters: Optional[ViewFilters] = None,
) -> ViewResult:
    spec = get_view_spec(view)
    filters = filters or ViewFilters()
    rows = fetch_rows(conn, spec, filters)
    groups = group_rows(rows, spec, filters, cfg.taxonomy_labels())
    return ViewResult(spec=spec, filters=filters, rows=rows, groups=groups)
