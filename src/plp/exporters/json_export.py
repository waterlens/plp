"""JSON exporter.

Given a ``ViewResult``, produce a deterministic JSON document listing
the selected papers with source, Crossref, ACM, and classification
fields attached. Writes are atomic.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from plp.exporters import atomic_write_text
from plp.views import ViewResult


def _json_list(value: Optional[str]) -> list:
    if not value:
        return []
    try:
        out = json.loads(value)
        return out if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []


def _has_column(row: sqlite3.Row, key: str) -> bool:
    return key in row.keys()


def row_to_dict(row: sqlite3.Row, *, include_abstract: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": row["id"],
        "title": row["title"],
        "normalized_title": row["normalized_title"],
        "authors": _json_list(row["authors"]),
        "year": row["year"],
        "published": row["published"],
        "venue": row["venue"],
        # Abstracts are opt-in to reduce payload size and to respect
        # publishers whose reuse terms may restrict redistribution.
        # Provenance (``abstract_source``) is always included when the
        # abstract itself is.
        **(
            {
                "abstract": row["abstract"],
                "abstract_source": row["abstract_source"]
                if "abstract_source" in row.keys()
                else None,
            }
            if include_abstract
            else {}
        ),
        "doi": row["doi"],
        "arxiv_id": row["arxiv_id"],
        "dblp_key": row["dblp_key"],
        "source_urls": _json_list(row["source_urls"]),
        "pdf_url": row["pdf_url"],
        "sources": _json_list(row["sources"]),
        "fetched_at": row["fetched_at"],
        "updated_at": row["updated_at"],
        "classification": {
            "topic": row["topic"],
            "secondary_topics": _json_list(row["secondary_topics"]),
            "confidence": row["confidence"],
            "reason": row["reason"],
            "keywords": _json_list(row["keywords"]),
            "input_hash": row["classification_input_hash"],
            "prompt_version": row["classification_prompt_version"],
            "model": row["classification_model"],
            "taxonomy_hash": row["classification_taxonomy_hash"],
            "classified_at": row["classified_at"],
            "error": row["classification_error"],
        },
    }
    # If the view join supplied Crossref / ACM columns, surface them.
    if _has_column(row, "crossref_status"):
        payload["crossref"] = {
            "status": row["crossref_status"],
            "member": row["crossref_member"],
            "publisher": row["crossref_publisher"],
            "container_title": row["crossref_container"],
        }
    if _has_column(row, "acm_status"):
        payload["acm"] = {
            "status": row["acm_status"],
            "doi_url": row["acm_doi_url"],
            "dl_url": row["acm_dl_url"],
            "article_id": row["acm_article_id"],
        }
    return payload


def render_json(view_result: ViewResult, *, include_abstract: bool = False) -> str:
    groups_out: list[dict[str, Any]] = []
    flat: list[dict[str, Any]] = []
    for label, rows in view_result.groups:
        group_payload = {
            "label": label,
            "count": len(rows),
            "papers": [row_to_dict(r, include_abstract=include_abstract) for r in rows],
        }
        groups_out.append(group_payload)
        flat.extend(group_payload["papers"])

    payload = {
        "view": view_result.spec.name,
        "filters": {
            "source": view_result.filters.source,
            "venue": view_result.filters.venue,
            "year": view_result.filters.year,
            "year_min": view_result.filters.year_min,
            "year_max": view_result.filters.year_max,
            "topic": view_result.filters.topic,
            "since": view_result.filters.since,
            "limit": view_result.filters.limit,
            "classified": view_result.filters.classified,
            "group_by": view_result.filters.group_by or view_result.spec.default_group_by,
        },
        "count": len(flat),
        "groups": groups_out,
        "papers": flat,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"


def write_json(
    view_result: ViewResult,
    path: str | Path,
    *,
    include_abstract: bool = False,
) -> Path:
    return atomic_write_text(
        path, render_json(view_result, include_abstract=include_abstract)
    )
