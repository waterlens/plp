"""DBLP source.

Uses DBLP's public publication search API (JSON). For each configured
venue we run one or more queries (to cover e.g. POPL papers that now
ship through the PACMPL journal). Paginates with ``f``/``h`` parameters.

DBLP has no abstracts and no PDFs, so records from this source are
primarily DBLP keys + DOI + authors/title/year/venue which is enough for
dedup and for export.

Known limitations:
- DBLP coverage for PACMPL-carried POPL/ICFP/OOPSLA papers depends on
  how the user's queries match the PACMPL stream.
- DBLP rate limits are polite; we insert a configurable delay.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import httpx

from plp.cache import RequestCache
from plp.config import DblpConfig
from plp.models import PaperRecord
from plp.normalize import normalize_dblp_key, normalize_doi


log = logging.getLogger("plp.dblp")


@dataclass
class DblpFetchResult:
    papers_seen: int
    queries_run: int
    stopped_reason: str


def parse_hits(json_text: str) -> list[dict[str, Any]]:
    """Return the list of raw DBLP hit dicts from a search response body."""
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        log.warning("failed to parse dblp json: %s", e)
        return []
    try:
        return list(data["result"]["hits"].get("hit", []))
    except (KeyError, TypeError):
        return []


def hit_to_record(hit: dict[str, Any], venue_label: str) -> Optional[PaperRecord]:
    """Convert a single DBLP hit into a ``PaperRecord``.

    The DBLP JSON schema nests interesting fields under ``info``.
    """
    info = hit.get("info") or {}
    title = (info.get("title") or "").strip().rstrip(".")
    if not title:
        return None

    year_raw = info.get("year")
    try:
        year = int(year_raw) if year_raw is not None else None
    except (TypeError, ValueError):
        year = None

    # authors: may be {"author": {...}} or {"author": [{...}, {...}]}
    authors_list: list[str] = []
    author_field = (info.get("authors") or {}).get("author")
    if author_field:
        if isinstance(author_field, list):
            for a in author_field:
                if isinstance(a, dict):
                    name = a.get("text", "")
                elif isinstance(a, str):
                    name = a
                else:
                    name = ""
                if name:
                    authors_list.append(str(name).strip())
        elif isinstance(author_field, dict):
            name = author_field.get("text", "")
            if name:
                authors_list.append(str(name).strip())
        elif isinstance(author_field, str):
            authors_list.append(author_field.strip())

    dblp_key = normalize_dblp_key(info.get("key"))
    doi = normalize_doi(info.get("doi"))
    ee = info.get("ee")
    source_urls: list[str] = []
    if isinstance(ee, str):
        source_urls.append(ee)
    elif isinstance(ee, list):
        for item in ee:
            if isinstance(item, str):
                source_urls.append(item)
            elif isinstance(item, dict) and item.get("text"):
                source_urls.append(str(item["text"]))

    url = info.get("url")
    if isinstance(url, str) and url not in source_urls:
        source_urls.append(url)

    # DBLP "venue" may be a stream name or list; prefer the user's venue
    # label which is more readable.
    venue = venue_label
    return PaperRecord(
        title=title,
        authors=authors_list,
        year=year,
        published=f"{year}-01-01" if year else None,
        venue=venue,
        abstract=None,
        doi=doi,
        arxiv_id=None,
        dblp_key=dblp_key,
        source_urls=source_urls,
        pdf_url=None,
        sources=["dblp"],
    )


def _request_page(
    client: httpx.Client,
    cache: RequestCache,
    *,
    cfg: DblpConfig,
    query: str,
    offset: int,
    bypass_cache: bool,
) -> tuple[str, bool]:
    params = {
        "q": query,
        "format": "json",
        "h": str(cfg.page_size),
        "f": str(offset),
    }
    hit = cache.get(
        source="dblp", endpoint="search/publ", params=params, bypass=bypass_cache
    )
    if hit is not None:
        log.debug("dblp cache hit q=%r offset=%d", query, offset)
        return hit.body, True

    log.info("dblp GET q=%r offset=%d h=%d", query, offset, cfg.page_size)
    resp = client.get(cfg.base_url, params=params)
    resp.raise_for_status()
    body = resp.text
    cache.put(
        source="dblp",
        endpoint="search/publ",
        params=params,
        body=body,
        status_code=resp.status_code,
        is_empty=False,
        ttl_kind="recent" if offset == 0 else "stable",
    )
    return body, False


def _in_year_range(
    record: PaperRecord, year_min: Optional[int], year_max: Optional[int]
) -> bool:
    if record.year is None:
        return True  # don't silently drop year-less records
    if year_min is not None and record.year < year_min:
        return False
    if year_max is not None and record.year > year_max:
        return False
    return True


def fetch(
    *,
    cfg: DblpConfig,
    cache: RequestCache,
    upsert: Callable[[PaperRecord], tuple[int, str]],
    load_checkpoint: Callable[[str], dict],
    save_checkpoint: Callable[[str, dict, Optional[str]], None],
    bypass_cache: bool = False,
    stop_event: Optional[object] = None,
) -> DblpFetchResult:
    """Fetch configured DBLP venues.

    ``load_checkpoint(query_key)`` and ``save_checkpoint(query_key, ckpt, err)``
    persist per-(venue, query) state in ``source_state``.
    """
    # Effective year range
    current_year = datetime.now(timezone.utc).year
    if cfg.year_min is None and cfg.year_max is None:
        year_min = current_year - max(0, cfg.refresh_window_years) + 1
        year_max = current_year
    else:
        year_min = cfg.year_min
        year_max = cfg.year_max

    papers_seen = 0
    queries_run = 0
    stopped = "ok"

    def _should_stop() -> bool:
        if stop_event is None:
            return False
        is_set = getattr(stop_event, "is_set", None)
        return bool(is_set and is_set())

    try:
        with httpx.Client(
            timeout=60.0,
            headers={"User-Agent": "plp/0.1"},
            follow_redirects=True,
        ) as client:
            for venue in cfg.venues:
                venue_name = venue.get("name") or "unknown"
                queries = venue.get("queries") or []
                if not queries:
                    continue
                for query in queries:
                    if _should_stop():
                        stopped = "interrupted"
                        return DblpFetchResult(papers_seen, queries_run, stopped)

                    query_key = f"{venue_name}::{query}"
                    ckpt = load_checkpoint(query_key) or {}
                    offset = int(ckpt.get("offset", 0))
                    pages_this_query = 0

                    while pages_this_query < cfg.max_pages:
                        if _should_stop():
                            stopped = "interrupted"
                            return DblpFetchResult(papers_seen, queries_run, stopped)

                        try:
                            body, cache_hit = _request_page(
                                client,
                                cache,
                                cfg=cfg,
                                query=query,
                                offset=offset,
                                bypass_cache=bypass_cache,
                            )
                        except httpx.HTTPError as e:
                            log.warning(
                                "dblp HTTP error on %s offset=%d: %s",
                                query_key,
                                offset,
                                e,
                            )
                            save_checkpoint(
                                query_key,
                                {"offset": offset},
                                f"http_error: {e}",
                            )
                            break

                        hits = parse_hits(body)
                        pages_this_query += 1
                        if not hits:
                            # End of this query's results — reset offset
                            # to 0 so the next run re-checks the newest
                            # items. DBLP returns newest first with the
                            # default sort.
                            save_checkpoint(query_key, {"offset": 0}, None)
                            break

                        for hit in hits:
                            rec = hit_to_record(hit, venue_name)
                            if rec is None:
                                continue
                            if not _in_year_range(rec, year_min, year_max):
                                continue
                            upsert(rec)
                            papers_seen += 1

                        offset += cfg.page_size
                        save_checkpoint(query_key, {"offset": offset}, None)
                        if not cache_hit:
                            time.sleep(cfg.request_delay_seconds)

                        if len(hits) < cfg.page_size:
                            save_checkpoint(query_key, {"offset": 0}, None)
                            break

                    queries_run += 1

    except httpx.HTTPError as e:
        log.warning("dblp HTTP error: %s", e)
        stopped = "http_error"

    return DblpFetchResult(
        papers_seen=papers_seen,
        queries_run=queries_run,
        stopped_reason=stopped,
    )
