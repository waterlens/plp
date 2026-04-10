"""arXiv source.

Queries the public arXiv Atom API. No API key required. Paginates until
any of the stop conditions:

- ``max_pages`` reached
- a page is empty
- every paper on a page is already known in the DB **and** older than
  the refresh window (so we don't re-download old history forever)
- a paper's published date is older than ``refresh_window_days`` AND it
  has already been seen

Each page is persisted immediately; the checkpoint stored in
``source_state.checkpoint`` lets subsequent runs skip ahead.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, Iterator, Optional

import httpx

from plp.cache import RequestCache
from plp.config import ArxivConfig
from plp.models import PaperRecord
from plp.normalize import normalize_arxiv_id


log = logging.getLogger("plp.arxiv")


ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


@dataclass
class ArxivFetchResult:
    papers_seen: int
    pages_fetched: int
    stopped_reason: str


def _parse_entry(entry: ET.Element) -> Optional[PaperRecord]:
    """Parse a single Atom ``entry`` into a ``PaperRecord``."""
    id_el = entry.find("atom:id", ATOM_NS)
    title_el = entry.find("atom:title", ATOM_NS)
    summary_el = entry.find("atom:summary", ATOM_NS)
    published_el = entry.find("atom:published", ATOM_NS)

    if id_el is None or id_el.text is None:
        return None

    raw_id = id_el.text.strip()
    arxiv_id = normalize_arxiv_id(raw_id)
    title = (title_el.text or "").strip() if title_el is not None else ""
    abstract = (summary_el.text or "").strip() if summary_el is not None else ""
    published = (published_el.text or "").strip() if published_el is not None else ""

    authors = []
    for a in entry.findall("atom:author", ATOM_NS):
        name_el = a.find("atom:name", ATOM_NS)
        if name_el is not None and name_el.text:
            authors.append(name_el.text.strip())

    # Attempt to extract DOI via arxiv:doi element.
    doi_el = entry.find("arxiv:doi", ATOM_NS)
    doi = (doi_el.text or "").strip() if doi_el is not None else None

    # source_urls and pdf_url from <link>
    source_urls: list[str] = []
    pdf_url: Optional[str] = None
    for link in entry.findall("atom:link", ATOM_NS):
        href = link.attrib.get("href")
        if not href:
            continue
        rel = link.attrib.get("rel", "")
        link_type = link.attrib.get("type", "")
        title_attr = link.attrib.get("title", "")
        if link_type == "application/pdf" or title_attr == "pdf":
            pdf_url = href
        if rel == "alternate":
            source_urls.append(href)
    if raw_id not in source_urls:
        source_urls.append(raw_id)

    year: Optional[int] = None
    if published:
        try:
            year = int(published[:4])
        except ValueError:
            year = None

    # <arxiv:primary_category term="cs.PL" />
    category = entry.find("arxiv:primary_category", ATOM_NS)
    venue = None
    if category is not None:
        cat_term = category.attrib.get("term")
        if cat_term:
            venue = f"arXiv:{cat_term}"

    return PaperRecord(
        title=title,
        authors=authors,
        year=year,
        published=published or None,
        venue=venue,
        abstract=abstract or None,
        abstract_source="arxiv" if abstract else None,
        doi=doi,
        arxiv_id=arxiv_id,
        dblp_key=None,
        source_urls=source_urls,
        pdf_url=pdf_url,
        sources=["arxiv"],
    )


def parse_feed(xml_text: str) -> tuple[list[PaperRecord], int]:
    """Parse an Atom feed body.

    Returns ``(papers, total_results)``. ``total_results`` is what arXiv
    reports in ``<opensearch:totalResults>`` (may be ``0`` if missing).
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        log.warning("failed to parse arxiv feed: %s", e)
        return [], 0

    total_el = root.find("opensearch:totalResults", ATOM_NS)
    total = 0
    if total_el is not None and total_el.text:
        try:
            total = int(total_el.text.strip())
        except ValueError:
            total = 0

    papers: list[PaperRecord] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        rec = _parse_entry(entry)
        if rec is None:
            continue
        papers.append(rec)
    return papers, total


def _build_search_query(categories: Iterable[str]) -> str:
    cats = [c.strip() for c in categories if c and c.strip()]
    if not cats:
        return "cat:cs.PL"
    return " OR ".join(f"cat:{c}" for c in cats)


def _request_page(
    client: httpx.Client,
    cache: RequestCache,
    *,
    cfg: ArxivConfig,
    search_query: str,
    start: int,
    bypass_cache: bool,
) -> tuple[str, bool]:
    """Fetch one page (with caching). Returns ``(body, cache_hit)``."""
    params = {
        "search_query": search_query,
        "start": str(start),
        "max_results": str(cfg.page_size),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    hit = cache.get(
        source="arxiv", endpoint="query", params=params, bypass=bypass_cache
    )
    if hit is not None:
        log.debug("arxiv cache hit start=%d", start)
        return hit.body, True

    log.info("arxiv GET start=%d max_results=%d", start, cfg.page_size)
    resp = client.get(cfg.base_url, params=params)
    resp.raise_for_status()
    body = resp.text
    # We only cache successful HTTP responses. Transient failures raise
    # and the caller decides what to do.
    cache.put(
        source="arxiv",
        endpoint="query",
        params=params,
        body=body,
        status_code=resp.status_code,
        is_empty=False,  # fill in after parse if needed
        ttl_kind="recent" if start < cfg.page_size * 2 else "stable",
    )
    return body, False


def fetch(
    *,
    cfg: ArxivConfig,
    cache: RequestCache,
    upsert: Callable[[PaperRecord], tuple[int, str]],
    load_checkpoint: Callable[[], dict],
    save_checkpoint: Callable[[dict, Optional[str]], None],
    bypass_cache: bool = False,
    stop_event: Optional[object] = None,
) -> ArxivFetchResult:
    """Incrementally fetch arXiv papers.

    ``upsert(record) -> (paper_id, action)`` persists each paper in its
    own transaction, so each successful row is durable before we
    advance the checkpoint.
    """
    search_query = _build_search_query(cfg.categories)
    checkpoint = load_checkpoint() or {}
    known_latest_arxiv_id: Optional[str] = checkpoint.get("latest_arxiv_id")

    window_cutoff = (
        datetime.now(timezone.utc) - timedelta(days=max(0, cfg.refresh_window_days))
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    pages_fetched = 0
    papers_seen = 0
    new_latest_published: Optional[str] = checkpoint.get("latest_published")
    new_latest_arxiv_id: Optional[str] = known_latest_arxiv_id
    stopped = "max_pages"

    def _persist_checkpoint(err: Optional[str] = None) -> None:
        save_checkpoint(
            {
                "latest_published": new_latest_published,
                "latest_arxiv_id": new_latest_arxiv_id,
            },
            err,
        )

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
            start = 0
            while pages_fetched < cfg.max_pages:
                if _should_stop():
                    stopped = "interrupted"
                    break

                body, cache_hit = _request_page(
                    client,
                    cache,
                    cfg=cfg,
                    search_query=search_query,
                    start=start,
                    bypass_cache=bypass_cache,
                )
                pages_fetched += 1
                papers, _total = parse_feed(body)
                if not papers:
                    stopped = "empty_page"
                    break

                stop_after_page = False
                reason_after_page = ""
                for rec in papers:
                    papers_seen += 1
                    upsert(rec)

                    if rec.published and (
                        new_latest_published is None
                        or rec.published > new_latest_published
                    ):
                        new_latest_published = rec.published
                        new_latest_arxiv_id = rec.arxiv_id

                    if (
                        known_latest_arxiv_id
                        and rec.arxiv_id == known_latest_arxiv_id
                    ):
                        stop_after_page = True
                        reason_after_page = "hit_known_checkpoint"
                        break

                    if (
                        rec.published
                        and rec.published < window_cutoff
                        and known_latest_arxiv_id is not None
                    ):
                        stop_after_page = True
                        reason_after_page = "outside_refresh_window"
                        break

                _persist_checkpoint()

                if stop_after_page:
                    stopped = reason_after_page
                    break

                start += cfg.page_size
                if not cache_hit:
                    time.sleep(cfg.request_delay_seconds)

    except httpx.HTTPError as e:
        log.warning("arxiv HTTP error: %s", e)
        _persist_checkpoint(f"http_error: {e}")
        stopped = "http_error"

    return ArxivFetchResult(
        papers_seen=papers_seen,
        pages_fetched=pages_fetched,
        stopped_reason=stopped,
    )
