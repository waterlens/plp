"""arXiv title-search enricher.

This is the *enrichment* companion to ``sources/arxiv.py``. Where
``arxiv.py`` crawls ``cs.PL`` to discover new preprints, this module
takes an existing paper (usually from DBLP with no DOI or no arXiv
id) and queries arXiv's title index to find a matching preprint. If
we find exactly one match whose normalized title equals the query's,
we pull its abstract and file it under the paper with
``abstract_source="arxiv"``.

Reuses ``sources/arxiv.parse_feed`` for the Atom response parser —
the shape is the same; only the query differs.

Politeness: arXiv's published policy asks for at least 3 seconds
between requests. Defaults here (max_workers=1, max_inflight=1,
request_delay_seconds=3.0) keep us comfortably compliant.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from plp.cache import RequestCache
from plp.config import ArxivEnrichConfig
from plp.models import PaperRecord
from plp.normalize import normalize_arxiv_id, normalize_title
from plp.sources import arxiv as arxiv_discover


log = logging.getLogger("plp.arxiv_enrich")


ARXIV_API_URL = "https://export.arxiv.org/api/query"


@dataclass
class ArxivMatch:
    """A normalized title-search candidate."""

    arxiv_id: Optional[str]
    title: Optional[str]
    abstract: Optional[str]
    year: Optional[int]
    published: Optional[str]
    pdf_url: Optional[str]
    authors: list[str]


# ---------------------------------------------------------------------------
# parsing (reuses sources/arxiv.parse_feed)


def parse_search_response(xml_text: str) -> list[ArxivMatch]:
    """Parse an arXiv Atom search response into ``ArxivMatch`` entries.

    Delegates to the existing Atom parser in ``sources/arxiv.py`` so
    we get all the entry fields (authors, doi, published, pdf_url,
    primary category) for free, then strips them down to the fields
    the enricher actually uses.
    """
    papers, _total = arxiv_discover.parse_feed(xml_text)
    out: list[ArxivMatch] = []
    for rec in papers:
        out.append(
            ArxivMatch(
                arxiv_id=rec.arxiv_id,
                title=rec.title,
                abstract=rec.abstract,
                year=rec.year,
                published=rec.published,
                pdf_url=rec.pdf_url,
                authors=list(rec.authors),
            )
        )
    return out


# ---------------------------------------------------------------------------
# hash + matcher


def enrichment_input_hash(
    *,
    title: str,
    year: Optional[int],
    arxiv_id: Optional[str],
) -> str:
    """Hash of the inputs this enricher consumed for a given paper.

    Includes the paper's current ``arxiv_id`` — if another source
    backfills an arxiv id later, our stored hash changes and we
    correctly skip the now-unneeded title search.
    """
    material = json.dumps(
        {
            "t": normalize_title(title),
            "y": year if year is not None else "",
            "aid": normalize_arxiv_id(arxiv_id) or "",
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def pick_unambiguous_match(
    candidates: list[ArxivMatch],
    *,
    query_title: str,
    query_year: Optional[int],
) -> tuple[Optional[ArxivMatch], str]:
    """Return ``(match, reason)`` from a title-search result list.

    Same conservative rules as the Crossref/OpenAlex matchers:
    normalized-title equality, at most one exact match, ±1 year
    tolerance when a year is known. arXiv preprints often appear a
    year or two before the published version, so the year tolerance
    is a bit more lenient than elsewhere (±1 here matches what the
    other enrichers use, though we could bump to ±2 if needed).
    """
    if not candidates:
        return None, "not-found"
    wanted = normalize_title(query_title)
    exact: list[ArxivMatch] = []
    for c in candidates:
        if not c.title:
            continue
        if normalize_title(c.title) != wanted:
            continue
        if query_year is not None and c.year is not None:
            if abs(c.year - query_year) > 1:
                continue
        exact.append(c)
    if not exact:
        return None, "not-found"
    if len(exact) > 1:
        return None, "ambiguous"
    return exact[0], "enriched"


# ---------------------------------------------------------------------------
# HTTP client


class ArxivEnrichClient:
    """Thin wrapper around arXiv's Atom search API.

    Shares the same cache + HTTP client pattern as the Crossref /
    OpenAlex clients. Lives separate from the discovery fetcher in
    ``sources/arxiv.py`` because the call shape is different (title
    search per paper vs. paginated category crawl).
    """

    def __init__(
        self,
        cfg: ArxivEnrichConfig,
        cache: RequestCache,
        *,
        http_client: Optional[httpx.Client] = None,
        user_agent: str = "plp/0.1",
        base_url: str = ARXIV_API_URL,
    ):
        self.cfg = cfg
        self.cache = cache
        self.base_url = base_url
        self._own_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=cfg.request_timeout_seconds,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "ArxivEnrichClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get(
        self,
        *,
        cache_params: dict[str, Any],
        http_params: dict[str, Any],
        bypass_cache: bool,
        ttl_kind: str,
    ) -> tuple[str, int, bool]:
        hit = self.cache.get(
            source="arxiv_enrich",
            endpoint="title-search",
            params=cache_params,
            bypass=bypass_cache,
        )
        if hit is not None:
            return hit.body, hit.status_code or 200, True

        last_error: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.get(self.base_url, params=http_params)
            except httpx.HTTPError as e:
                last_error = e
                log.warning(
                    "arxiv enrich request error (attempt %d): %s", attempt, e
                )
                continue
            if resp.status_code >= 500 or resp.status_code == 429:
                last_error = httpx.HTTPStatusError(
                    f"status {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
                continue
            resp.raise_for_status()
            body = resp.text
            self.cache.put(
                source="arxiv_enrich",
                endpoint="title-search",
                params=cache_params,
                body=body,
                status_code=resp.status_code,
                is_empty=False,
                ttl_kind=ttl_kind,
            )
            return body, resp.status_code, False
        raise httpx.HTTPError(
            f"arxiv enrich title-search failed after "
            f"{self.cfg.max_retries + 1} attempts: {last_error}"
        )

    def search_by_title(
        self,
        title: str,
        *,
        year: Optional[int],
        bypass_cache: bool = False,
    ) -> list[ArxivMatch]:
        """Run a title-restricted arXiv search.

        arXiv's query language supports ``ti:"..."`` for title-scoped
        matches. We wrap the normalized title in quotes so the search
        API treats it as a phrase.
        """
        if not title or not title.strip():
            return []
        norm = normalize_title(title)
        search_query = f'ti:"{norm}"'
        cache_params: dict[str, Any] = {
            "q": search_query,
            "rows": self.cfg.max_title_search_results,
        }
        if year is not None:
            cache_params["year"] = year
        http_params: dict[str, Any] = {
            "search_query": search_query,
            "start": "0",
            "max_results": str(self.cfg.max_title_search_results),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        body, _status, from_cache = self._get(
            cache_params=cache_params,
            http_params=http_params,
            bypass_cache=bypass_cache,
            ttl_kind="recent",
        )
        if not from_cache and self.cfg.request_delay_seconds > 0:
            # arXiv's 3s politeness delay applies per-request. We honor
            # it here inside the client, in addition to whatever rate
            # shaping the enclosing pipeline is doing.
            time.sleep(self.cfg.request_delay_seconds)
        return parse_search_response(body)
