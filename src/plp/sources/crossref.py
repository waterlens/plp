"""Crossref enrichment source.

Crossref is an *enrichment* source, not a discovery source: we only
call Crossref for papers that already exist in the database. The
expected workflow is:

1. A paper is discovered (arXiv or DBLP).
2. If it has a DOI, call ``/works/{doi}`` and store the returned
   publisher/member/container/type on the paper via
   ``crossref_enrichment``.
3. If it has no DOI and ``search_by_title_fallback`` is enabled, try
   ``/works?query.bibliographic=...``. Accept the hit only if a single
   candidate's normalized title matches; otherwise mark it as
   ``ambiguous`` so a later run can decide.

All requests go through the shared request cache. Network failures
are never cached as valid metadata; ``"not found"`` is cached with a
short TTL so a legitimate absence doesn't freeze the pipeline.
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
from plp.config import CrossrefConfig
from plp.normalize import normalize_doi, normalize_title, strip_jats_markup


log = logging.getLogger("plp.crossref")


# ---------------------------------------------------------------------------
# parsing


@dataclass
class CrossrefWork:
    doi: Optional[str]
    work_url: Optional[str]
    member: Optional[str]
    publisher: Optional[str]
    container_title: Optional[str]
    type: Optional[str]
    published_date: Optional[str]
    crossref_indexed_at: Optional[str]
    title: Optional[str] = None
    # Abstract is plain text with JATS markup already stripped, or None
    # when the work did not include one. Availability and reuse terms
    # vary by publisher — see README.
    abstract: Optional[str] = None


def _first_string(value: Any) -> Optional[str]:
    if isinstance(value, list):
        for v in value:
            if isinstance(v, str) and v.strip():
                return v.strip()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_issued_date(issued: Any) -> Optional[str]:
    """Turn Crossref's ``{"date-parts": [[2024, 3, 1]]}`` into ``2024-03-01``."""
    if not isinstance(issued, dict):
        return None
    parts = issued.get("date-parts")
    if not isinstance(parts, list) or not parts:
        return None
    first = parts[0]
    if not isinstance(first, list) or not first:
        return None
    try:
        y = int(first[0])
    except (TypeError, ValueError):
        return None
    m = int(first[1]) if len(first) > 1 and first[1] is not None else 1
    d = int(first[2]) if len(first) > 2 and first[2] is not None else 1
    return f"{y:04d}-{m:02d}-{d:02d}"


def parse_work_message(message: dict[str, Any]) -> CrossrefWork:
    """Parse the ``message`` object from a Crossref ``/works/{doi}`` call.

    Also accepts an ``items[i]`` from a title search.
    """
    doi = normalize_doi(message.get("DOI"))
    work_url = message.get("URL")
    if not isinstance(work_url, str):
        work_url = None
    member = message.get("member")
    member = str(member) if member is not None else None
    publisher = _first_string(message.get("publisher"))
    container = _first_string(message.get("container-title")) or _first_string(
        message.get("short-container-title")
    )
    type_ = message.get("type")
    if not isinstance(type_, str):
        type_ = None
    published_date = _parse_issued_date(
        message.get("published-print")
        or message.get("published-online")
        or message.get("issued")
    )
    indexed = message.get("indexed")
    crossref_indexed_at = None
    if isinstance(indexed, dict):
        dt = indexed.get("date-time")
        if isinstance(dt, str):
            crossref_indexed_at = dt
    title = _first_string(message.get("title"))
    # Crossref abstracts arrive as JATS-like XML fragments when they
    # exist at all. We strip markup to plain text here; downstream code
    # only ever sees the sanitized form.
    abstract_raw = message.get("abstract")
    if isinstance(abstract_raw, list):
        abstract_raw = " ".join(a for a in abstract_raw if isinstance(a, str))
    if not isinstance(abstract_raw, str):
        abstract_raw = None
    abstract = strip_jats_markup(abstract_raw)
    return CrossrefWork(
        doi=doi,
        work_url=work_url,
        member=member,
        publisher=publisher,
        container_title=container,
        type=type_,
        published_date=published_date,
        crossref_indexed_at=crossref_indexed_at,
        title=title,
        abstract=abstract,
    )


def parse_work_response(body: str) -> Optional[CrossrefWork]:
    """Parse a ``/works/{doi}`` response body."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    msg = data.get("message")
    if not isinstance(msg, dict):
        return None
    return parse_work_message(msg)


def parse_search_response(body: str) -> list[CrossrefWork]:
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    msg = data.get("message") or {}
    items = msg.get("items") or []
    out: list[CrossrefWork] = []
    for item in items:
        if isinstance(item, dict):
            out.append(parse_work_message(item))
    return out


# ---------------------------------------------------------------------------
# hash


def enrichment_input_hash(
    *,
    doi: Optional[str],
    title: str,
    year: Optional[int],
    fallback_enabled: bool,
) -> str:
    """Hash of the inputs the enricher consumed.

    Staleness rules:
      - if we called ``/works/{doi}`` the DOI is the only input that matters.
      - if we fell back to title search, title + year + the fact that
        fallback was enabled all matter.
    """
    material = json.dumps(
        {
            "doi": doi or "",
            "t": title,
            "y": year if year is not None else "",
            "fb": bool(fallback_enabled),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# client


class CrossrefClient:
    """Thin wrapper around the Crossref REST API."""

    def __init__(
        self,
        cfg: CrossrefConfig,
        cache: RequestCache,
        *,
        http_client: Optional[httpx.Client] = None,
        user_agent: str = "plp/0.1",
    ):
        self.cfg = cfg
        self.cache = cache
        self._own_client = http_client is None
        headers = {"User-Agent": user_agent, "Accept": "application/json"}
        if cfg.mailto:
            headers["User-Agent"] = f"{user_agent} (mailto:{cfg.mailto})"
        self._client = http_client or httpx.Client(
            timeout=cfg.request_timeout_seconds,
            headers=headers,
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "CrossrefClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- requests ------------------------------------------------------------

    def _get(
        self,
        *,
        endpoint: str,
        cache_params: dict[str, Any],
        url: str,
        http_params: dict[str, Any],
        bypass_cache: bool,
        ttl_kind: str,
    ) -> tuple[str, int, bool]:
        """Return ``(body, status_code, from_cache)``.

        ``status_code == 404`` is returned for "not found" responses;
        other failures raise.
        """
        hit = self.cache.get(
            source="crossref",
            endpoint=endpoint,
            params=cache_params,
            bypass=bypass_cache,
        )
        if hit is not None:
            return hit.body, hit.status_code or 200, True

        last_error: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.get(url, params=http_params)
            except httpx.HTTPError as e:
                last_error = e
                log.warning(
                    "crossref request error (attempt %d): %s", attempt, e
                )
                continue
            if resp.status_code == 404:
                self.cache.put(
                    source="crossref",
                    endpoint=endpoint,
                    params=cache_params,
                    body=resp.text,
                    status_code=404,
                    is_empty=True,   # uses empty_ttl_seconds
                    ttl_kind="empty",
                )
                return resp.text, 404, False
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
                source="crossref",
                endpoint=endpoint,
                params=cache_params,
                body=body,
                status_code=resp.status_code,
                is_empty=False,
                ttl_kind=ttl_kind,
            )
            return body, resp.status_code, False
        raise httpx.HTTPError(
            f"crossref {endpoint} failed after {self.cfg.max_retries + 1} attempts: {last_error}"
        )

    # -- high-level ----------------------------------------------------------

    def lookup_doi(
        self, doi: str, *, bypass_cache: bool = False
    ) -> Optional[CrossrefWork]:
        """Fetch a single work by DOI. Returns ``None`` on 404."""
        doi = doi.strip()
        if not doi:
            return None
        cache_params: dict[str, Any] = {"doi": doi}
        if self.cfg.mailto:
            cache_params["mailto"] = self.cfg.mailto
        url = f"{self.cfg.base_url.rstrip('/')}/works/{doi}"
        http_params: dict[str, Any] = {}
        if self.cfg.mailto:
            http_params["mailto"] = self.cfg.mailto
        body, status, from_cache = self._get(
            endpoint="works/doi",
            cache_params=cache_params,
            url=url,
            http_params=http_params,
            bypass_cache=bypass_cache,
            ttl_kind="stable",
        )
        if not from_cache:
            time.sleep(self.cfg.request_delay_seconds)
        if status == 404:
            return None
        return parse_work_response(body)

    def search_by_title(
        self, title: str, *, year: Optional[int], bypass_cache: bool = False
    ) -> list[CrossrefWork]:
        """Run a title-based search. Pagination is not used."""
        title = title.strip()
        if not title:
            return []
        cache_params: dict[str, Any] = {
            "q": normalize_title(title),
            "rows": self.cfg.max_title_search_results,
        }
        if year is not None:
            cache_params["year"] = year
        if self.cfg.mailto:
            cache_params["mailto"] = self.cfg.mailto
        http_params: dict[str, Any] = {
            "query.bibliographic": title,
            "rows": str(self.cfg.max_title_search_results),
        }
        if year is not None:
            http_params["filter"] = f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31"
        if self.cfg.mailto:
            http_params["mailto"] = self.cfg.mailto
        url = f"{self.cfg.base_url.rstrip('/')}/works"
        body, status, from_cache = self._get(
            endpoint="works/search",
            cache_params=cache_params,
            url=url,
            http_params=http_params,
            bypass_cache=bypass_cache,
            ttl_kind="recent",
        )
        if not from_cache:
            time.sleep(self.cfg.request_delay_seconds)
        if status == 404:
            return []
        return parse_search_response(body)


# ---------------------------------------------------------------------------
# matcher used for title fallback


def pick_unambiguous_match(
    candidates: list[CrossrefWork], *, query_title: str, query_year: Optional[int]
) -> tuple[Optional[CrossrefWork], str]:
    """Return ``(match, reason)`` from a set of title-search candidates.

    We are deliberately conservative:
    - require at least one candidate whose normalized title equals the
      query's normalized title,
    - if more than one candidate matches, return ``(None, "ambiguous")``.
    """
    if not candidates:
        return None, "not-found"
    wanted = normalize_title(query_title)
    exact: list[CrossrefWork] = []
    for c in candidates:
        if not c.title:
            continue
        if normalize_title(c.title) == wanted:
            if query_year is not None and c.published_date:
                try:
                    cy = int(c.published_date[:4])
                except ValueError:
                    cy = None
                if cy is not None and abs(cy - query_year) > 1:
                    continue
            exact.append(c)
    if not exact:
        return None, "not-found"
    if len(exact) > 1:
        return None, "ambiguous"
    return exact[0], "enriched"
