"""OpenAlex enrichment source.

OpenAlex (https://docs.openalex.org/) is a free, open metadata graph
that reconstructs abstracts for many older CS papers where Crossref
has nothing. Its value for ``plp`` is primarily the
``abstract_inverted_index`` field on ``/works/{id}`` — we reconstruct
plain text from it and feed it into ``update_paper_abstract`` like
any other enrichment source.

Like ``sources/crossref.py``, this module is an *enricher*, not a
discovery source: we only call OpenAlex for papers that already exist
in the database, fill missing metadata, and move on. The file mirrors
the shape of ``crossref.py`` on purpose so the pipeline wiring can
stay symmetric.

Rate limiting: OpenAlex publishes a 10 req/sec soft limit. ``plp``
respects it with the same ``TokenBucket`` + in-flight semaphore combo
used for Crossref. Polite-pool users (``mailto`` set) get better
queueing but the numeric limit is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from plp.cache import RequestCache
from plp.config import OpenAlexConfig
from plp.normalize import normalize_doi, normalize_title


log = logging.getLogger("plp.openalex")


# ---------------------------------------------------------------------------
# parsing


@dataclass
class OpenAlexWork:
    """Normalized subset of an OpenAlex work record.

    Only the fields ``plp`` actually uses — OpenAlex returns ~200 keys
    per work and we don't want to store most of them.
    """

    openalex_id: Optional[str]  # e.g. "W2763895533"
    doi: Optional[str]
    work_url: Optional[str]
    title: Optional[str]
    venue_name: Optional[str]
    publisher: Optional[str]
    type: Optional[str]
    year: Optional[int]
    abstract: Optional[str] = None  # reconstructed from inverted index


def reconstruct_abstract(inverted_index: Any) -> Optional[str]:
    """Turn OpenAlex's ``abstract_inverted_index`` back into text.

    OpenAlex stores abstracts as ``{word: [pos, pos, ...]}``. To
    recover the text we flatten the positions, sort, and join with
    spaces.

    Returns ``None`` for missing / empty / malformed input. Silently
    tolerates junk values so the caller can trust a truthy return is
    usable text.
    """
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    for word, locs in inverted_index.items():
        if not isinstance(word, str) or not isinstance(locs, list):
            continue
        for loc in locs:
            if isinstance(loc, int) and loc >= 0:
                positions.append((loc, word))
    if not positions:
        return None
    positions.sort()
    text = " ".join(word for _, word in positions)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _strip_doi_url(raw: Any) -> Optional[str]:
    """OpenAlex stores DOIs as full URLs (``https://doi.org/10.1145/...``).
    Strip the prefix so we match the format used elsewhere in the DB.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return normalize_doi(s)


def _extract_venue_name(message: dict[str, Any]) -> Optional[str]:
    """Best-effort extraction of the venue display name.

    OpenAlex v2 uses ``host_venue.display_name``; v3 uses
    ``primary_location.source.display_name``. We try both.
    """
    hv = message.get("host_venue")
    if isinstance(hv, dict):
        name = hv.get("display_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    pl = message.get("primary_location")
    if isinstance(pl, dict):
        src = pl.get("source")
        if isinstance(src, dict):
            name = src.get("display_name")
            if isinstance(name, str) and name.strip():
                return name.strip()
    return None


def parse_work_message(message: dict[str, Any]) -> OpenAlexWork:
    """Parse a single OpenAlex work JSON blob into ``OpenAlexWork``.

    Accepts both the ``/works/{id}`` payload (``message`` = the work
    object itself) and an individual ``items[i]`` from ``/works?search=``.
    """
    openalex_id = message.get("id")
    if isinstance(openalex_id, str) and openalex_id.startswith("https://openalex.org/"):
        # ``id`` is a URL in OpenAlex; strip to the bare W... id.
        openalex_id = openalex_id.rsplit("/", 1)[-1]
    doi = _strip_doi_url(message.get("doi"))
    work_url = None
    if isinstance(message.get("id"), str):
        work_url = message["id"]
    title = None
    for key in ("display_name", "title"):
        v = message.get(key)
        if isinstance(v, str) and v.strip():
            title = v.strip().rstrip(".")
            break
    venue_name = _extract_venue_name(message)
    publisher = None
    hv = message.get("host_venue") or {}
    if isinstance(hv, dict):
        p = hv.get("publisher")
        if isinstance(p, str) and p.strip():
            publisher = p.strip()
    if publisher is None:
        pl = message.get("primary_location") or {}
        if isinstance(pl, dict):
            src = pl.get("source") or {}
            if isinstance(src, dict):
                p = src.get("host_organization_name") or src.get("publisher")
                if isinstance(p, str) and p.strip():
                    publisher = p.strip()
    type_ = message.get("type")
    if not isinstance(type_, str):
        type_ = None
    year_raw = message.get("publication_year")
    try:
        year = int(year_raw) if year_raw is not None else None
    except (TypeError, ValueError):
        year = None
    abstract = reconstruct_abstract(message.get("abstract_inverted_index"))
    return OpenAlexWork(
        openalex_id=openalex_id if isinstance(openalex_id, str) else None,
        doi=doi,
        work_url=work_url,
        title=title,
        venue_name=venue_name,
        publisher=publisher,
        type=type_,
        year=year,
        abstract=abstract,
    )


def parse_work_response(body: str) -> Optional[OpenAlexWork]:
    """Parse a ``/works/{id}`` or ``/works?filter=doi:...`` response."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    # ``/works/{id}`` returns the work object directly.
    # ``/works?filter=doi:...`` wraps it in ``results: [...]``.
    if "results" in data:
        results = data.get("results") or []
        if not isinstance(results, list) or not results:
            return None
        first = results[0]
        if not isinstance(first, dict):
            return None
        return parse_work_message(first)
    return parse_work_message(data)


def parse_search_response(body: str) -> list[OpenAlexWork]:
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    results = data.get("results") or []
    out: list[OpenAlexWork] = []
    for item in results:
        if isinstance(item, dict):
            out.append(parse_work_message(item))
    return out


# ---------------------------------------------------------------------------
# hash (staleness key)


def enrichment_input_hash(
    *,
    doi: Optional[str],
    title: str,
    year: Optional[int],
    fallback_enabled: bool,
) -> str:
    """Hash of the inputs this enricher consumed for a given paper.

    Same shape as Crossref's so the skip-logic helpers can be reused
    unchanged. Bumping this hash means the next enrich run will
    reconsider the paper.
    """
    material = json.dumps(
        {
            "doi": doi or "",
            "t": title or "",
            "y": year if year is not None else "",
            "fb": bool(fallback_enabled),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# ambiguity matcher for title-search fallback


def pick_unambiguous_match(
    candidates: list[OpenAlexWork],
    *,
    query_title: str,
    query_year: Optional[int],
) -> tuple[Optional[OpenAlexWork], str]:
    """Return ``(match, reason)`` from a set of title-search candidates.

    Mirrors the conservative matcher in ``crossref.pick_unambiguous_match``:
    require exact normalized-title equality and at most one match, with
    a ±1 year tolerance when a query year is supplied.
    """
    if not candidates:
        return None, "not-found"
    wanted = normalize_title(query_title)
    exact: list[OpenAlexWork] = []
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


class OpenAlexClient:
    """Thin wrapper around the OpenAlex REST API.

    Like ``CrossrefClient``, this holds a cache reference so
    individual calls can short-circuit via the shared request cache.
    Construct one per worker — the underlying ``httpx.Client`` is
    safe to share across wrappers.
    """

    def __init__(
        self,
        cfg: OpenAlexConfig,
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

    def __enter__(self) -> "OpenAlexClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- underlying GET (cache-aware, retries) --------------------------------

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
        """Returns ``(body, status_code, from_cache)``.

        404 is returned as a normal response so the caller can treat
        "not found" as a terminal status.
        """
        hit = self.cache.get(
            source="openalex",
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
                    "openalex request error (attempt %d): %s", attempt, e
                )
                continue
            if resp.status_code == 404:
                self.cache.put(
                    source="openalex",
                    endpoint=endpoint,
                    params=cache_params,
                    body=resp.text,
                    status_code=404,
                    is_empty=True,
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
                source="openalex",
                endpoint=endpoint,
                params=cache_params,
                body=body,
                status_code=resp.status_code,
                is_empty=False,
                ttl_kind=ttl_kind,
            )
            return body, resp.status_code, False
        raise httpx.HTTPError(
            f"openalex {endpoint} failed after {self.cfg.max_retries + 1} attempts: {last_error}"
        )

    # -- high-level operations ------------------------------------------------

    def lookup_doi(
        self, doi: str, *, bypass_cache: bool = False
    ) -> Optional[OpenAlexWork]:
        """Fetch a single work by DOI. Returns ``None`` on 404."""
        doi = doi.strip()
        if not doi:
            return None
        cache_params: dict[str, Any] = {"doi": doi}
        if self.cfg.mailto:
            cache_params["mailto"] = self.cfg.mailto
        # OpenAlex canonical: /works/doi:10.1145/...
        url = f"{self.cfg.base_url.rstrip('/')}/works/doi:{doi}"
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
        if not from_cache and self.cfg.request_delay_seconds > 0:
            time.sleep(self.cfg.request_delay_seconds)
        if status == 404:
            return None
        return parse_work_response(body)

    def search_by_title(
        self,
        title: str,
        *,
        year: Optional[int],
        bypass_cache: bool = False,
    ) -> list[OpenAlexWork]:
        """Run a title-filter search. Conservative: we restrict via
        ``filter=title.search:<normalized>`` rather than a fuzzy
        free-text search so we only get likely candidates.
        """
        title = title.strip()
        if not title:
            return []
        norm = normalize_title(title)
        cache_params: dict[str, Any] = {
            "q": norm,
            "rows": self.cfg.max_title_search_results,
        }
        if year is not None:
            cache_params["year"] = year
        if self.cfg.mailto:
            cache_params["mailto"] = self.cfg.mailto
        filters = [f"title.search:{norm}"]
        if year is not None:
            filters.append(f"publication_year:{year}")
        http_params: dict[str, Any] = {
            "filter": ",".join(filters),
            "per-page": str(self.cfg.max_title_search_results),
        }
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
        if not from_cache and self.cfg.request_delay_seconds > 0:
            time.sleep(self.cfg.request_delay_seconds)
        if status == 404:
            return []
        return parse_search_response(body)
