"""DBLP source.

DBLP's publication *search* API (``/search/publ/api``) is full-text
only — it has no documented venue/stream/toc filter that actually
works. (``stream:conf/popl``, ``venue:POPL``, ``toc:db/conf/...`` all
return either 0 hits or unrelated papers.) To actually scope a fetch
to a specific venue we use DBLP's **per-volume bibliography XML**
endpoints instead.

Two URL shapes cover every venue in the default config:

1. PACMPL (POPL / PLDI / ICFP / OOPSLA from 2017 onward)::

       https://dblp.org/db/journals/pacmpl/pacmpl{N}.xml

   Each volume ``N`` maps to the year ``first_year + N - 1``. Every
   ``<article>`` inside carries a ``<number>`` element whose value
   identifies the section (POPL / PLDI / ICFP / OOPSLA /
   OOPSLA1 / OOPSLA2), which is how we split a single volume back
   into individual venues.

2. LNCS-style conferences (ESOP, ECOOP, legacy POPL/PLDI/...)::

       https://dblp.org/db/<stream>/<slug>{year}[<suffix>].xml

   where ``slug`` is the last segment of ``stream`` (``conf/esop`` →
   ``esop``). Some years split across multiple LNCS volumes; we probe
   the configured ``split_suffixes`` (``""``, ``"-1"``, ...) until we
   hit a 404.

Both URL families return the same BHT XML format, parsed by
``parse_bht_xml``. HTML is never scraped. Each volume is cached
through the shared request cache (recent TTL for volumes within the
refresh window, stable TTL for older volumes that won't change).
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional

import httpx

from plp.cache import RequestCache
from plp.config import (
    DblpApiFallbackConfig,
    DblpConfVenue,
    DblpPacmplConfig,
)
from plp.models import PaperRecord
from plp.normalize import normalize_dblp_key, normalize_doi


log = logging.getLogger("plp.dblp.api")


# ---------------------------------------------------------------------------
# parsing


@dataclass
class RawPublication:
    """What ``parse_bht_xml`` yields per ``<article>``/``<inproceedings>`` element."""

    kind: str          # "article" or "inproceedings"
    key: str           # DBLP key, e.g. "journals/pacmpl/BergstrasserGLZ24"
    title: str
    authors: list[str]
    year: Optional[int]
    number: Optional[str]           # PACMPL section marker (POPL/PLDI/...)
    booktitle: Optional[str]        # "POPL 2024" for conf entries
    journal: Optional[str]          # "Proc. ACM Program. Lang." for articles
    doi: Optional[str]
    ee_urls: list[str] = field(default_factory=list)
    dblp_url: Optional[str] = None


def _text(elem: Optional[ET.Element]) -> Optional[str]:
    if elem is None:
        return None
    t = (elem.text or "").strip()
    return t or None


def _int_or_none(elem: Optional[ET.Element]) -> Optional[int]:
    t = _text(elem)
    if t is None:
        return None
    try:
        return int(t)
    except ValueError:
        return None


def _extract_doi(ee_texts: list[str]) -> Optional[str]:
    """Pick the first DOI URL out of a list of ``<ee>`` URLs."""
    for url in ee_texts:
        if not isinstance(url, str):
            continue
        u = url.strip()
        low = u.lower()
        if low.startswith("https://doi.org/") or low.startswith("http://dx.doi.org/"):
            return normalize_doi(u)
    return None


def _parse_pub_element(elem: ET.Element) -> Optional[RawPublication]:
    key = elem.get("key") or ""
    if not key:
        return None
    title_el = elem.find("title")
    raw_title = _text(title_el)
    if not raw_title:
        return None
    title = raw_title.rstrip(".").strip()

    authors = [
        (a.text or "").strip()
        for a in elem.findall("author")
        if a.text and a.text.strip()
    ]

    year = _int_or_none(elem.find("year"))
    number = _text(elem.find("number"))
    booktitle = _text(elem.find("booktitle"))
    journal = _text(elem.find("journal"))
    dblp_url_rel = _text(elem.find("url"))
    dblp_url = (
        f"https://dblp.org/{dblp_url_rel}" if dblp_url_rel else None
    )

    ee_texts = [e.text.strip() for e in elem.findall("ee") if e.text and e.text.strip()]
    doi = _extract_doi(ee_texts)

    return RawPublication(
        kind=elem.tag,
        key=key,
        title=title,
        authors=authors,
        year=year,
        number=number,
        booktitle=booktitle,
        journal=journal,
        doi=doi,
        ee_urls=ee_texts,
        dblp_url=dblp_url,
    )


def parse_bht_xml(xml_text: str) -> list[RawPublication]:
    """Parse a BHT XML document into a list of ``RawPublication``.

    BHT documents wrap `<article>` / `<inproceedings>` inside
    `<bht>` → `<dblpcites>` → `<r>` but we just walk the tree with
    ``.iter()`` so the wrapping hierarchy doesn't matter.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        log.warning("failed to parse DBLP BHT XML: %s", e)
        return []
    out: list[RawPublication] = []
    for elem in list(root.iter("article")) + list(root.iter("inproceedings")):
        rec = _parse_pub_element(elem)
        if rec is not None:
            out.append(rec)
    return out


def raw_to_record(raw: RawPublication, *, venue_label: str) -> PaperRecord:
    """Convert a parsed BHT entry into a normalized ``PaperRecord``."""
    source_urls: list[str] = []
    if raw.dblp_url:
        source_urls.append(raw.dblp_url)
    for u in raw.ee_urls:
        if u not in source_urls:
            source_urls.append(u)

    published = f"{raw.year}-01-01" if raw.year else None

    return PaperRecord(
        title=raw.title,
        authors=raw.authors,
        year=raw.year,
        published=published,
        venue=venue_label,
        abstract=None,
        doi=raw.doi,
        arxiv_id=None,
        dblp_key=normalize_dblp_key(raw.key),
        source_urls=source_urls,
        pdf_url=None,
        sources=["dblp"],
    )


# ---------------------------------------------------------------------------
# fetching


@dataclass
class DblpFetchResult:
    papers_seen: int
    volumes_fetched: int
    volumes_missing: int
    stopped_reason: str


def _slug_from_stream(stream: str) -> str:
    """Last path segment of a stream identifier (``conf/esop`` → ``esop``)."""
    return stream.rstrip("/").rsplit("/", 1)[-1]


def _bht_url(base_url: str, stream: str, filename: str) -> str:
    return f"{base_url.rstrip('/')}/db/{stream.strip('/')}/{filename}.xml"


def _fetch_bht(
    client: httpx.Client,
    cache: RequestCache,
    *,
    stream: str,
    filename: str,
    base_url: str,
    bypass_cache: bool,
    ttl_kind: str,
) -> tuple[Optional[str], bool, int]:
    """Fetch one BHT XML document.

    Returns ``(body_or_None, from_cache, status_code)``.
    ``body_or_None`` is ``None`` for a 404 (expected for missing
    volume suffixes). Caller handles transient errors via exceptions.
    """
    cache_params = {"stream": stream, "filename": filename}
    hit = cache.get(
        source="dblp",
        endpoint="db/bht",
        params=cache_params,
        bypass=bypass_cache,
    )
    if hit is not None:
        if hit.is_empty:
            return None, True, hit.status_code or 404
        return hit.body, True, hit.status_code or 200

    url = _bht_url(base_url, stream, filename)
    log.info("dblp GET %s", url)
    resp = client.get(url)
    if resp.status_code == 404:
        # Expected whenever a split suffix doesn't exist; cache it
        # briefly via the empty-TTL so repeated runs don't re-probe.
        cache.put(
            source="dblp",
            endpoint="db/bht",
            params=cache_params,
            body="",
            status_code=404,
            is_empty=True,
            ttl_kind="empty",
        )
        return None, False, 404
    resp.raise_for_status()
    body = resp.text
    cache.put(
        source="dblp",
        endpoint="db/bht",
        params=cache_params,
        body=body,
        status_code=resp.status_code,
        is_empty=False,
        ttl_kind=ttl_kind,
    )
    return body, False, resp.status_code


def _effective_year_range(
    cfg: DblpApiFallbackConfig,
    *,
    year_from: Optional[int],
    year_to: Optional[int],
) -> tuple[int, int]:
    current_year = datetime.now(timezone.utc).year
    if year_from is None and year_to is None:
        y_min = current_year - max(0, cfg.refresh_window_years) + 1
        y_max = current_year
    else:
        y_min = year_from if year_from is not None else 1970
        y_max = year_to if year_to is not None else current_year
    return y_min, y_max


def _pacmpl_volume_range(
    pcfg: DblpPacmplConfig, year_min: int, year_max: int
) -> range:
    """Translate a ``[year_min, year_max]`` range into PACMPL volume numbers."""
    vol_min = pcfg.first_volume + max(0, year_min - pcfg.first_year)
    vol_max = pcfg.first_volume + max(0, year_max - pcfg.first_year)
    if vol_max < vol_min:
        return range(0)
    return range(vol_min, vol_max + 1)


def _match_venue_for_number(
    number: Optional[str], sections: dict[str, list[str]]
) -> Optional[str]:
    """Return the venue label whose ``sections`` list includes ``number``."""
    if not number:
        return None
    want = number.strip().upper()
    for venue_label, allowed in sections.items():
        for a in allowed:
            if a.strip().upper() == want:
                return venue_label
    return None


def fetch(
    *,
    cfg: DblpApiFallbackConfig,
    year_from: Optional[int],
    year_to: Optional[int],
    cache: RequestCache,
    upsert: Callable[[PaperRecord], tuple[int, str]],
    load_checkpoint: Callable[[str], dict],
    save_checkpoint: Callable[[str, dict, Optional[str]], None],
    bypass_cache: bool = False,
    stop_event: Optional[object] = None,
) -> DblpFetchResult:
    """Fetch every configured PACMPL volume and conference year in range.

    The request cache carries most of the incrementality work: repeated
    runs re-issue the same URLs but hit the cache for stable volumes,
    so per-volume checkpoints aren't strictly required for correctness.
    We still write per-volume checkpoints into ``source_state`` for
    observability.
    """
    year_min, year_max = _effective_year_range(cfg, year_from=year_from, year_to=year_to)
    current_year = datetime.now(timezone.utc).year

    def _ttl_for(year: int) -> str:
        # Anything older than the refresh window is treated as stable;
        # the most recent volumes get the shorter recent TTL because
        # new papers can still land in them.
        if current_year - year > max(0, cfg.refresh_window_years):
            return "stable"
        return "recent"

    def _should_stop() -> bool:
        if stop_event is None:
            return False
        is_set = getattr(stop_event, "is_set", None)
        return bool(is_set and is_set())

    papers_seen = 0
    volumes_fetched = 0
    volumes_missing = 0
    stopped = "ok"

    client = httpx.Client(
        timeout=cfg.request_timeout_seconds,
        headers={"User-Agent": "plp/0.1"},
        follow_redirects=True,
    )
    try:
        # -- PACMPL (POPL/PLDI/ICFP/OOPSLA) ----------------------------------
        if cfg.pacmpl.enabled:
            vol_range = _pacmpl_volume_range(cfg.pacmpl, year_min, year_max)
            for vol in vol_range:
                if _should_stop():
                    stopped = "interrupted"
                    return DblpFetchResult(
                        papers_seen, volumes_fetched, volumes_missing, stopped
                    )
                year_for_vol = cfg.pacmpl.first_year + (vol - cfg.pacmpl.first_volume)
                filename = f"pacmpl{vol}"
                query_key = f"pacmpl::{vol}"

                try:
                    body, from_cache, _status = _fetch_bht(
                        client,
                        cache,
                        stream="journals/pacmpl",
                        filename=filename,
                        base_url=cfg.base_url,
                        bypass_cache=bypass_cache,
                        ttl_kind=_ttl_for(year_for_vol),
                    )
                except httpx.HTTPError as e:
                    log.warning("dblp pacmpl vol %d fetch failed: %s", vol, e)
                    save_checkpoint(query_key, {"volume": vol}, f"http_error: {e}")
                    # Still touched the network — be polite before moving on.
                    time.sleep(cfg.request_delay_seconds)
                    continue

                if body is None:
                    # Volume doesn't exist (yet) — perfectly normal for
                    # the current year on the first few runs of the year.
                    volumes_missing += 1
                    save_checkpoint(query_key, {"volume": vol, "missing": True}, None)
                    if not from_cache:
                        time.sleep(cfg.request_delay_seconds)
                    continue

                volumes_fetched += 1
                for raw in parse_bht_xml(body):
                    venue_label = _match_venue_for_number(
                        raw.number, cfg.pacmpl.sections
                    )
                    if venue_label is None:
                        continue
                    record = raw_to_record(raw, venue_label=venue_label)
                    if record.year is not None and not (year_min <= record.year <= year_max):
                        continue
                    try:
                        upsert(record)
                    except Exception as e:  # noqa: BLE001
                        log.warning(
                            "dblp upsert failed for %s: %s", raw.key[:80], e
                        )
                        continue
                    papers_seen += 1
                save_checkpoint(query_key, {"volume": vol}, None)
                if not from_cache:
                    time.sleep(cfg.request_delay_seconds)

        # -- Conference-style venues -----------------------------------------
        for conf in cfg.confs:
            slug = _slug_from_stream(conf.stream)
            if not slug:
                continue
            for year in range(year_min, year_max + 1):
                if _should_stop():
                    stopped = "interrupted"
                    return DblpFetchResult(
                        papers_seen, volumes_fetched, volumes_missing, stopped
                    )
                any_volume_for_year = False
                query_key = f"{conf.name}::{year}"
                for suffix in conf.split_suffixes or [""]:
                    if _should_stop():
                        stopped = "interrupted"
                        return DblpFetchResult(
                            papers_seen,
                            volumes_fetched,
                            volumes_missing,
                            stopped,
                        )
                    filename = f"{slug}{year}{suffix}"
                    try:
                        body, from_cache, status = _fetch_bht(
                            client,
                            cache,
                            stream=conf.stream,
                            filename=filename,
                            base_url=cfg.base_url,
                            bypass_cache=bypass_cache,
                            ttl_kind=_ttl_for(year),
                        )
                    except httpx.HTTPError as e:
                        log.warning(
                            "dblp %s %s fetch failed: %s", conf.name, filename, e
                        )
                        time.sleep(cfg.request_delay_seconds)
                        continue

                    if body is None:
                        if not from_cache:
                            # Even a 404 counts as a network hit —
                            # honor the delay before the next request.
                            time.sleep(cfg.request_delay_seconds)
                        # For the empty base suffix, a 404 just means
                        # the year splits; keep probing. For numbered
                        # suffixes, a 404 means we've walked past the
                        # last split — stop probing further suffixes.
                        if suffix == "":
                            continue
                        break

                    any_volume_for_year = True
                    volumes_fetched += 1
                    for raw in parse_bht_xml(body):
                        record = raw_to_record(raw, venue_label=conf.name)
                        if record.year is not None and not (
                            year_min <= record.year <= year_max
                        ):
                            continue
                        try:
                            upsert(record)
                        except Exception as e:  # noqa: BLE001
                            log.warning(
                                "dblp upsert failed for %s: %s", raw.key[:80], e
                            )
                            continue
                        papers_seen += 1
                    if not from_cache:
                        time.sleep(cfg.request_delay_seconds)
                if not any_volume_for_year:
                    volumes_missing += 1
                save_checkpoint(
                    query_key,
                    {"year": year, "found": any_volume_for_year},
                    None,
                )

    finally:
        client.close()

    return DblpFetchResult(
        papers_seen=papers_seen,
        volumes_fetched=volumes_fetched,
        volumes_missing=volumes_missing,
        stopped_reason=stopped,
    )
