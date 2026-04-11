"""Dump-mode DBLP ingestion.

Downloads DBLP's official full XML dataset (``dblp.xml.gz``), caches
it locally, and stream-parses it with bounded memory. The dump is
~600 MB compressed / ~5 GB uncompressed, so we do three things to
stay honest:

1. **Conditional GET** with ``If-None-Match`` (ETag) and
   ``If-Modified-Since`` headers so repeat runs don't re-download a
   6xx-megabyte file.
2. **Atomic tempfile + os.replace** on successful download so a
   crash during download never corrupts the existing cached dump.
3. **Streaming parse** via ``xml.etree.ElementTree.XMLPullParser``
   fed one gzip line at a time. Each completed record is handed off
   to the caller, ``elem.clear()``'d, and explicitly removed from
   the root's children list — memory stays bounded regardless of the
   dump size.

DBLP XML refers to HTML entities declared in ``dblp.dtd`` (``&auml;``,
``&szlig;``, …). We resolve these via ``html.entities.html5`` while
**preserving the XML built-ins** (``&amp;``, ``&lt;``, ``&gt;``,
``&quot;``, ``&apos;``) so the stream stays well-formed for expat.
The DTD is still downloaded — primarily so users who want to parse
the dump with other tooling have it locally — but we don't actually
need it for our own parsing.

Incrementality
--------------
Two source_state entries track the dump:

- ``dblp:dump`` — HTTP metadata: URL, local path, size, sha256, etag,
  last_modified, downloaded_at.
- ``dblp:ingestion`` — last ingestion summary: hash of
  ``(dump_identity, venue_config, year_range)``, timestamp, count.

If the stored ingestion hash matches the current one, we skip the
parse entirely (upserts are idempotent anyway, but re-reading 5 GB
for no reason is wasteful). ``--reindex-dblp`` forces a re-parse
even when the hash matches.
"""

from __future__ import annotations

import gzip
import hashlib
import html.entities
import logging
import os
import re
import sqlite3
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import httpx

from plp import db
from plp.cache import RequestCache
from plp.config import DblpConfig, DblpVenueRule
from plp.models import PaperRecord
from plp.normalize import normalize_dblp_key, normalize_doi


log = logging.getLogger("plp.dblp.dump")


STATE_KEY_DUMP = "dump"
STATE_KEY_INGESTION = "ingestion"

# The record element tags we care about. <proceedings> / <www> / etc.
# are skipped. Thesis records are included for completeness; venue
# rules will usually filter them out.
RECORD_TAGS: frozenset[str] = frozenset({
    "article",
    "inproceedings",
    "phdthesis",
    "mastersthesis",
})

# XML built-in entities must NOT be expanded — expat needs to see
# them as entity references so the stream stays well-formed.
_XML_BUILTIN_ENTITIES: frozenset[str] = frozenset(
    {"amp", "lt", "gt", "quot", "apos"}
)

_ENTITY_REF_RE = re.compile(r"&([a-zA-Z][a-zA-Z0-9]*|#\d+);")


# ---------------------------------------------------------------------------
# entity resolution


def resolve_entities(text: str) -> str:
    """Expand HTML entity refs (``&auml;``) while preserving XML built-ins.

    Numeric character refs (``&#228;``, ``&#x00e4;``) are also left
    alone because expat handles them natively. XML built-ins
    (``&amp;`` etc.) are preserved so the resulting stream stays
    well-formed. Any entity name we don't recognize is also left as
    ``&name;`` — expat will raise on it, which is the correct
    behavior (better than silently producing garbage).
    """

    def _repl(m: re.Match) -> str:
        name = m.group(1)
        if name.startswith("#"):
            return m.group(0)  # numeric ref — hand it to expat
        if name in _XML_BUILTIN_ENTITIES:
            return m.group(0)
        replacement = html.entities.html5.get(name + ";")
        if replacement is None:
            return m.group(0)  # unknown — let expat raise
        return replacement

    return _ENTITY_REF_RE.sub(_repl, text)


# ---------------------------------------------------------------------------
# parsing


@dataclass
class DumpRecord:
    """A minimally-normalized DBLP dump record."""

    kind: str            # article / inproceedings / phdthesis / mastersthesis
    key: str
    title: str
    authors: list[str]
    year: Optional[int]
    journal: Optional[str]
    booktitle: Optional[str]
    number: Optional[str]
    doi: Optional[str]
    ee_urls: list[str] = field(default_factory=list)
    url: Optional[str] = None


def _text(elem: Optional[ET.Element]) -> Optional[str]:
    if elem is None:
        return None
    t = (elem.text or "").strip()
    return t or None


def _int(elem: Optional[ET.Element]) -> Optional[int]:
    t = _text(elem)
    if t is None:
        return None
    try:
        return int(t)
    except ValueError:
        return None


def _extract_doi(ee_texts: list[str]) -> Optional[str]:
    for url in ee_texts:
        if not isinstance(url, str):
            continue
        u = url.strip()
        low = u.lower()
        if low.startswith("https://doi.org/") or low.startswith("http://dx.doi.org/"):
            return normalize_doi(u)
    return None


def element_to_record(elem: ET.Element) -> Optional[DumpRecord]:
    """Convert an XML element into a DumpRecord (or None for junk)."""
    key = elem.get("key") or ""
    if not key:
        return None
    raw_title = _text(elem.find("title"))
    if not raw_title:
        return None
    title = raw_title.rstrip(".").strip()
    authors = [
        (a.text or "").strip()
        for a in elem.findall("author")
        if a.text and a.text.strip()
    ]
    year = _int(elem.find("year"))
    journal = _text(elem.find("journal"))
    booktitle = _text(elem.find("booktitle"))
    number = _text(elem.find("number"))
    ee_texts = [
        (e.text or "").strip()
        for e in elem.findall("ee")
        if e.text and e.text.strip()
    ]
    doi = _extract_doi(ee_texts)
    url_rel = _text(elem.find("url"))
    return DumpRecord(
        kind=elem.tag,
        key=key,
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        booktitle=booktitle,
        number=number,
        doi=doi,
        ee_urls=ee_texts,
        url=f"https://dblp.org/{url_rel}" if url_rel else None,
    )


# ---------------------------------------------------------------------------
# streaming iterator


def iter_records(
    xml_path: Path,
    *,
    gzipped: bool,
    record_tags: frozenset[str] = RECORD_TAGS,
    chunk_size: int = 64 * 1024,
) -> Iterator[DumpRecord]:
    """Yield one ``DumpRecord`` per matching top-level element.

    Performance notes (this loop is the hottest path in the whole
    project when processing the real 1 GB ``dblp.xml.gz``):

    1. **Chunked feed** instead of line-by-line. DBLP has ~10 million
       lines in the uncompressed dump; iterating one at a time gives
       us ~10M Python function calls (``resolve_entities``,
       ``parser.feed``, ``parser.read_events``) where 80k 64-KB reads
       would do. Chunked reading buys ~3-4× on the raw feed side.
    2. **Depth tracking**. We feed ``("start", "end")`` to
       ``XMLPullParser`` so we can capture the document root and
       count nesting depth ourselves. End events at depth > 1 (the
       ``<author>``, ``<title>``, ``<year>``, ... descendants of
       every record) are the bulk of the stream — we return fast on
       those without touching any other code. In a 500 MB slice
       this cuts ~11 M events down to ~1 M top-level events, an
       ~11× reduction in Python work in the hot path.
    3. **Unconditional clear + remove at depth 1**. Every top-level
       element (``<www>``, ``<proceedings>``, ``<phdthesis>``,
       ``<article>``, ...) is cleared and removed from the root's
       children list as soon as its end event fires — whether or
       not it matched ``record_tags``. This keeps ``root.children``
       bounded at ~1 element and prevents ``root.remove(elem)``
       from degenerating into an O(N) scan late in the parse.
    4. **Cheap guard on entity resolution**. The regex is only
       invoked when the chunk actually contains ``&``, saving
       several hundred ms per parse.

    Callers are free to accumulate yielded records in a list — we
    convert the XML element to a plain ``DumpRecord`` *inside* this
    iterator, before clearing the element.
    """
    if gzipped:
        f = gzip.open(xml_path, "rt", encoding="ISO-8859-1", errors="replace")
    else:
        f = open(xml_path, "rt", encoding="ISO-8859-1", errors="replace")

    parser = ET.XMLPullParser(events=("start", "end"))
    root: Optional[ET.Element] = None
    depth = 0
    doctype_skipped = False
    buffer = ""

    try:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                # EOF — flush whatever's left in the buffer and drain
                # any trailing events from the parser.
                if buffer:
                    if not doctype_skipped and "<!DOCTYPE" in buffer:
                        buffer = re.sub(
                            r"<!DOCTYPE[^>]*>\s*", "", buffer, count=1
                        )
                        doctype_skipped = True
                    if "&" in buffer:
                        buffer = resolve_entities(buffer)
                    parser.feed(buffer)
                    buffer = ""
                break

            buffer += chunk
            if not doctype_skipped and "<!DOCTYPE" in buffer:
                buffer = re.sub(
                    r"<!DOCTYPE[^>]*>\s*", "", buffer, count=1
                )
                doctype_skipped = True

            # Find a safe split point. ``\n`` works for DBLP (records
            # are one-per-line mostly) and guarantees no entity ever
            # spans the split.
            split = buffer.rfind("\n")
            if split == -1:
                # No newline in this chunk — keep waiting for more
                # data rather than feeding a half-record.
                continue
            to_feed = buffer[: split + 1]
            buffer = buffer[split + 1:]

            # Entity resolution is expensive; skip the regex when
            # the chunk has no ``&`` at all. DBLP's metadata is
            # mostly ASCII-clean, so this hits the fast path often.
            if "&" in to_feed:
                to_feed = resolve_entities(to_feed)
            parser.feed(to_feed)

            for event, elem in parser.read_events():
                if event == "start":
                    depth += 1
                    if depth == 1:
                        root = elem
                    continue
                # event == "end"
                depth -= 1
                if depth != 1:
                    # Either a nested element (depth > 1, ~92% of
                    # the stream) or the document root closing
                    # (depth == 0). Nothing to do.
                    continue
                # A top-level child just ended. Yield it if it's a
                # record we care about, then unconditionally clear
                # + remove to keep the root's child list bounded.
                if elem.tag in record_tags:
                    rec = element_to_record(elem)
                    if rec is not None:
                        yield rec
                elem.clear()
                if root is not None:
                    try:
                        root.remove(elem)
                    except ValueError:
                        pass
    finally:
        try:
            f.close()
        except Exception:
            pass
        try:
            parser.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# venue matching


def classify_record(
    rec: DumpRecord,
    venues: list[DblpVenueRule],
) -> Optional[str]:
    """Return the venue label a record matches, or ``None``."""
    key = rec.key.strip()
    # PACMPL path: if the record is in the PACMPL journal and its
    # <number> matches one of the venue's pacmpl_numbers, tag it.
    is_pacmpl = (
        rec.kind == "article"
        and rec.journal
        and "proc. acm program. lang." in rec.journal.lower()
    )
    number_upper = rec.number.strip().upper() if rec.number else None
    for venue in venues:
        if is_pacmpl and number_upper and venue.pacmpl_numbers:
            for n in venue.pacmpl_numbers:
                if n.strip().upper() == number_upper:
                    return venue.name
        if venue.key_prefixes:
            for pref in venue.key_prefixes:
                if pref and key.startswith(pref):
                    return venue.name
    return None


def record_to_paper(rec: DumpRecord, *, venue_label: str) -> PaperRecord:
    """Convert a ``DumpRecord`` into the internal ``PaperRecord``."""
    source_urls: list[str] = []
    if rec.url:
        source_urls.append(rec.url)
    for u in rec.ee_urls:
        if u not in source_urls:
            source_urls.append(u)
    return PaperRecord(
        title=rec.title,
        authors=rec.authors,
        year=rec.year,
        published=f"{rec.year}-01-01" if rec.year else None,
        venue=venue_label,
        abstract=None,
        doi=rec.doi,
        arxiv_id=None,
        dblp_key=normalize_dblp_key(rec.key),
        source_urls=source_urls,
        pdf_url=None,
        sources=["dblp"],
    )


# ---------------------------------------------------------------------------
# ingestion hash (skip re-parse when nothing changed)


def ingestion_hash(
    *,
    dump_identity: str,
    venues: list[DblpVenueRule],
    year_from: Optional[int],
    year_to: Optional[int],
) -> str:
    """Deterministic hash of everything that affects ingestion output."""
    material: dict[str, Any] = {
        "dump": dump_identity,
        "venues": [
            {
                "name": v.name,
                "key_prefixes": sorted(v.key_prefixes),
                "pacmpl_numbers": sorted(v.pacmpl_numbers),
            }
            for v in venues
        ],
        "year_from": year_from,
        "year_to": year_to,
    }
    import json as _json

    blob = _json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# download (conditional GET + atomic tempfile)


@dataclass
class DumpMetadata:
    url: str
    path: str
    size: int
    sha256: Optional[str]
    etag: Optional[str]
    last_modified: Optional[str]
    downloaded_at: str
    checked_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "path": self.path,
            "size": self.size,
            "sha256": self.sha256,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "downloaded_at": self.downloaded_at,
            "checked_at": self.checked_at,
        }

    def identity(self) -> str:
        """A stable identifier used in the ingestion hash.

        Prefer the server's ETag → Last-Modified → sha256 → size.
        """
        return (
            self.etag
            or self.last_modified
            or self.sha256
            or str(self.size)
            or "unknown"
        )


def _load_dump_meta(conn: sqlite3.Connection) -> Optional[DumpMetadata]:
    state = db.load_source_checkpoint(conn, "dblp", STATE_KEY_DUMP)
    if not state:
        return None
    try:
        return DumpMetadata(
            url=state.get("url", ""),
            path=state.get("path", ""),
            size=int(state.get("size", 0) or 0),
            sha256=state.get("sha256"),
            etag=state.get("etag"),
            last_modified=state.get("last_modified"),
            downloaded_at=state.get("downloaded_at", ""),
            checked_at=state.get("checked_at", state.get("downloaded_at", "")),
        )
    except (TypeError, ValueError):
        return None


def _save_dump_meta(
    conn: sqlite3.Connection, meta: DumpMetadata, error: Optional[str] = None
) -> None:
    db.save_source_state(
        conn,
        source="dblp",
        query_key=STATE_KEY_DUMP,
        checkpoint=meta.to_dict(),
        last_error=error,
    )


def _load_ingestion_state(conn: sqlite3.Connection) -> dict[str, Any]:
    return db.load_source_checkpoint(conn, "dblp", STATE_KEY_INGESTION)


def _save_ingestion_state(
    conn: sqlite3.Connection, state: dict[str, Any]
) -> None:
    db.save_source_state(
        conn,
        source="dblp",
        query_key=STATE_KEY_INGESTION,
        checkpoint=state,
        last_error=None,
    )


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_download(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    headers: dict[str, str],
) -> tuple[int, str, Optional[str], Optional[str]]:
    """Download ``url`` into ``dest`` via a sibling tempfile + ``os.replace``.

    Returns ``(status, size_or_0, etag, last_modified)``. For 304 the
    returned size is ``0``.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code == 304:
            return 304, 0, None, None
        resp.raise_for_status()
        etag = resp.headers.get("ETag")
        last_modified = resp.headers.get("Last-Modified")
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.",
            suffix=".part",
            dir=str(dest.parent),
        )
        size = 0
        try:
            with os.fdopen(tmp_fd, "wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)
                    size += len(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, dest)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise
    return resp.status_code, size, etag, last_modified


def _sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_dump_downloaded(
    cfg: DblpConfig,
    conn: sqlite3.Connection,
    *,
    force_download: bool,
    bypass_cache: bool,
    http_client: Optional[httpx.Client] = None,
) -> tuple[DumpMetadata, str]:
    """Make sure a usable local ``dblp.xml.gz`` exists.

    Returns ``(metadata, state)`` where ``state`` is one of:

    - ``"fresh"`` — local file is within the TTL and was not re-checked.
    - ``"not_modified"`` — HTTP 304 from the conditional GET.
    - ``"downloaded"`` — we pulled a new copy.
    - ``"reused"`` — local file exists and bypass/force was off and
      the TTL check was satisfied without an HTTP call.

    Also downloads ``dblp.dtd`` when missing (best-effort; a failure
    there doesn't block ingestion because we don't actually need the
    DTD to parse).
    """
    xml_gz_path = Path(cfg.local_xml_gz_path)
    dtd_path = Path(cfg.local_dtd_path)

    stored = _load_dump_meta(conn)
    ttl_seconds = cfg.refresh_ttl_days * 86400
    now = _utcnow()

    # Fast path: file exists, stored metadata is fresh, and caller
    # isn't forcing a refresh.
    if (
        not force_download
        and not bypass_cache
        and xml_gz_path.exists()
        and stored is not None
        and stored.downloaded_at
    ):
        try:
            age = (
                datetime.now(timezone.utc)
                - datetime.strptime(stored.downloaded_at, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                )
            ).total_seconds()
        except ValueError:
            age = ttl_seconds + 1
        if age < ttl_seconds:
            log.info(
                "dblp dump is fresh (%.0fs old, ttl=%dd); reusing",
                age,
                cfg.refresh_ttl_days,
            )
            stored.checked_at = now
            _save_dump_meta(conn, stored)
            return stored, "reused"

    # Build request headers for a conditional GET.
    headers = {"User-Agent": "plp/0.1"}
    if not force_download and stored is not None:
        if stored.etag:
            headers["If-None-Match"] = stored.etag
        elif stored.last_modified:
            headers["If-Modified-Since"] = stored.last_modified

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=httpx.Timeout(connect=30, read=None, write=60, pool=30),
        headers={"User-Agent": "plp/0.1"},
        follow_redirects=True,
    )
    try:
        log.info("dblp dump: GET %s", cfg.dump_url)
        try:
            status, size, etag, last_modified = _atomic_download(
                client, cfg.dump_url, xml_gz_path, headers=headers
            )
        except httpx.HTTPError as e:
            log.warning("dblp dump download failed: %s", e)
            if stored is None:
                raise
            # Preserve the previously-known good copy.
            stored.checked_at = now
            _save_dump_meta(
                conn, stored, error=f"http_error: {e}"
            )
            return stored, "reused"

        if status == 304:
            log.info("dblp dump: 304 Not Modified, reusing local copy")
            if stored is None:
                # Shouldn't happen — 304 means the server trusted our
                # conditional headers, which came from stored metadata.
                raise RuntimeError("304 without prior metadata")
            stored.checked_at = now
            _save_dump_meta(conn, stored)
            return stored, "not_modified"

        # New download — re-hash for integrity + future skip checks.
        sha = _sha256_file(xml_gz_path)
        meta = DumpMetadata(
            url=cfg.dump_url,
            path=str(xml_gz_path),
            size=size,
            sha256=sha,
            etag=etag,
            last_modified=last_modified,
            downloaded_at=now,
            checked_at=now,
        )
        _save_dump_meta(conn, meta)

        # Best-effort DTD fetch. Failures are logged and ignored;
        # entity resolution works without it.
        if not dtd_path.exists() or force_download:
            try:
                log.info("dblp dump: GET %s", cfg.dtd_url)
                _atomic_download(
                    client, cfg.dtd_url, dtd_path, headers={"User-Agent": "plp/0.1"}
                )
            except httpx.HTTPError as e:
                log.warning("dblp dtd download failed (non-fatal): %s", e)

        return meta, "downloaded"
    finally:
        if owns_client:
            client.close()


# ---------------------------------------------------------------------------
# top-level fetch


@dataclass
class DumpFetchState:
    papers_seen: int = 0
    stopped_reason: str = "ok"
    dump_state: str = "unknown"
    skipped_ingestion: bool = False
    dump_meta: Optional[DumpMetadata] = None
    ingestion_hash: Optional[str] = None


def _effective_year_range(
    cfg: DblpConfig,
) -> tuple[Optional[int], Optional[int]]:
    current_year = datetime.now(timezone.utc).year
    y_from = cfg.year_from
    y_to = cfg.year_to if cfg.year_to is not None else current_year
    return y_from, y_to


def fetch(
    *,
    cfg: DblpConfig,
    conn: sqlite3.Connection,
    cache: RequestCache,  # kept for signature symmetry; unused here
    upsert: Callable[[PaperRecord], tuple[int, str]],
    load_checkpoint: Callable[[str], dict],  # unused but part of the contract
    save_checkpoint: Callable[[str, dict, Optional[str]], None],
    bypass_cache: bool = False,
    force_download: bool = False,
    reindex: bool = False,
    stop_event: Optional[object] = None,
) -> "DblpBackendResult":  # forward-ref to the package-level dataclass
    """Dump-mode entry point.

    Flow:
      1. ``ensure_dump_downloaded`` — cache-aware download.
      2. Compute ingestion hash. Skip if it matches the stored one
         (unless ``reindex``).
      3. Stream-parse. For each matching record, upsert via the
         provided callback.
      4. Save the new ingestion hash + count on success.
    """
    from plp.sources.dblp import DblpBackendResult  # local import avoids cycle

    state = DumpFetchState()

    def _should_stop() -> bool:
        if stop_event is None:
            return False
        is_set = getattr(stop_event, "is_set", None)
        return bool(is_set and is_set())

    try:
        meta, dstate = ensure_dump_downloaded(
            cfg,
            conn,
            force_download=force_download or cfg.force_download,
            bypass_cache=bypass_cache,
        )
    except Exception as e:  # noqa: BLE001
        log.error("dblp dump unavailable: %s", e)
        state.stopped_reason = f"dump_unavailable: {e}"
        return DblpBackendResult(
            mode="dump",
            papers_seen=0,
            stopped_reason=state.stopped_reason,
            extras={"dump_state": "error", "error": str(e)[:300]},
        )

    state.dump_meta = meta
    state.dump_state = dstate
    y_from, y_to = _effective_year_range(cfg)
    current_hash = ingestion_hash(
        dump_identity=meta.identity(),
        venues=cfg.venues,
        year_from=y_from,
        year_to=y_to,
    )
    state.ingestion_hash = current_hash

    prior = _load_ingestion_state(conn)
    if (
        not reindex
        and prior
        and prior.get("hash") == current_hash
        and dstate in ("reused", "not_modified")
    ):
        log.info(
            "dblp ingestion skipped — hash unchanged (prior count=%s)",
            prior.get("papers_ingested"),
        )
        state.skipped_ingestion = True
        state.papers_seen = int(prior.get("papers_ingested") or 0)
        return DblpBackendResult(
            mode="dump",
            papers_seen=state.papers_seen,
            stopped_reason="skipped",
            extras={
                "dump_state": dstate,
                "dump_size": meta.size,
                "dump_sha256": (meta.sha256 or "")[:16],
                "dump_downloaded_at": meta.downloaded_at,
                "ingestion_hash": current_hash[:16],
                "skipped_ingestion": True,
            },
        )

    # -- actually stream-parse the dump -----------------------------------
    xml_path_str = cfg.local_xml_path or cfg.local_xml_gz_path
    xml_path = Path(xml_path_str)
    gzipped = str(xml_path).endswith(".gz")
    if not xml_path.exists():
        state.stopped_reason = f"dump_missing: {xml_path}"
        return DblpBackendResult(
            mode="dump",
            papers_seen=0,
            stopped_reason=state.stopped_reason,
        )

    start_ts = time.monotonic()
    records_considered = 0
    records_ingested = 0

    try:
        for rec in iter_records(xml_path, gzipped=gzipped):
            if _should_stop():
                state.stopped_reason = "interrupted"
                break
            records_considered += 1
            if rec.year is not None:
                if y_from is not None and rec.year < y_from:
                    continue
                if y_to is not None and rec.year > y_to:
                    continue
            venue_label = classify_record(rec, cfg.venues)
            if venue_label is None:
                continue
            paper = record_to_paper(rec, venue_label=venue_label)
            try:
                upsert(paper)
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "dblp upsert failed for %s: %s", rec.key[:80], e
                )
                continue
            records_ingested += 1
    except Exception as e:  # noqa: BLE001
        log.error("dblp dump parse failed: %s", e)
        state.stopped_reason = f"parse_error: {e}"

    state.papers_seen = records_ingested
    if state.stopped_reason in ("ok", "interrupted") or state.stopped_reason == "ok":
        pass  # keep as-is

    elapsed = time.monotonic() - start_ts
    log.info(
        "dblp dump ingestion: considered=%d ingested=%d elapsed=%.1fs",
        records_considered,
        records_ingested,
        elapsed,
    )

    # Only write a fresh ingestion state when the parse fully succeeded.
    # Interrupted runs leave the prior state in place so a later run
    # re-parses (already-upserted rows are idempotent).
    if state.stopped_reason == "ok":
        _save_ingestion_state(
            conn,
            {
                "hash": current_hash,
                "papers_ingested": records_ingested,
                "records_considered": records_considered,
                "completed_at": _utcnow(),
                "elapsed_seconds": round(elapsed, 2),
                "dump_identity": meta.identity(),
            },
        )

    return DblpBackendResult(
        mode="dump",
        papers_seen=records_ingested,
        stopped_reason=state.stopped_reason,
        extras={
            "dump_state": dstate,
            "dump_size": meta.size,
            "dump_sha256": (meta.sha256 or "")[:16],
            "dump_downloaded_at": meta.downloaded_at,
            "records_considered": records_considered,
            "ingestion_hash": current_hash[:16],
            "elapsed_seconds": round(elapsed, 2),
        },
    )
