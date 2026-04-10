"""ACM Digital Library indexer.

Combines DBLP metadata already stored on papers with (optional) Crossref
enrichment to decide whether a paper is "ACM-related" and, if so, to
emit stable links. No HTML scraping — we only use fields we already
have locally.

Signals (conservative):

- DOI starts with an ACM prefix (default ``10.1145/``).
- Any of the paper's ``source_urls`` contains an ACM host
  (default ``dl.acm.org``).
- Crossref publisher contains "Association for Computing Machinery",
  or Crossref ``member`` equals the configured ACM member id
  (default ``"320"``).

If the DOI prefix matches we emit the canonical
``https://dl.acm.org/doi/<doi>`` URL. If only Crossref says "ACM" but
the DOI isn't a ``10.1145/`` DOI we mark the paper as ``ambiguous``
rather than guessing a DL URL.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from plp import db
from plp.config import AcmConfig
from plp.normalize import normalize_dblp_key, normalize_doi


log = logging.getLogger("plp.acm")


# ---------------------------------------------------------------------------


@dataclass
class AcmDecision:
    status: str  # indexed|no-acm-link|ambiguous|failed
    acm_doi_url: Optional[str]
    acm_dl_url: Optional[str]
    acm_article_id: Optional[str]
    crossref_verified: bool
    reason: str


def _source_urls(row: sqlite3.Row) -> list[str]:
    raw = row["source_urls"] if "source_urls" in row.keys() else None
    if not raw:
        return []
    try:
        v = json.loads(raw)
        return [str(x) for x in v if x]
    except json.JSONDecodeError:
        return []


def _has_acm_url(source_urls: Iterable[str], hosts: list[str]) -> bool:
    lowered = [h.lower() for h in hosts]
    for u in source_urls:
        if not isinstance(u, str):
            continue
        u_low = u.lower()
        if any(h in u_low for h in lowered):
            return True
    return False


def _doi_prefix_matches(doi: Optional[str], prefixes: list[str]) -> bool:
    if not doi:
        return False
    return any(doi.startswith(p) for p in prefixes)


def _extract_article_id(doi: Optional[str]) -> Optional[str]:
    """For ``10.1145/<something>``, return ``<something>``."""
    if not doi:
        return None
    marker = "10.1145/"
    if doi.startswith(marker):
        return doi[len(marker):] or None
    return None


def _crossref_looks_like_acm(
    crossref_row: Optional[sqlite3.Row], acm_member_id: str
) -> bool:
    if crossref_row is None:
        return False
    if (crossref_row["member"] or "").strip() == acm_member_id:
        return True
    publisher = (crossref_row["publisher"] or "").lower()
    return "association for computing machinery" in publisher


def decide(
    row: sqlite3.Row,
    crossref_row: Optional[sqlite3.Row],
    cfg: AcmConfig,
) -> AcmDecision:
    """Apply the detection rules to a paper row.

    ``crossref_row`` is the matching ``crossref_enrichment`` row or ``None``.
    """
    doi = normalize_doi(row["doi"])
    source_urls = _source_urls(row)

    doi_is_acm = _doi_prefix_matches(doi, cfg.doi_prefixes)
    url_is_acm = _has_acm_url(source_urls, cfg.acm_url_hosts)
    crossref_says_acm = _crossref_looks_like_acm(
        crossref_row, cfg.crossref_member_id
    )

    acm_doi_url = f"https://doi.org/{doi}" if doi else None
    acm_dl_url: Optional[str] = None
    acm_article_id = _extract_article_id(doi) if doi_is_acm else None

    if doi_is_acm and cfg.emit_dl_url_when_doi_prefix_matches and doi:
        acm_dl_url = f"https://dl.acm.org/doi/{doi}"

    # Decision table
    if doi_is_acm:
        reason_parts = ["doi_prefix"]
        if crossref_says_acm:
            reason_parts.append("crossref_verified")
        if url_is_acm:
            reason_parts.append("dblp_url")
        return AcmDecision(
            status="indexed",
            acm_doi_url=acm_doi_url,
            acm_dl_url=acm_dl_url,
            acm_article_id=acm_article_id,
            crossref_verified=crossref_says_acm,
            reason="+".join(reason_parts),
        )

    if url_is_acm:
        # DBLP has a dl.acm.org URL but the DOI (if any) is not 10.1145/.
        # That happens very rarely but is enough signal to index the
        # paper if Crossref confirms, otherwise ambiguous.
        if crossref_says_acm:
            return AcmDecision(
                status="indexed",
                acm_doi_url=acm_doi_url,
                acm_dl_url=None,  # we don't invent a DL URL
                acm_article_id=None,
                crossref_verified=True,
                reason="dblp_url+crossref",
            )
        return AcmDecision(
            status="ambiguous",
            acm_doi_url=acm_doi_url,
            acm_dl_url=None,
            acm_article_id=None,
            crossref_verified=False,
            reason="dblp_url_only",
        )

    if crossref_says_acm:
        # Crossref says ACM but we have neither a 10.1145/ DOI nor a
        # dl.acm.org URL — don't guess a DL link.
        return AcmDecision(
            status="ambiguous",
            acm_doi_url=acm_doi_url,
            acm_dl_url=None,
            acm_article_id=None,
            crossref_verified=True,
            reason="crossref_only",
        )

    return AcmDecision(
        status="no-acm-link",
        acm_doi_url=acm_doi_url,
        acm_dl_url=None,
        acm_article_id=None,
        crossref_verified=False,
        reason="no_signals",
    )


# ---------------------------------------------------------------------------
# hashing


def compute_input_hash(
    row: sqlite3.Row,
    crossref_row: Optional[sqlite3.Row],
    cfg: AcmConfig,
) -> str:
    """Hash the ACM-relevant inputs.

    If any of these change, the ACM index entry must be recomputed:

    - DOI
    - DBLP key
    - source_urls (any entry matching an ACM host)
    - Crossref member, publisher, container_title
    - ACM config (doi_prefixes, member id)
    """
    acm_urls = [
        u
        for u in _source_urls(row)
        if any(h.lower() in u.lower() for h in cfg.acm_url_hosts)
    ]
    material = {
        "doi": normalize_doi(row["doi"]) or "",
        "dblp": normalize_dblp_key(row["dblp_key"]) or "",
        "acm_urls": sorted(acm_urls),
        "crossref_member": (crossref_row["member"] if crossref_row else "") or "",
        "crossref_publisher": (
            crossref_row["publisher"] if crossref_row else ""
        ) or "",
        "crossref_container": (
            crossref_row["container_title"] if crossref_row else ""
        ) or "",
        "cfg_prefixes": sorted(cfg.doi_prefixes),
        "cfg_hosts": sorted(cfg.acm_url_hosts),
        "cfg_member": cfg.crossref_member_id,
    }
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# runner


@dataclass
class AcmIndexStats:
    indexed: int = 0
    ambiguous: int = 0
    no_link: int = 0
    skipped: int = 0
    failed: int = 0


def index_all(
    conn: sqlite3.Connection,
    cfg: AcmConfig,
    *,
    force: bool = False,
    stop_flag: Optional[object] = None,
) -> AcmIndexStats:
    """Walk every paper and keep its ``acm_index`` row up to date."""
    stats = AcmIndexStats()
    if not cfg.enabled:
        return stats
    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    paper_ids = [r["id"] for r in rows]
    crossref_map = db.load_crossref_by_paper_ids(conn, paper_ids)
    existing_map = db.load_acm_by_paper_ids(conn, paper_ids)

    for row in rows:
        if stop_flag is not None and getattr(stop_flag, "is_set", lambda: False)():
            log.warning(
                "acm indexing interrupted after %d paper(s)", stats.indexed + stats.no_link + stats.ambiguous
            )
            return stats
        crossref_row = crossref_map.get(row["id"])
        ih = compute_input_hash(row, crossref_row, cfg)
        existing = existing_map.get(row["id"])
        if not force and existing is not None and existing["input_hash"] == ih:
            stats.skipped += 1
            continue
        try:
            decision = decide(row, crossref_row, cfg)
        except Exception as e:  # noqa: BLE001
            log.warning("acm decision failed for paper %s: %s", row["id"], e)
            db.upsert_acm_index(
                conn,
                paper_id=row["id"],
                doi=normalize_doi(row["doi"]),
                acm_doi_url=None,
                acm_dl_url=None,
                acm_article_id=None,
                source_dblp_key=normalize_dblp_key(row["dblp_key"]),
                crossref_verified=False,
                input_hash=ih,
                status="failed",
                reason=str(e)[:300],
            )
            stats.failed += 1
            continue
        db.upsert_acm_index(
            conn,
            paper_id=row["id"],
            doi=normalize_doi(row["doi"]),
            acm_doi_url=decision.acm_doi_url,
            acm_dl_url=decision.acm_dl_url,
            acm_article_id=decision.acm_article_id,
            source_dblp_key=normalize_dblp_key(row["dblp_key"]),
            crossref_verified=decision.crossref_verified,
            input_hash=ih,
            status=decision.status,
            reason=decision.reason,
        )
        if decision.status == "indexed":
            stats.indexed += 1
        elif decision.status == "ambiguous":
            stats.ambiguous += 1
        else:
            stats.no_link += 1
    return stats
