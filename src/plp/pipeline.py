"""Top-level orchestration for fetch/classify/export.

Keeping the logic here (instead of in ``cli.py``) keeps the CLI
thin and makes it easy to reuse the pipeline from tests or scripts.
"""

from __future__ import annotations

import logging
import signal
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from plp import acm as acm_module
from plp import db
from plp.cache import RequestCache
from plp.concurrency import TokenBucket
from plp.classifier import (
    Classifier,
    ClassifierInputs,
    compute_input_hash,
    paper_inputs_from_row,
    taxonomy_hash,
)
from plp.config import Config
from plp.exporters.json_export import write_json
from plp.exporters.markdown import write_markdown
from plp.models import PaperRecord
from plp.sources import arxiv, dblp
from plp.sources.crossref import (
    CrossrefClient,
    enrichment_input_hash,
    pick_unambiguous_match,
)
from plp.views import ViewFilters, run_view


log = logging.getLogger("plp.pipeline")


# ---------------------------------------------------------------------------
# Ctrl-C handling: one SIGINT flips the shared flag; a second one is
# allowed to raise KeyboardInterrupt normally.


class StopFlag:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._hits = 0

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()
        self._hits += 1


def install_sigint_handler(flag: StopFlag):
    previous = signal.getsignal(signal.SIGINT)

    def _handler(signum, frame):
        if flag._hits >= 1:
            # Second Ctrl-C: restore and re-raise.
            signal.signal(signal.SIGINT, previous)
            raise KeyboardInterrupt
        log.warning(
            "interrupt received — finishing current item and stopping (Ctrl-C again to abort)"
        )
        flag.set()

    signal.signal(signal.SIGINT, _handler)
    return previous


# ---------------------------------------------------------------------------


@dataclass
class FetchStats:
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0

    def absorb(self, action: str) -> None:
        if action == "inserted":
            self.inserted += 1
        elif action == "updated":
            self.updated += 1
        elif action == "skipped":
            self.skipped += 1
        else:
            self.failed += 1


def _make_upsert(conn: sqlite3.Connection, counters: FetchStats):
    """Wrap ``db.upsert_paper`` so it tallies results and swallows
    per-paper errors without killing the run.
    """

    def _upsert(record: PaperRecord) -> tuple[int, str]:
        try:
            pid, action = db.upsert_paper(conn, record)
            counters.absorb(action)
            return pid, action
        except Exception as e:  # noqa: BLE001
            log.warning("failed to upsert paper %r: %s", record.title[:80], e)
            counters.failed += 1
            return 0, "failed"

    return _upsert


def run_fetch(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    sources: Optional[list[str]] = None,
    refresh: bool = False,
    force_download: bool = False,
    reindex_dblp: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Fetch from enabled sources. Each source runs independently so
    that a failure in one cannot destroy data from another.
    """
    db.mark_stale_fetch_runs_interrupted(conn)
    cache = RequestCache(conn, cfg.cache)
    results: dict[str, Any] = {}
    wanted = set(sources) if sources else None

    # -- arXiv ----------------------------------------------------------------
    if cfg.arxiv.enabled and (wanted is None or "arxiv" in wanted):
        counters = FetchStats()
        run_id = db.start_fetch_run(conn, "arxiv")
        query_key = "arxiv:" + ",".join(cfg.arxiv.categories)

        def _load() -> dict:
            return db.load_source_checkpoint(conn, "arxiv", query_key)

        def _save(ckpt: dict, err: Optional[str]) -> None:
            db.save_source_state(
                conn,
                source="arxiv",
                query_key=query_key,
                checkpoint=ckpt,
                last_error=err,
            )

        try:
            result = arxiv.fetch(
                cfg=cfg.arxiv,
                cache=cache,
                upsert=_make_upsert(conn, counters),
                load_checkpoint=_load,
                save_checkpoint=_save,
                bypass_cache=refresh,
                stop_event=stop_flag,
            )
            status = "interrupted" if result.stopped_reason == "interrupted" else "ok"
            db.finish_fetch_run(
                conn,
                run_id,
                status=status,
                inserted=counters.inserted,
                updated=counters.updated,
                skipped=counters.skipped,
                failed=counters.failed,
                note=result.stopped_reason,
            )
            results["arxiv"] = {
                "stats": counters.__dict__,
                "pages_fetched": result.pages_fetched,
                "papers_seen": result.papers_seen,
                "stopped_reason": result.stopped_reason,
            }
        except Exception as e:  # noqa: BLE001
            log.exception("arxiv fetch crashed: %s", e)
            db.finish_fetch_run(
                conn,
                run_id,
                status="error",
                inserted=counters.inserted,
                updated=counters.updated,
                skipped=counters.skipped,
                failed=counters.failed,
                note=str(e)[:500],
            )
            results["arxiv"] = {"error": str(e), "stats": counters.__dict__}

    # -- DBLP -----------------------------------------------------------------
    if cfg.dblp.enabled and (wanted is None or "dblp" in wanted):
        if stop_flag is not None and stop_flag.is_set():
            results["dblp"] = {"skipped": "interrupted"}
            return results

        counters = FetchStats()
        run_id = db.start_fetch_run(conn, "dblp")

        def _load(qk: str) -> dict:
            return db.load_source_checkpoint(conn, "dblp", qk)

        def _save(qk: str, ckpt: dict, err: Optional[str]) -> None:
            db.save_source_state(
                conn,
                source="dblp",
                query_key=qk,
                checkpoint=ckpt,
                last_error=err,
            )

        try:
            result = dblp.fetch(
                cfg=cfg.dblp,
                conn=conn,
                cache=cache,
                upsert=_make_upsert(conn, counters),
                load_checkpoint=_load,
                save_checkpoint=_save,
                bypass_cache=refresh,
                force_download=force_download,
                reindex=reindex_dblp,
                stop_event=stop_flag,
            )
            status = "interrupted" if result.stopped_reason == "interrupted" else "ok"
            db.finish_fetch_run(
                conn,
                run_id,
                status=status,
                inserted=counters.inserted,
                updated=counters.updated,
                skipped=counters.skipped,
                failed=counters.failed,
                note=result.stopped_reason,
            )
            results["dblp"] = {
                "mode": result.mode,
                "stats": counters.__dict__,
                "papers_seen": result.papers_seen,
                "stopped_reason": result.stopped_reason,
                **result.extras,
            }
        except Exception as e:  # noqa: BLE001
            log.exception("dblp fetch crashed: %s", e)
            db.finish_fetch_run(
                conn,
                run_id,
                status="error",
                inserted=counters.inserted,
                updated=counters.updated,
                skipped=counters.skipped,
                failed=counters.failed,
                note=str(e)[:500],
            )
            results["dblp"] = {"error": str(e), "stats": counters.__dict__}

    return results


# ---------------------------------------------------------------------------
# classification


def _stop_set(stop_flag: Optional[StopFlag]) -> bool:
    """Safe check that treats ``None`` as "never set"."""
    if stop_flag is None:
        return False
    is_set = getattr(stop_flag, "is_set", None)
    return bool(is_set and is_set())


def _derive_db_path(conn: sqlite3.Connection) -> Optional[str]:
    """Return the file path backing ``conn``, or ``None`` for ``:memory:``.

    Parallel workers need to open their own connections against the
    same file as the main thread. Reading ``cfg.db_path`` would miss
    cases where callers (especially tests) construct a connection
    against a different path; ``PRAGMA database_list`` is authoritative.
    """
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        file_path = row["file"]
    except (IndexError, KeyError):
        file_path = row[2] if len(row) > 2 else None
    return file_path or None


def run_classify(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Classify every paper whose stored hash doesn't match the current one.

    Concurrency model
    -----------------
    A single ``Classifier`` instance (sharing one ``httpx.Client``) is
    used by ``cfg.classifier.max_workers`` threads. Each worker:

    1. Opens its own SQLite connection (WAL mode → safe concurrent use).
    2. Atomically **claims** the paper via
       ``db.try_acquire_classify_claim`` — no two workers ever touch the
       same paper at the same time.
    3. Re-reads the row after claiming and re-checks the input hash, so
       a paper another worker already finished is a fast no-op
       (``status="fresh"``).
    4. Acquires a shared semaphore (``max_inflight_requests``) before
       the HTTP call, limiting in-flight classifier requests globally.
    5. Writes the success or failure result to its own connection, then
       releases the claim.

    Correctness invariants preserved from the sequential version:

    - Writes remain per-paper transactions (no long write locks).
    - The stored classification hash stays the single source of truth
      for "is this paper current?"; workers that race on a paper
      whose hash already matches return without calling the API.
    - Interrupts: committed work is durable; in-flight HTTP calls are
      allowed to finish (we can't cancel them), then the pool shuts
      down cleanly. Leases expire on their own, so crashed workers
      never leave a paper permanently claimed.
    """
    if not cfg.classifier.enabled:
        return {"classified": 0, "failed": 0, "skipped": 0, "note": "disabled"}

    api_key = cfg.classifier_api_key()
    tax_hash = taxonomy_hash(cfg.taxonomy)
    prompt_version = cfg.classifier.prompt_version
    model = cfg.classifier.model

    def _current_hash(row) -> str:
        return compute_input_hash(
            inputs=paper_inputs_from_row(row),
            prompt_version=prompt_version,
            model=model,
            taxonomy_hash_value=tax_hash,
        )

    cooldown_cutoff = None
    if cfg.classifier.retry_cooldown_seconds > 0:
        cooldown_cutoff = (
            datetime.now(timezone.utc)
            - timedelta(seconds=cfg.classifier.retry_cooldown_seconds)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    pending_rows = list(
        db.iter_papers_needing_classification(
            conn,
            current_input_hash_fn=_current_hash,
            cooldown_cutoff_iso=cooldown_cutoff,
            force=force,
        )
    )
    pending_count = len(pending_rows)
    if not pending_count:
        return {
            "classified": 0, "failed": 0, "skipped": 0, "pending": 0,
            "busy": 0, "fresh": 0, "stopped": 0, "workers": 0,
        }

    if not api_key:
        log.error(
            "classifier enabled but no API key available (env var %s not set)",
            cfg.classifier.api_key_env,
        )
        return {
            "classified": 0,
            "failed": 0,
            "skipped": pending_count,
            "error": "missing API key",
        }

    pending_ids: list[int] = [int(r["id"]) for r in pending_rows]
    db_path = _derive_db_path(conn) or cfg.db_path
    lease_s = max(30, cfg.classifier.lease_timeout_seconds)
    max_workers = max(1, cfg.classifier.max_workers)
    max_inflight = max(1, cfg.classifier.max_inflight_requests)
    rate_sem = threading.Semaphore(max_inflight)

    counters: dict[str, int] = {
        "classified": 0,
        "failed": 0,
        "busy": 0,
        "fresh": 0,
        "stopped": 0,
        "gone": 0,
    }
    counters_lock = threading.Lock()

    def _bump(key: str) -> None:
        with counters_lock:
            counters[key] = counters.get(key, 0) + 1

    def _worker(paper_id: int) -> str:
        if _stop_set(stop_flag):
            return "stopped"
        wconn = db.open_worker_connection(db_path)
        token = uuid.uuid4().hex
        try:
            if not db.try_acquire_classify_claim(
                wconn, paper_id=paper_id, token=token, lease_seconds=lease_s
            ):
                return "busy"
            try:
                row = wconn.execute(
                    "SELECT * FROM papers WHERE id = ?", (paper_id,)
                ).fetchone()
                if row is None:
                    return "gone"
                current = _current_hash(row)
                if (
                    not force
                    and row["classification_input_hash"] == current
                    and row["topic"]
                ):
                    return "fresh"
                inputs = paper_inputs_from_row(row)

                if _stop_set(stop_flag):
                    return "stopped"
                with rate_sem:
                    if _stop_set(stop_flag):
                        return "stopped"
                    try:
                        result, err = classifier.classify(inputs)
                    except Exception as e:  # noqa: BLE001
                        log.warning(
                            "classifier error for paper id=%s: %s", paper_id, e
                        )
                        db.record_classification_failure(
                            wconn, paper_id=paper_id, error=str(e)
                        )
                        return "failed"

                if result is None:
                    log.warning(
                        "invalid classifier output for paper id=%s: %s",
                        paper_id,
                        err,
                    )
                    db.record_classification_failure(
                        wconn, paper_id=paper_id, error=err or "invalid output"
                    )
                    return "failed"

                db.update_classification(
                    wconn,
                    paper_id=paper_id,
                    classification=result,
                    input_hash=current,
                    prompt_version=prompt_version,
                    model=model,
                    taxonomy_hash=tax_hash,
                )
                return "classified"
            finally:
                db.release_classify_claim(
                    wconn, paper_id=paper_id, token=token
                )
        finally:
            try:
                wconn.close()
            except Exception:
                pass

    classifier = Classifier(
        cfg.classifier, taxonomy=cfg.taxonomy, api_key=api_key
    )
    try:
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="plp-classify"
        ) as ex:
            futures = {ex.submit(_worker, pid): pid for pid in pending_ids}
            try:
                for fut in as_completed(futures):
                    try:
                        status = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.warning("classify worker crashed: %s", e)
                        _bump("failed")
                        continue
                    _bump(status)
            except KeyboardInterrupt:
                if stop_flag is not None:
                    stop_flag.set()
                # Let as_completed drain the in-flight ones.
                for fut in as_completed(futures):
                    try:
                        _bump(fut.result())
                    except Exception:
                        _bump("failed")
    finally:
        classifier.close()

    return {
        **counters,
        "pending": pending_count,
        "workers": max_workers,
        "max_inflight": max_inflight,
        # Maintain the previous key so existing callers/tests keep
        # working without surprises.
        "skipped": counters.get("fresh", 0) + counters.get("busy", 0),
    }


# ---------------------------------------------------------------------------
# crossref enrichment


def _write_crossref_status(
    wconn: sqlite3.Connection,
    *,
    paper_id: int,
    doi: Optional[str],
    status: str,
    input_hash: str,
    note: Optional[str] = None,
) -> None:
    """Helper: write a terminal (no-work) Crossref row for a paper."""
    db.upsert_crossref_enrichment(
        wconn,
        paper_id=paper_id,
        doi=doi,
        work_url=None,
        member=None,
        publisher=None,
        container_title=None,
        type_=None,
        published_date=None,
        crossref_indexed_at=None,
        input_hash=input_hash,
        status=status,
        note=note,
    )


def _is_enrich_fresh(
    existing: Optional[sqlite3.Row],
    current_hash: str,
    cooldown_cutoff_iso: Optional[str],
) -> bool:
    """Decide whether a paper with an existing ``crossref_enrichment``
    row should be skipped on this run.

    Rules, in order:

    1. No existing row → not fresh (needs processing).
    2. Hash mismatch → not fresh (inputs changed; reprocess).
    3. Hash match, terminal status (``enriched`` /
       ``no-doi`` / ``ambiguous``) → **fresh**, skip.
    4. Hash match, status ``failed`` or ``not-found``:
       - No cooldown configured → not fresh (retry every run).
       - ``enriched_at`` (= last attempt time, since ``upsert``
         stamps it on every write) is **more recent** than
         ``cooldown_cutoff_iso`` → fresh (still in cooldown).
       - Otherwise → not fresh (cooldown elapsed, retry).
    """
    if existing is None:
        return False
    if existing["input_hash"] != current_hash:
        return False
    if existing["status"] not in ("failed", "not-found"):
        return True
    if cooldown_cutoff_iso is None:
        return False
    last_attempt = existing["enriched_at"]
    if last_attempt and last_attempt > cooldown_cutoff_iso:
        return True
    return False


def _run_enrich_crossref(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    refresh_cache: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Parallel Crossref enrichment.

    A shared ``httpx.Client`` is used by a pool of
    ``cfg.crossref.max_workers`` threads; an additional semaphore
    bounds concurrent in-flight requests via
    ``cfg.crossref.max_inflight_requests`` so raising worker count
    doesn't accidentally overwhelm Crossref's polite pool.

    Per-paper safety mirrors the classifier path: each worker opens
    its own SQLite connection, atomically claims the paper, re-checks
    the input hash, runs the HTTP call, and writes the result. On
    interrupt or crash, in-flight calls finish, committed rows stay
    durable, and claim leases expire on their own so nothing is ever
    permanently stuck.
    """
    if not cfg.crossref.enabled:
        return {"status": "disabled", "enriched": 0, "skipped": 0}

    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    existing_map = db.load_crossref_by_paper_ids(
        conn, [r["id"] for r in rows]
    )

    counters: dict[str, int] = {
        "enriched": 0,
        "skipped": 0,
        "not_found": 0,
        "ambiguous": 0,
        "failed": 0,
        "abstracts_applied": 0,
        "busy": 0,
        "fresh": 0,
        "gone": 0,
        "stopped": 0,
    }
    counters_lock = threading.Lock()

    def _bump(key: str, n: int = 1) -> None:
        with counters_lock:
            counters[key] = counters.get(key, 0) + n

    # Retry-cooldown cutoff: failed rows whose last attempt is newer
    # than this timestamp stay in cooldown and are skipped. Older
    # failed rows become eligible for retry even though their
    # input_hash still matches.
    cooldown_cutoff: Optional[str] = None
    if cfg.crossref.retry_cooldown_seconds and cfg.crossref.retry_cooldown_seconds > 0:
        cooldown_cutoff = (
            datetime.now(timezone.utc)
            - timedelta(seconds=cfg.crossref.retry_cooldown_seconds)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Main thread: plan the work list and handle "terminal" papers
    # (already-fresh, no-doi without fallback) without spawning workers.
    tasks: list[int] = []
    for row in rows:
        paper_id = int(row["id"])
        doi = row["doi"]
        title = row["title"] or ""
        year = row["year"]
        input_hash = enrichment_input_hash(
            doi=doi,
            title=title,
            year=year,
            fallback_enabled=cfg.crossref.search_by_title_fallback,
        )
        existing = existing_map.get(paper_id)
        if not force and _is_enrich_fresh(existing, input_hash, cooldown_cutoff):
            counters["skipped"] += 1
            continue

        has_doi_path = bool(doi) and cfg.crossref.enrich_from_doi
        has_search_path = cfg.crossref.search_by_title_fallback and bool(title)
        if not has_doi_path and not has_search_path:
            _write_crossref_status(
                conn,
                paper_id=paper_id,
                doi=None,
                status="no-doi",
                input_hash=input_hash,
            )
            counters["skipped"] += 1
            continue
        tasks.append(paper_id)

    if not tasks:
        return {
            "status": "ok",
            **counters,
            "workers": 0,
            "max_inflight": 0,
        }

    max_workers = max(1, cfg.crossref.max_workers)
    max_inflight = max(1, cfg.crossref.max_inflight_requests)
    rate_sem = threading.Semaphore(max_inflight)
    lease_s = max(30, cfg.crossref.lease_timeout_seconds)
    db_path = _derive_db_path(conn) or cfg.db_path

    # Rate cap: one shared token bucket across all workers. A value
    # of 0 disables the bucket (in which case rate is shaped only by
    # ``max_inflight_requests`` + response latency). With the default
    # 10 rps + burst=10, each worker calls ``bucket.acquire()`` right
    # before the HTTP request, *inside* the in-flight semaphore —
    # this is intentional, see the worker body for rationale.
    rate_bucket: Optional[TokenBucket] = None
    if cfg.crossref.max_rps and cfg.crossref.max_rps > 0:
        rate_bucket = TokenBucket(
            rate_per_sec=cfg.crossref.max_rps,
            burst=cfg.crossref.rps_burst,
        )

    # Shared HTTP client for all workers. ``httpx.Client`` is
    # thread-safe; each worker wraps it in its own ``CrossrefClient``
    # so cache reads/writes bind to the worker's own SQLite connection.
    user_agent = "plp/0.1"
    if cfg.crossref.mailto:
        user_agent = f"plp/0.1 (mailto:{cfg.crossref.mailto})"
    shared_http = httpx.Client(
        timeout=cfg.crossref.request_timeout_seconds,
        headers={"User-Agent": user_agent, "Accept": "application/json"},
        follow_redirects=True,
    )

    def _worker(paper_id: int) -> str:
        if _stop_set(stop_flag):
            return "stopped"
        wconn = db.open_worker_connection(db_path)
        token = uuid.uuid4().hex
        try:
            if not db.try_acquire_enrich_claim(
                wconn, paper_id=paper_id, token=token, lease_seconds=lease_s
            ):
                return "busy"
            try:
                row = wconn.execute(
                    "SELECT * FROM papers WHERE id = ?", (paper_id,)
                ).fetchone()
                if row is None:
                    return "gone"
                doi = row["doi"]
                title = row["title"] or ""
                year = row["year"]
                current_hash = enrichment_input_hash(
                    doi=doi,
                    title=title,
                    year=year,
                    fallback_enabled=cfg.crossref.search_by_title_fallback,
                )
                existing_row = db.get_crossref_row(wconn, paper_id)
                if not force and _is_enrich_fresh(
                    existing_row, current_hash, cooldown_cutoff
                ):
                    return "fresh"

                wcache = RequestCache(wconn, cfg.cache)
                client = CrossrefClient(
                    cfg.crossref, wcache, http_client=shared_http
                )

                # DOI path ----------------------------------------------
                if doi and cfg.crossref.enrich_from_doi:
                    if _stop_set(stop_flag):
                        return "stopped"
                    with rate_sem:
                        if _stop_set(stop_flag):
                            return "stopped"
                        # Rate-cap acquire happens INSIDE the
                        # concurrency semaphore: an in-flight-but-
                        # rate-limited worker keeps its slot, so the
                        # semaphore still bounds simultaneous HTTP
                        # sockets even when the bucket is making us
                        # wait.
                        if rate_bucket is not None:
                            rate_bucket.acquire()
                        try:
                            work = client.lookup_doi(
                                doi, bypass_cache=refresh_cache
                            )
                        except Exception as e:  # noqa: BLE001
                            log.warning(
                                "crossref DOI lookup failed for %s: %s",
                                doi,
                                e,
                            )
                            _write_crossref_status(
                                wconn,
                                paper_id=paper_id,
                                doi=doi,
                                status="failed",
                                input_hash=current_hash,
                                note=str(e)[:300],
                            )
                            return "failed"
                    if work is None:
                        _write_crossref_status(
                            wconn,
                            paper_id=paper_id,
                            doi=doi,
                            status="not-found",
                            input_hash=current_hash,
                        )
                        return "not_found"
                    db.upsert_crossref_enrichment(
                        wconn,
                        paper_id=paper_id,
                        doi=work.doi or doi,
                        work_url=work.work_url,
                        member=work.member,
                        publisher=work.publisher,
                        container_title=work.container_title,
                        type_=work.type,
                        published_date=work.published_date,
                        crossref_indexed_at=work.crossref_indexed_at,
                        input_hash=current_hash,
                        status="enriched",
                    )
                    if work.abstract and db.update_paper_abstract(
                        wconn,
                        paper_id=paper_id,
                        abstract=work.abstract,
                        source="crossref",
                    ):
                        _bump("abstracts_applied")
                    return "enriched"

                # Title fallback ----------------------------------------
                if not cfg.crossref.search_by_title_fallback or not title:
                    _write_crossref_status(
                        wconn,
                        paper_id=paper_id,
                        doi=None,
                        status="no-doi",
                        input_hash=current_hash,
                    )
                    return "skipped"

                if _stop_set(stop_flag):
                    return "stopped"
                with rate_sem:
                    if _stop_set(stop_flag):
                        return "stopped"
                    if rate_bucket is not None:
                        rate_bucket.acquire()
                    try:
                        candidates = client.search_by_title(
                            title,
                            year=year,
                            bypass_cache=refresh_cache,
                        )
                    except Exception as e:  # noqa: BLE001
                        log.warning(
                            "crossref title search failed for paper %s: %s",
                            paper_id,
                            e,
                        )
                        _write_crossref_status(
                            wconn,
                            paper_id=paper_id,
                            doi=None,
                            status="failed",
                            input_hash=current_hash,
                            note=str(e)[:300],
                        )
                        return "failed"
                match, reason = pick_unambiguous_match(
                    candidates, query_title=title, query_year=year
                )
                if match is None:
                    status_str = (
                        "ambiguous" if reason == "ambiguous" else "not-found"
                    )
                    _write_crossref_status(
                        wconn,
                        paper_id=paper_id,
                        doi=None,
                        status=status_str,
                        input_hash=current_hash,
                    )
                    return "ambiguous" if reason == "ambiguous" else "not_found"
                db.upsert_crossref_enrichment(
                    wconn,
                    paper_id=paper_id,
                    doi=match.doi,
                    work_url=match.work_url,
                    member=match.member,
                    publisher=match.publisher,
                    container_title=match.container_title,
                    type_=match.type,
                    published_date=match.published_date,
                    crossref_indexed_at=match.crossref_indexed_at,
                    input_hash=current_hash,
                    status="enriched",
                )
                if match.abstract and db.update_paper_abstract(
                    wconn,
                    paper_id=paper_id,
                    abstract=match.abstract,
                    source="crossref",
                ):
                    _bump("abstracts_applied")
                return "enriched"
            finally:
                db.release_enrich_claim(
                    wconn, paper_id=paper_id, token=token
                )
        finally:
            try:
                wconn.close()
            except Exception:
                pass

    try:
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="plp-enrich"
        ) as ex:
            futures = {ex.submit(_worker, pid): pid for pid in tasks}
            try:
                for fut in as_completed(futures):
                    try:
                        status = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.warning("enrich worker crashed: %s", e)
                        _bump("failed")
                        continue
                    _bump(status)
            except KeyboardInterrupt:
                if stop_flag is not None:
                    stop_flag.set()
                for fut in as_completed(futures):
                    try:
                        _bump(fut.result())
                    except Exception:
                        _bump("failed")
    finally:
        shared_http.close()

    return {
        "status": "ok",
        **counters,
        "workers": max_workers,
        "max_inflight": max_inflight,
    }


# ---------------------------------------------------------------------------
# OpenAlex enrichment


def _write_openalex_status(
    wconn: sqlite3.Connection,
    *,
    paper_id: int,
    openalex_id: Optional[str],
    doi: Optional[str],
    status: str,
    input_hash: str,
    note: Optional[str] = None,
) -> None:
    """Helper: write a terminal (no-work) OpenAlex row for a paper."""
    db.upsert_openalex_enrichment(
        wconn,
        paper_id=paper_id,
        openalex_id=openalex_id,
        doi=doi,
        work_url=None,
        venue_name=None,
        publisher=None,
        type_=None,
        year=None,
        input_hash=input_hash,
        status=status,
        note=note,
    )


def _is_openalex_fresh(
    existing: Optional[sqlite3.Row],
    current_hash: str,
    cooldown_cutoff_iso: Optional[str],
) -> bool:
    """Same semantics as ``_is_enrich_fresh`` but reads the
    openalex_enrichment row instead of crossref_enrichment."""
    if existing is None:
        return False
    if existing["input_hash"] != current_hash:
        return False
    if existing["status"] not in ("failed", "not-found"):
        return True
    if cooldown_cutoff_iso is None:
        return False
    last_attempt = existing["enriched_at"]
    if last_attempt and last_attempt > cooldown_cutoff_iso:
        return True
    return False


def _run_enrich_openalex(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    refresh_cache: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Parallel OpenAlex enrichment.

    Shape is identical to ``_run_enrich_crossref``: plan tasks in the
    main thread (skipping papers already processed), then run a
    thread pool of workers that each open their own SQLite connection,
    claim a paper, re-check the hash, hit the OpenAlex REST API, and
    write results (including calling ``db.update_paper_abstract``,
    which will silently no-op if a higher-priority abstract already
    exists on the paper).
    """
    # Local imports so the module stays importable even if lxml or
    # other optional deps fail (openalex source only depends on httpx).
    from plp.sources.openalex import (
        OpenAlexClient,
        enrichment_input_hash as _openalex_input_hash,
        pick_unambiguous_match as _openalex_pick_match,
    )

    if not cfg.openalex.enabled:
        return {"status": "disabled", "enriched": 0, "skipped": 0}

    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    existing_map = db.load_openalex_by_paper_ids(
        conn, [r["id"] for r in rows]
    )

    counters: dict[str, int] = {
        "enriched": 0,
        "skipped": 0,
        "not_found": 0,
        "ambiguous": 0,
        "failed": 0,
        "abstracts_applied": 0,
        "busy": 0,
        "fresh": 0,
        "gone": 0,
        "stopped": 0,
    }
    counters_lock = threading.Lock()

    def _bump(key: str, n: int = 1) -> None:
        with counters_lock:
            counters[key] = counters.get(key, 0) + n

    cooldown_cutoff: Optional[str] = None
    if cfg.openalex.retry_cooldown_seconds and cfg.openalex.retry_cooldown_seconds > 0:
        cooldown_cutoff = (
            datetime.now(timezone.utc)
            - timedelta(seconds=cfg.openalex.retry_cooldown_seconds)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    tasks: list[int] = []
    for row in rows:
        paper_id = int(row["id"])
        doi = row["doi"]
        title = row["title"] or ""
        year = row["year"]
        input_hash = _openalex_input_hash(
            doi=doi,
            title=title,
            year=year,
            fallback_enabled=cfg.openalex.search_by_title_fallback,
        )
        existing = existing_map.get(paper_id)
        if not force and _is_openalex_fresh(existing, input_hash, cooldown_cutoff):
            counters["skipped"] += 1
            continue

        has_doi_path = bool(doi) and cfg.openalex.enrich_from_doi
        has_search_path = cfg.openalex.search_by_title_fallback and bool(title)
        if not has_doi_path and not has_search_path:
            _write_openalex_status(
                conn,
                paper_id=paper_id,
                openalex_id=None,
                doi=None,
                status="no-doi",
                input_hash=input_hash,
            )
            counters["skipped"] += 1
            continue
        tasks.append(paper_id)

    if not tasks:
        return {
            "status": "ok",
            **counters,
            "workers": 0,
            "max_inflight": 0,
        }

    max_workers = max(1, cfg.openalex.max_workers)
    max_inflight = max(1, cfg.openalex.max_inflight_requests)
    rate_sem = threading.Semaphore(max_inflight)
    lease_s = max(30, cfg.openalex.lease_timeout_seconds)
    db_path = _derive_db_path(conn) or cfg.db_path

    rate_bucket: Optional[TokenBucket] = None
    if cfg.openalex.max_rps and cfg.openalex.max_rps > 0:
        rate_bucket = TokenBucket(
            rate_per_sec=cfg.openalex.max_rps,
            burst=cfg.openalex.rps_burst,
        )

    user_agent = "plp/0.1"
    if cfg.openalex.mailto:
        user_agent = f"plp/0.1 (mailto:{cfg.openalex.mailto})"
    shared_http = httpx.Client(
        timeout=cfg.openalex.request_timeout_seconds,
        headers={"User-Agent": user_agent, "Accept": "application/json"},
        follow_redirects=True,
    )

    def _worker(paper_id: int) -> str:
        if _stop_set(stop_flag):
            return "stopped"
        wconn = db.open_worker_connection(db_path)
        token = uuid.uuid4().hex
        try:
            if not db.try_acquire_openalex_claim(
                wconn, paper_id=paper_id, token=token, lease_seconds=lease_s
            ):
                return "busy"
            try:
                row = wconn.execute(
                    "SELECT * FROM papers WHERE id = ?", (paper_id,)
                ).fetchone()
                if row is None:
                    return "gone"
                doi = row["doi"]
                title = row["title"] or ""
                year = row["year"]
                current_hash = _openalex_input_hash(
                    doi=doi,
                    title=title,
                    year=year,
                    fallback_enabled=cfg.openalex.search_by_title_fallback,
                )
                existing_row = db.get_openalex_row(wconn, paper_id)
                if not force and _is_openalex_fresh(
                    existing_row, current_hash, cooldown_cutoff
                ):
                    return "fresh"

                wcache = RequestCache(wconn, cfg.cache)
                client = OpenAlexClient(
                    cfg.openalex, wcache, http_client=shared_http
                )

                # DOI path ----------------------------------------------
                if doi and cfg.openalex.enrich_from_doi:
                    if _stop_set(stop_flag):
                        return "stopped"
                    with rate_sem:
                        if _stop_set(stop_flag):
                            return "stopped"
                        if rate_bucket is not None:
                            rate_bucket.acquire()
                        try:
                            work = client.lookup_doi(
                                doi, bypass_cache=refresh_cache
                            )
                        except Exception as e:  # noqa: BLE001
                            log.warning(
                                "openalex DOI lookup failed for %s: %s",
                                doi,
                                e,
                            )
                            _write_openalex_status(
                                wconn,
                                paper_id=paper_id,
                                openalex_id=None,
                                doi=doi,
                                status="failed",
                                input_hash=current_hash,
                                note=str(e)[:300],
                            )
                            return "failed"
                    if work is None:
                        _write_openalex_status(
                            wconn,
                            paper_id=paper_id,
                            openalex_id=None,
                            doi=doi,
                            status="not-found",
                            input_hash=current_hash,
                        )
                        return "not_found"
                    db.upsert_openalex_enrichment(
                        wconn,
                        paper_id=paper_id,
                        openalex_id=work.openalex_id,
                        doi=work.doi or doi,
                        work_url=work.work_url,
                        venue_name=work.venue_name,
                        publisher=work.publisher,
                        type_=work.type,
                        year=work.year,
                        input_hash=current_hash,
                        status="enriched",
                    )
                    if work.abstract and db.update_paper_abstract(
                        wconn,
                        paper_id=paper_id,
                        abstract=work.abstract,
                        source="openalex",
                    ):
                        _bump("abstracts_applied")
                    return "enriched"

                # Title fallback ----------------------------------------
                if not cfg.openalex.search_by_title_fallback or not title:
                    _write_openalex_status(
                        wconn,
                        paper_id=paper_id,
                        openalex_id=None,
                        doi=None,
                        status="no-doi",
                        input_hash=current_hash,
                    )
                    return "skipped"

                if _stop_set(stop_flag):
                    return "stopped"
                with rate_sem:
                    if _stop_set(stop_flag):
                        return "stopped"
                    if rate_bucket is not None:
                        rate_bucket.acquire()
                    try:
                        candidates = client.search_by_title(
                            title,
                            year=year,
                            bypass_cache=refresh_cache,
                        )
                    except Exception as e:  # noqa: BLE001
                        log.warning(
                            "openalex title search failed for paper %s: %s",
                            paper_id,
                            e,
                        )
                        _write_openalex_status(
                            wconn,
                            paper_id=paper_id,
                            openalex_id=None,
                            doi=None,
                            status="failed",
                            input_hash=current_hash,
                            note=str(e)[:300],
                        )
                        return "failed"
                match, reason = _openalex_pick_match(
                    candidates, query_title=title, query_year=year
                )
                if match is None:
                    status_str = (
                        "ambiguous" if reason == "ambiguous" else "not-found"
                    )
                    _write_openalex_status(
                        wconn,
                        paper_id=paper_id,
                        openalex_id=None,
                        doi=None,
                        status=status_str,
                        input_hash=current_hash,
                    )
                    return "ambiguous" if reason == "ambiguous" else "not_found"
                db.upsert_openalex_enrichment(
                    wconn,
                    paper_id=paper_id,
                    openalex_id=match.openalex_id,
                    doi=match.doi,
                    work_url=match.work_url,
                    venue_name=match.venue_name,
                    publisher=match.publisher,
                    type_=match.type,
                    year=match.year,
                    input_hash=current_hash,
                    status="enriched",
                )
                if match.abstract and db.update_paper_abstract(
                    wconn,
                    paper_id=paper_id,
                    abstract=match.abstract,
                    source="openalex",
                ):
                    _bump("abstracts_applied")
                return "enriched"
            finally:
                db.release_openalex_claim(
                    wconn, paper_id=paper_id, token=token
                )
        finally:
            try:
                wconn.close()
            except Exception:
                pass

    try:
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="plp-openalex"
        ) as ex:
            futures = {ex.submit(_worker, pid): pid for pid in tasks}
            try:
                for fut in as_completed(futures):
                    try:
                        status = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.warning("openalex worker crashed: %s", e)
                        _bump("failed")
                        continue
                    _bump(status)
            except KeyboardInterrupt:
                if stop_flag is not None:
                    stop_flag.set()
                for fut in as_completed(futures):
                    try:
                        _bump(fut.result())
                    except Exception:
                        _bump("failed")
    finally:
        shared_http.close()

    return {
        "status": "ok",
        **counters,
        "workers": max_workers,
        "max_inflight": max_inflight,
    }


# ---------------------------------------------------------------------------
# arXiv title-search enrichment


def _is_arxiv_enrich_fresh(
    existing: Optional[sqlite3.Row],
    current_hash: str,
    cooldown_cutoff_iso: Optional[str],
) -> bool:
    """Same fresh-check semantics as _is_enrich_fresh, for the
    arxiv_enrichment table."""
    if existing is None:
        return False
    if existing["input_hash"] != current_hash:
        return False
    if existing["status"] not in ("failed", "not-found"):
        return True
    if cooldown_cutoff_iso is None:
        return False
    last_attempt = existing["enriched_at"]
    if last_attempt and last_attempt > cooldown_cutoff_iso:
        return True
    return False


def _run_enrich_arxiv_title(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    refresh_cache: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Parallel arXiv title-search enrichment.

    Pulls in abstracts for papers that already exist in the DB (from
    DBLP, typically) by matching their normalized title against
    arXiv's title index. Because arXiv's published politeness policy
    asks for 3 seconds between requests, this enricher defaults to
    ``max_workers: 1, max_inflight_requests: 1, max_rps: 0.3`` —
    much slower than Crossref or OpenAlex, but still worth running
    for the ~20-30% of DBLP-only papers that have an arXiv preprint.

    Skips papers that already have an arXiv id (they were discovered
    via the arxiv fetcher) — in that case the existing abstract is
    already the canonical one.
    """
    from plp.sources.arxiv_enrich import (
        ArxivEnrichClient,
        enrichment_input_hash as _arxiv_input_hash,
        pick_unambiguous_match as _arxiv_pick_match,
    )

    if not cfg.arxiv.enrich.enabled:
        return {"status": "disabled", "enriched": 0, "skipped": 0}

    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    existing_map = db.load_arxiv_enrichment_by_paper_ids(
        conn, [r["id"] for r in rows]
    )

    counters: dict[str, int] = {
        "enriched": 0,
        "skipped": 0,
        "not_found": 0,
        "ambiguous": 0,
        "failed": 0,
        "abstracts_applied": 0,
        "busy": 0,
        "fresh": 0,
        "gone": 0,
        "stopped": 0,
    }
    counters_lock = threading.Lock()

    def _bump(key: str, n: int = 1) -> None:
        with counters_lock:
            counters[key] = counters.get(key, 0) + n

    cooldown_cutoff: Optional[str] = None
    if (
        cfg.arxiv.enrich.retry_cooldown_seconds
        and cfg.arxiv.enrich.retry_cooldown_seconds > 0
    ):
        cooldown_cutoff = (
            datetime.now(timezone.utc)
            - timedelta(seconds=cfg.arxiv.enrich.retry_cooldown_seconds)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    tasks: list[int] = []
    for row in rows:
        paper_id = int(row["id"])
        title = row["title"] or ""
        year = row["year"]
        arxiv_id = row["arxiv_id"]
        # Hash includes the paper's current arxiv_id: if another
        # enricher later fills it in, our stored hash changes and we
        # re-skip on next run.
        input_hash = _arxiv_input_hash(
            title=title, year=year, arxiv_id=arxiv_id
        )
        existing = existing_map.get(paper_id)
        if not force and _is_arxiv_enrich_fresh(
            existing, input_hash, cooldown_cutoff
        ):
            counters["skipped"] += 1
            continue

        # Skip papers that already have an arxiv id — their abstract
        # is either already canonical (from the discovery fetcher) or
        # they need a different fix. No point in a title search.
        if arxiv_id:
            db.upsert_arxiv_enrichment(
                conn,
                paper_id=paper_id,
                arxiv_id=arxiv_id,
                published_date=None,
                pdf_url=None,
                input_hash=input_hash,
                status="enriched",  # already have one, terminal
                note="already has arxiv_id",
            )
            counters["skipped"] += 1
            continue

        # Skip papers that already have a high-priority abstract.
        # arXiv enrichment is slow (3s/req) so we only want to burn
        # the time on papers that will actually benefit. If the
        # paper already has an arxiv-sourced abstract, there's
        # nothing to do; if it has a crossref/openalex abstract,
        # an arxiv abstract would replace it (arxiv > both) — but
        # we still need to confirm the arxiv preprint exists via
        # the title search, so we fall through.
        if not title.strip():
            counters["skipped"] += 1
            continue

        tasks.append(paper_id)

    if not tasks:
        return {
            "status": "ok",
            **counters,
            "workers": 0,
            "max_inflight": 0,
        }

    max_workers = max(1, cfg.arxiv.enrich.max_workers)
    max_inflight = max(1, cfg.arxiv.enrich.max_inflight_requests)
    rate_sem = threading.Semaphore(max_inflight)
    lease_s = max(30, cfg.arxiv.enrich.lease_timeout_seconds)
    db_path = _derive_db_path(conn) or cfg.db_path

    rate_bucket: Optional[TokenBucket] = None
    if cfg.arxiv.enrich.max_rps and cfg.arxiv.enrich.max_rps > 0:
        rate_bucket = TokenBucket(
            rate_per_sec=cfg.arxiv.enrich.max_rps,
            burst=cfg.arxiv.enrich.rps_burst,
        )

    shared_http = httpx.Client(
        timeout=cfg.arxiv.enrich.request_timeout_seconds,
        headers={"User-Agent": "plp/0.1"},
        follow_redirects=True,
    )

    def _worker(paper_id: int) -> str:
        if _stop_set(stop_flag):
            return "stopped"
        wconn = db.open_worker_connection(db_path)
        token = uuid.uuid4().hex
        try:
            if not db.try_acquire_arxiv_enrich_claim(
                wconn, paper_id=paper_id, token=token, lease_seconds=lease_s
            ):
                return "busy"
            try:
                row = wconn.execute(
                    "SELECT * FROM papers WHERE id = ?", (paper_id,)
                ).fetchone()
                if row is None:
                    return "gone"
                title = row["title"] or ""
                year = row["year"]
                arxiv_id = row["arxiv_id"]
                current_hash = _arxiv_input_hash(
                    title=title, year=year, arxiv_id=arxiv_id
                )
                existing_row = db.get_arxiv_enrichment_row(wconn, paper_id)
                if not force and _is_arxiv_enrich_fresh(
                    existing_row, current_hash, cooldown_cutoff
                ):
                    return "fresh"

                wcache = RequestCache(wconn, cfg.cache)
                client = ArxivEnrichClient(
                    cfg.arxiv.enrich, wcache, http_client=shared_http
                )

                if _stop_set(stop_flag):
                    return "stopped"
                with rate_sem:
                    if _stop_set(stop_flag):
                        return "stopped"
                    if rate_bucket is not None:
                        rate_bucket.acquire()
                    try:
                        candidates = client.search_by_title(
                            title,
                            year=year,
                            bypass_cache=refresh_cache,
                        )
                    except Exception as e:  # noqa: BLE001
                        log.warning(
                            "arxiv title search failed for paper %s: %s",
                            paper_id,
                            e,
                        )
                        db.upsert_arxiv_enrichment(
                            wconn,
                            paper_id=paper_id,
                            arxiv_id=None,
                            published_date=None,
                            pdf_url=None,
                            input_hash=current_hash,
                            status="failed",
                            note=str(e)[:300],
                        )
                        return "failed"
                match, reason = _arxiv_pick_match(
                    candidates, query_title=title, query_year=year
                )
                if match is None:
                    status_str = (
                        "ambiguous" if reason == "ambiguous" else "not-found"
                    )
                    db.upsert_arxiv_enrichment(
                        wconn,
                        paper_id=paper_id,
                        arxiv_id=None,
                        published_date=None,
                        pdf_url=None,
                        input_hash=current_hash,
                        status=status_str,
                    )
                    return "ambiguous" if reason == "ambiguous" else "not_found"
                db.upsert_arxiv_enrichment(
                    wconn,
                    paper_id=paper_id,
                    arxiv_id=match.arxiv_id,
                    published_date=match.published,
                    pdf_url=match.pdf_url,
                    input_hash=current_hash,
                    status="enriched",
                )
                # Also fill in the paper's arxiv_id if it was empty.
                if match.arxiv_id and not arxiv_id:
                    try:
                        wconn.execute(
                            "UPDATE papers SET arxiv_id = ? "
                            "WHERE id = ? AND (arxiv_id IS NULL OR arxiv_id = '')",
                            (match.arxiv_id, paper_id),
                        )
                    except sqlite3.Error:
                        pass  # UNIQUE conflict if another row has same id
                if match.abstract and db.update_paper_abstract(
                    wconn,
                    paper_id=paper_id,
                    abstract=match.abstract,
                    source="arxiv",
                ):
                    _bump("abstracts_applied")
                return "enriched"
            finally:
                db.release_arxiv_enrich_claim(
                    wconn, paper_id=paper_id, token=token
                )
        finally:
            try:
                wconn.close()
            except Exception:
                pass

    try:
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="plp-arxiv-enrich"
        ) as ex:
            futures = {ex.submit(_worker, pid): pid for pid in tasks}
            try:
                for fut in as_completed(futures):
                    try:
                        status = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.warning("arxiv enrich worker crashed: %s", e)
                        _bump("failed")
                        continue
                    _bump(status)
            except KeyboardInterrupt:
                if stop_flag is not None:
                    stop_flag.set()
                for fut in as_completed(futures):
                    try:
                        _bump(fut.result())
                    except Exception:
                        _bump("failed")
    finally:
        shared_http.close()

    return {
        "status": "ok",
        **counters,
        "workers": max_workers,
        "max_inflight": max_inflight,
    }


# ---------------------------------------------------------------------------
# top-level enrich dispatcher

VALID_ENRICH_SOURCES = ("crossref", "openalex", "arxiv")


def run_enrich(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    sources: Optional[list[str]] = None,
    force: bool = False,
    refresh_cache: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Run every enabled enrichment source in sequence.

    The classifier is indifferent to where an abstract came from: it
    reads ``papers.abstract`` via ``paper_inputs_from_row`` and hashes
    it alongside title/venue/year. Each enricher writes its abstract
    via ``db.update_paper_abstract``, which:

    1. honors the ``ABSTRACT_PRIORITY`` merge rule so a high-priority
       source is never overwritten by a low-priority one, and
    2. clears ``classification_input_hash`` whenever it actually
       changes the abstract, triggering reclassification on the next
       ``plp classify`` run.

    So OpenAlex or arXiv title-search enrichment "just works" with
    the classifier without any special-casing.

    ``sources`` defaults to all three enabled enrichers. Pass a list
    like ``["openalex"]`` to run only a subset.
    """
    selected = [s.lower() for s in (sources or VALID_ENRICH_SOURCES)]
    for s in selected:
        if s not in VALID_ENRICH_SOURCES:
            raise ValueError(
                f"unknown enrich source: {s!r} (expected one of {VALID_ENRICH_SOURCES})"
            )

    results: dict[str, Any] = {}
    if "crossref" in selected:
        results["crossref"] = _run_enrich_crossref(
            conn,
            cfg,
            force=force,
            refresh_cache=refresh_cache,
            stop_flag=stop_flag,
        )
        if _stop_set(stop_flag):
            return results
    if "openalex" in selected:
        results["openalex"] = _run_enrich_openalex(
            conn,
            cfg,
            force=force,
            refresh_cache=refresh_cache,
            stop_flag=stop_flag,
        )
        if _stop_set(stop_flag):
            return results
    if "arxiv" in selected:
        results["arxiv"] = _run_enrich_arxiv_title(
            conn,
            cfg,
            force=force,
            refresh_cache=refresh_cache,
            stop_flag=stop_flag,
        )
    return results


# ---------------------------------------------------------------------------
# ACM indexing


def run_acm_index(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    if not cfg.acm.enabled:
        return {"status": "disabled"}
    stats = acm_module.index_all(conn, cfg.acm, force=force, stop_flag=stop_flag)
    return {
        "status": "ok",
        "indexed": stats.indexed,
        "ambiguous": stats.ambiguous,
        "no_link": stats.no_link,
        "skipped": stats.skipped,
        "failed": stats.failed,
    }


# ---------------------------------------------------------------------------
# export


def _default_output_paths(
    cfg: Config, view: str, output_override: Optional[str]
) -> tuple[Path, Path]:
    """Decide where the Markdown + JSON files land.

    Priority:
    1. ``--output`` (with stems for .md/.json).
    2. If ``view != "topics"`` or the config hasn't been customised:
       ``out/<view>.md`` / ``out/<view>.json``.
    3. The paths from ``cfg.output``.
    """
    if output_override:
        target = Path(output_override)
        if target.suffix:
            md_path = target.with_suffix(".md")
            js_path = target.with_suffix(".json")
        else:
            md_path = target.with_suffix(".md")
            js_path = target.with_suffix(".json")
        return md_path, js_path
    if view != "topics":
        return Path("out") / f"{view}.md", Path("out") / f"{view}.json"
    return Path(cfg.output.markdown_path), Path(cfg.output.json_path)


def run_export(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    view: str = "topics",
    filters: Optional[ViewFilters] = None,
    output: Optional[str] = None,
    formats: Optional[list[str]] = None,
    include_abstract: bool = False,
) -> dict[str, Any]:
    filters = filters or ViewFilters()
    result = run_view(conn, cfg, view=view, filters=filters)
    md_path, js_path = _default_output_paths(cfg, view, output)
    formats = formats or ["markdown", "json"]
    written: dict[str, str] = {}
    if "markdown" in formats:
        written["markdown_path"] = str(
            write_markdown(result, md_path, include_abstract=include_abstract)
        )
    if "json" in formats:
        written["json_path"] = str(
            write_json(result, js_path, include_abstract=include_abstract)
        )
    return {
        "view": view,
        "papers": sum(len(g) for _, g in result.groups),
        "groups": len(result.groups),
        "include_abstract": include_abstract,
        **written,
    }
