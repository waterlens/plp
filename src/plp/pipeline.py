"""Top-level orchestration for fetch/classify/export.

Keeping the logic here (instead of in ``cli.py``) keeps the CLI
thin and makes it easy to reuse the pipeline from tests or scripts.
"""

from __future__ import annotations

import logging
import signal
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from plp import acm as acm_module
from plp import db
from plp.cache import RequestCache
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


def run_classify(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Classify every paper whose stored hash doesn't match the current one."""
    if not cfg.classifier.enabled:
        return {"classified": 0, "failed": 0, "skipped": 0, "note": "disabled"}

    api_key = cfg.classifier_api_key()
    tax_hash = taxonomy_hash(cfg.taxonomy)
    prompt_version = cfg.classifier.prompt_version
    model = cfg.classifier.model

    def _current_hash(row: sqlite3.Row) -> str:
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
    if not pending_rows:
        return {"classified": 0, "failed": 0, "skipped": 0, "pending": 0}

    if not api_key:
        log.error(
            "classifier enabled but no API key available (env var %s not set)",
            cfg.classifier.api_key_env,
        )
        return {
            "classified": 0,
            "failed": 0,
            "skipped": len(pending_rows),
            "error": "missing API key",
        }

    classified = 0
    failed = 0
    with Classifier(cfg.classifier, taxonomy=cfg.taxonomy, api_key=api_key) as clf:
        for row in pending_rows:
            if stop_flag is not None and stop_flag.is_set():
                log.warning("classification interrupted after %d paper(s)", classified)
                break
            inputs = paper_inputs_from_row(row)
            input_hash = compute_input_hash(
                inputs=inputs,
                prompt_version=prompt_version,
                model=model,
                taxonomy_hash_value=tax_hash,
            )
            try:
                result, err = clf.classify(inputs)
            except Exception as e:  # noqa: BLE001
                log.warning("classifier error for paper id=%s: %s", row["id"], e)
                db.record_classification_failure(
                    conn, paper_id=row["id"], error=str(e)
                )
                failed += 1
                continue
            if result is None:
                log.warning(
                    "invalid classifier output for paper id=%s: %s", row["id"], err
                )
                db.record_classification_failure(
                    conn, paper_id=row["id"], error=err or "invalid output"
                )
                failed += 1
                continue
            db.update_classification(
                conn,
                paper_id=row["id"],
                classification=result,
                input_hash=input_hash,
                prompt_version=prompt_version,
                model=model,
                taxonomy_hash=tax_hash,
            )
            classified += 1

    return {
        "classified": classified,
        "failed": failed,
        "skipped": 0,
        "pending": len(pending_rows),
    }


# ---------------------------------------------------------------------------
# crossref enrichment


def run_enrich(
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    force: bool = False,
    refresh_cache: bool = False,
    stop_flag: Optional[StopFlag] = None,
) -> dict[str, Any]:
    """Run Crossref enrichment for every paper that needs it.

    Papers with a stable DOI are looked up through ``/works/{doi}``.
    Papers without a DOI are (optionally) tried through
    ``/works?query.bibliographic=...``. In both cases we persist a
    status row so the next run can skip or retry as appropriate.
    """
    if not cfg.crossref.enabled:
        return {"status": "disabled", "enriched": 0, "skipped": 0}

    cache = RequestCache(conn, cfg.cache)
    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    existing_map = db.load_crossref_by_paper_ids(conn, [r["id"] for r in rows])

    enriched = 0
    skipped = 0
    not_found = 0
    ambiguous = 0
    failed = 0
    abstracts_applied = 0

    def _should_stop() -> bool:
        if stop_flag is None:
            return False
        is_set = getattr(stop_flag, "is_set", None)
        return bool(is_set and is_set())

    with CrossrefClient(cfg.crossref, cache) as client:
        for row in rows:
            if _should_stop():
                log.warning("crossref enrichment interrupted")
                break
            doi = row["doi"]
            title = row["title"] or ""
            year = row["year"]
            input_hash = enrichment_input_hash(
                doi=doi,
                title=title,
                year=year,
                fallback_enabled=cfg.crossref.search_by_title_fallback,
            )
            existing = existing_map.get(row["id"])
            if not force and existing is not None and existing["input_hash"] == input_hash:
                skipped += 1
                continue

            # DOI path -------------------------------------------------------
            if doi and cfg.crossref.enrich_from_doi:
                try:
                    work = client.lookup_doi(doi, bypass_cache=refresh_cache)
                except Exception as e:  # noqa: BLE001
                    log.warning("crossref DOI lookup failed for %s: %s", doi, e)
                    failed += 1
                    db.upsert_crossref_enrichment(
                        conn,
                        paper_id=row["id"],
                        doi=doi,
                        work_url=None,
                        member=None,
                        publisher=None,
                        container_title=None,
                        type_=None,
                        published_date=None,
                        crossref_indexed_at=None,
                        input_hash=input_hash,
                        status="failed",
                        note=str(e)[:300],
                    )
                    continue
                if work is None:
                    not_found += 1
                    db.upsert_crossref_enrichment(
                        conn,
                        paper_id=row["id"],
                        doi=doi,
                        work_url=None,
                        member=None,
                        publisher=None,
                        container_title=None,
                        type_=None,
                        published_date=None,
                        crossref_indexed_at=None,
                        input_hash=input_hash,
                        status="not-found",
                    )
                    continue
                enriched += 1
                db.upsert_crossref_enrichment(
                    conn,
                    paper_id=row["id"],
                    doi=work.doi or doi,
                    work_url=work.work_url,
                    member=work.member,
                    publisher=work.publisher,
                    container_title=work.container_title,
                    type_=work.type,
                    published_date=work.published_date,
                    crossref_indexed_at=work.crossref_indexed_at,
                    input_hash=input_hash,
                    status="enriched",
                )
                # Apply the abstract onto the paper row, honoring the
                # priority rules (never overwrites an arXiv abstract).
                # We deliberately do NOT log the abstract body — reuse
                # terms vary by publisher and we want to keep debug
                # logs safe.
                if work.abstract and db.update_paper_abstract(
                    conn,
                    paper_id=row["id"],
                    abstract=work.abstract,
                    source="crossref",
                ):
                    abstracts_applied += 1
                continue

            # Title fallback -------------------------------------------------
            if not cfg.crossref.search_by_title_fallback or not title:
                db.upsert_crossref_enrichment(
                    conn,
                    paper_id=row["id"],
                    doi=None,
                    work_url=None,
                    member=None,
                    publisher=None,
                    container_title=None,
                    type_=None,
                    published_date=None,
                    crossref_indexed_at=None,
                    input_hash=input_hash,
                    status="no-doi",
                )
                skipped += 1
                continue

            try:
                candidates = client.search_by_title(
                    title, year=year, bypass_cache=refresh_cache
                )
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "crossref title search failed for paper %s: %s",
                    row["id"],
                    e,
                )
                failed += 1
                db.upsert_crossref_enrichment(
                    conn,
                    paper_id=row["id"],
                    doi=None,
                    work_url=None,
                    member=None,
                    publisher=None,
                    container_title=None,
                    type_=None,
                    published_date=None,
                    crossref_indexed_at=None,
                    input_hash=input_hash,
                    status="failed",
                    note=str(e)[:300],
                )
                continue
            match, reason = pick_unambiguous_match(
                candidates, query_title=title, query_year=year
            )
            if match is None:
                if reason == "ambiguous":
                    ambiguous += 1
                    status = "ambiguous"
                else:
                    not_found += 1
                    status = "not-found"
                db.upsert_crossref_enrichment(
                    conn,
                    paper_id=row["id"],
                    doi=None,
                    work_url=None,
                    member=None,
                    publisher=None,
                    container_title=None,
                    type_=None,
                    published_date=None,
                    crossref_indexed_at=None,
                    input_hash=input_hash,
                    status=status,
                )
                continue
            enriched += 1
            db.upsert_crossref_enrichment(
                conn,
                paper_id=row["id"],
                doi=match.doi,
                work_url=match.work_url,
                member=match.member,
                publisher=match.publisher,
                container_title=match.container_title,
                type_=match.type,
                published_date=match.published_date,
                crossref_indexed_at=match.crossref_indexed_at,
                input_hash=input_hash,
                status="enriched",
            )
            if match.abstract and db.update_paper_abstract(
                conn,
                paper_id=row["id"],
                abstract=match.abstract,
                source="crossref",
            ):
                abstracts_applied += 1

    return {
        "status": "ok",
        "enriched": enriched,
        "skipped": skipped,
        "not_found": not_found,
        "ambiguous": ambiguous,
        "failed": failed,
        "abstracts_applied": abstracts_applied,
    }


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
