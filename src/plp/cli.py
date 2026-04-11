"""Typer-based CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from plp import db, ui
from plp.cache import RequestCache
from plp.config import Config, load_config, write_example_config
from plp.pipeline import (
    VALID_ENRICH_SOURCES,
    StopFlag,
    install_sigint_handler,
    run_acm_index,
    run_classify,
    run_enrich,
    run_export,
    run_fetch,
)
from plp.views import VALID_GROUP_BY, VALID_VIEWS, ViewFilters, run_view


app = typer.Typer(
    add_completion=False,
    help="Fetch, classify, and export Programming Languages research papers.",
)

# Module-level flag: set by the root callback, read by commands to pick
# between colored pretty-print and raw JSON output.
_JSON_OUT = False


def _emit(payload, pretty_fn) -> None:
    """Emit ``payload`` either as colored output or as raw JSON."""
    if _JSON_OUT:
        ui.as_json(payload)
    else:
        pretty_fn(payload)


def _load_config(path: Path) -> Config:
    try:
        return load_config(path)
    except FileNotFoundError as e:
        ui.error(str(e))
        raise typer.Exit(code=2)
    except Exception as e:  # noqa: BLE001
        ui.error(f"failed to load config: {e}")
        raise typer.Exit(code=2)


def _make_filters(
    *,
    source: Optional[list[str]],
    venue: Optional[list[str]],
    year: Optional[int],
    year_min: Optional[int],
    year_max: Optional[int],
    topic: Optional[list[str]],
    since: Optional[str],
    limit: Optional[int],
    classified: Optional[bool],
    group_by: Optional[str],
) -> ViewFilters:
    if group_by and group_by not in VALID_GROUP_BY:
        raise typer.BadParameter(
            f"--group-by must be one of {VALID_GROUP_BY}"
        )
    return ViewFilters(
        source=list(source) if source else None,
        venue=list(venue) if venue else None,
        year=year,
        year_min=year_min,
        year_max=year_max,
        topic=list(topic) if topic else None,
        since=since,
        limit=limit,
        classified=classified,
        group_by=group_by,
    )


@app.callback()
def main(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logs."),
    json_out: bool = typer.Option(
        False,
        "--json",
        "-j",
        help="Emit raw JSON instead of pretty-printed colored output.",
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Force plain (non-colored) output. Also honored via NO_COLOR env var.",
    ),
) -> None:
    """plp — Programming Languages paper pipeline."""
    global _JSON_OUT
    _JSON_OUT = json_out
    if no_color:
        # Click reads this on import; setting it here still disables
        # subsequent styling calls because typer.secho checks the env
        # var at call time via click.
        import os

        os.environ["NO_COLOR"] = "1"
    ui.configure_logging(verbose)


@app.command("init-config")
def init_config_cmd(
    path: Path = typer.Option(
        Path("config.yaml"), "--path", "-p", help="Where to write the example config."
    ),
) -> None:
    """Write an example config file to ``path``."""
    try:
        written = write_example_config(path)
    except FileExistsError as e:
        ui.warn(str(e))
        raise typer.Exit(code=1)
    if _JSON_OUT:
        ui.as_json({"wrote": str(written)})
    else:
        ui.render_init_config(written)


@app.command()
def fetch(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    source: Optional[list[str]] = typer.Option(
        None, "--source", help="Limit to named source(s); may be given multiple times."
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        "--no-cache",
        help="Bypass the request cache for this run.",
    ),
    force_download: bool = typer.Option(
        False,
        "--force-download",
        help="(dblp dump mode) Re-download dblp.xml.gz even if the local copy is fresh.",
    ),
    reindex_dblp: bool = typer.Option(
        False,
        "--reindex-dblp",
        help="(dblp dump mode) Re-parse the cached dump even if the ingestion hash matches.",
    ),
) -> None:
    """Incrementally fetch papers from enabled sources into SQLite."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    stop_flag = StopFlag()
    install_sigint_handler(stop_flag)
    try:
        results = run_fetch(
            conn,
            cfg,
            sources=list(source) if source else None,
            refresh=refresh,
            force_download=force_download,
            reindex_dblp=reindex_dblp,
            stop_flag=stop_flag,
        )
    finally:
        conn.close()
    _emit(results, ui.render_fetch)


@app.command()
def enrich(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    source: Optional[list[str]] = typer.Option(
        None,
        "--source",
        help=(
            "Limit to named enricher(s). Allowed: "
            f"{', '.join(VALID_ENRICH_SOURCES)}. "
            "May be given multiple times. Default: every enabled enricher."
        ),
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-enrich every paper regardless of stored hash."
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        "--no-cache",
        help="Bypass the enrichment source's request cache for this run.",
    ),
) -> None:
    """Enrich papers with DOI metadata from Crossref / OpenAlex / arXiv title-search."""
    if source:
        bad = [s for s in source if s not in VALID_ENRICH_SOURCES]
        if bad:
            raise typer.BadParameter(
                f"--source must be one of {VALID_ENRICH_SOURCES}, got {bad}"
            )
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    stop_flag = StopFlag()
    install_sigint_handler(stop_flag)
    try:
        results = run_enrich(
            conn,
            cfg,
            sources=list(source) if source else None,
            force=force,
            refresh_cache=refresh,
            stop_flag=stop_flag,
        )
    finally:
        conn.close()
    _emit(results, ui.render_enrich)


@app.command("acm-index")
def acm_index_cmd(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    force: bool = typer.Option(
        False, "--force", help="Re-index every paper regardless of stored hash."
    ),
) -> None:
    """Index ACM-related papers using DBLP + Crossref metadata."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    stop_flag = StopFlag()
    install_sigint_handler(stop_flag)
    try:
        results = run_acm_index(conn, cfg, force=force, stop_flag=stop_flag)
    finally:
        conn.close()
    _emit(results, ui.render_acm)


@app.command()
def classify(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    force: bool = typer.Option(
        False,
        "--force",
        "--refresh",
        help="Reclassify every paper even if its stored input hash matches.",
    ),
) -> None:
    """Classify papers whose classification is missing or stale."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    stop_flag = StopFlag()
    install_sigint_handler(stop_flag)
    try:
        results = run_classify(conn, cfg, force=force, stop_flag=stop_flag)
    finally:
        conn.close()
    _emit(results, ui.render_classify)


@app.command()
def export(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    view: str = typer.Option(
        "topics",
        "--view",
        help=f"Which view mode to render: {', '.join(VALID_VIEWS)}.",
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output path stem (extensions .md/.json will be added).",
    ),
    format: Optional[list[str]] = typer.Option(
        None,
        "--format",
        help="Restrict formats: markdown, json. May be given multiple times.",
    ),
    source: Optional[list[str]] = typer.Option(None, "--source"),
    venue: Optional[list[str]] = typer.Option(None, "--venue"),
    year: Optional[int] = typer.Option(None, "--year"),
    year_min: Optional[int] = typer.Option(None, "--year-min"),
    year_max: Optional[int] = typer.Option(None, "--year-max"),
    topic: Optional[list[str]] = typer.Option(None, "--topic"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO date, e.g. 2026-01-01."),
    limit: Optional[int] = typer.Option(None, "--limit"),
    classified: Optional[bool] = typer.Option(
        None,
        "--classified/--unclassified",
        help="Restrict to classified or unclassified papers.",
    ),
    group_by: Optional[str] = typer.Option(
        None, "--group-by", help=f"One of {', '.join(VALID_GROUP_BY)}."
    ),
    include_abstract: bool = typer.Option(
        False,
        "--abstract/--no-abstract",
        "-a",
        help=(
            "Include paper abstracts in the output (off by default). "
            "Abstract reuse terms vary by publisher — see README."
        ),
    ),
) -> None:
    """Export the database to Markdown and JSON."""
    if view not in VALID_VIEWS:
        raise typer.BadParameter(
            f"--view must be one of {VALID_VIEWS}"
        )
    cfg = _load_config(config)
    filters = _make_filters(
        source=source,
        venue=venue,
        year=year,
        year_min=year_min,
        year_max=year_max,
        topic=topic,
        since=since,
        limit=limit,
        classified=classified,
        group_by=group_by,
    )
    conn = db.connect(cfg.db_path)
    try:
        results = run_export(
            conn,
            cfg,
            view=view,
            filters=filters,
            output=output,
            formats=list(format) if format else None,
            include_abstract=include_abstract,
        )
    finally:
        conn.close()
    _emit(results, ui.render_export)


@app.command()
def run(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    refresh: bool = typer.Option(False, "--refresh", "--no-cache"),
    force_classify: bool = typer.Option(False, "--force-classify"),
    skip_enrich: bool = typer.Option(
        False, "--skip-enrich", help="Skip the Crossref enrichment step."
    ),
    skip_acm: bool = typer.Option(
        False, "--skip-acm", help="Skip ACM indexing."
    ),
    skip_classify: bool = typer.Option(
        False, "--skip-classify", help="Skip classification."
    ),
    view: str = typer.Option(
        "topics",
        "--view",
        help=f"Which view to export: {', '.join(VALID_VIEWS)}.",
    ),
) -> None:
    """Run fetch -> enrich -> acm-index -> classify -> export in sequence."""
    if view not in VALID_VIEWS:
        raise typer.BadParameter(f"--view must be one of {VALID_VIEWS}")
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    stop_flag = StopFlag()
    install_sigint_handler(stop_flag)
    out: dict[str, object] = {}
    interrupted = False
    try:
        out["fetch"] = run_fetch(conn, cfg, refresh=refresh, stop_flag=stop_flag)
        if stop_flag.is_set():
            interrupted = True
        if not interrupted and not skip_enrich:
            out["enrich"] = run_enrich(
                conn, cfg, refresh_cache=refresh, stop_flag=stop_flag
            )
            if stop_flag.is_set():
                interrupted = True
        if not interrupted and not skip_acm:
            out["acm_index"] = run_acm_index(conn, cfg, stop_flag=stop_flag)
            if stop_flag.is_set():
                interrupted = True
        if not interrupted and not skip_classify:
            out["classify"] = run_classify(
                conn, cfg, force=force_classify, stop_flag=stop_flag
            )
        if not interrupted:
            out["export"] = run_export(conn, cfg, view=view)
    finally:
        conn.close()
    if interrupted and not _JSON_OUT:
        ui.warn("interrupted — partial results below")
    _emit(out, ui.render_run)


@app.command()
def stats(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    view: Optional[str] = typer.Option(
        None, "--view", help="Scope stats to a view mode."
    ),
    source: Optional[list[str]] = typer.Option(None, "--source"),
    venue: Optional[list[str]] = typer.Option(None, "--venue"),
    year: Optional[int] = typer.Option(None, "--year"),
    year_min: Optional[int] = typer.Option(None, "--year-min"),
    year_max: Optional[int] = typer.Option(None, "--year-max"),
    topic: Optional[list[str]] = typer.Option(None, "--topic"),
    since: Optional[str] = typer.Option(None, "--since"),
    limit: Optional[int] = typer.Option(None, "--limit"),
    classified: Optional[bool] = typer.Option(
        None, "--classified/--unclassified"
    ),
    group_by: Optional[str] = typer.Option(None, "--group-by"),
) -> None:
    """Show database/source/cache/classification status."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    try:
        if view:
            if view not in VALID_VIEWS:
                raise typer.BadParameter(f"--view must be one of {VALID_VIEWS}")
            filters = _make_filters(
                source=source,
                venue=venue,
                year=year,
                year_min=year_min,
                year_max=year_max,
                topic=topic,
                since=since,
                limit=limit,
                classified=classified,
                group_by=group_by,
            )
            result = run_view(conn, cfg, view=view, filters=filters)
            paper_ids = [r["id"] for r in result.rows]
            s = db.stats(conn, paper_ids=paper_ids)
            s["view"] = view
        else:
            s = db.stats(conn)
        source_state_rows = conn.execute(
            "SELECT source, query_key, last_fetch_at, last_error FROM source_state ORDER BY source, query_key"
        ).fetchall()
        runs = conn.execute(
            "SELECT source, started_at, finished_at, status, inserted, updated, skipped, failed FROM fetch_runs ORDER BY id DESC LIMIT 5"
        ).fetchall()
        dblp_dump = db.dblp_dump_status(conn)
    finally:
        conn.close()
    payload = {
        "db_path": cfg.db_path,
        "papers": s,
        "sources": [dict(r) for r in source_state_rows],
        "recent_runs": [dict(r) for r in runs],
        "dblp_dump": dblp_dump,
    }
    _emit(payload, ui.render_stats)


@app.command("cache-stats")
def cache_stats_cmd(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """Show request cache statistics."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    try:
        rc = RequestCache(conn, cfg.cache)
        s = rc.stats()
    finally:
        conn.close()
    _emit(s, ui.render_cache_stats)


@app.command("cache-clear")
def cache_clear_cmd(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    source: Optional[str] = typer.Option(
        None, "--source", help="Only clear entries for this source (e.g. arxiv, dblp, crossref)."
    ),
) -> None:
    """Clear the request cache (all, or for one source)."""
    cfg = _load_config(config)
    conn = db.connect(cfg.db_path)
    try:
        rc = RequestCache(conn, cfg.cache)
        deleted = rc.clear(source)
    finally:
        conn.close()
    _emit({"deleted": deleted, "source": source}, ui.render_cache_clear)


if __name__ == "__main__":
    app()
