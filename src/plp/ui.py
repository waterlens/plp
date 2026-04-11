"""Terminal UI helpers.

Thin wrappers on top of ``typer.secho`` that produce colored, aligned
output for each CLI command. All helpers honor Click/Typer's TTY
detection and the ``NO_COLOR`` environment variable, so output
gracefully degrades to plain text when piped or redirected.

Every CLI command still keeps its pipeline function producing a plain
``dict`` so scripting with ``--json`` stays trivial; the renderers
here only shape how that dict is displayed.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Iterable, Optional

import typer


# ---------------------------------------------------------------------------
# color palette


C_OK = typer.colors.GREEN
C_WARN = typer.colors.YELLOW
C_ERR = typer.colors.RED
C_INFO = typer.colors.CYAN
C_ACCENT = typer.colors.MAGENTA
C_MUTED = typer.colors.BRIGHT_BLACK
C_HEADING = typer.colors.BRIGHT_WHITE

SOURCE_COLORS: dict[str, str] = {
    "arxiv": typer.colors.CYAN,
    "dblp": typer.colors.MAGENTA,
    "crossref": typer.colors.BLUE,
    "openalex": typer.colors.BRIGHT_BLUE,
    "acm": typer.colors.GREEN,
}

CHECK = "✓"
WARN = "!"
CROSS = "✗"
BULLET = "·"


# ---------------------------------------------------------------------------
# primitives


def _echo(
    message: str,
    *,
    fg: Optional[str] = None,
    bold: bool = False,
    dim: bool = False,
    err: bool = False,
    nl: bool = True,
) -> None:
    typer.secho(message, fg=fg, bold=bold, dim=dim, err=err, nl=nl)


def success(message: str) -> None:
    _echo(f"{CHECK} {message}", fg=C_OK, bold=True)


def warn(message: str) -> None:
    _echo(f"{WARN} {message}", fg=C_WARN, bold=True, err=True)


def error(message: str) -> None:
    _echo(f"{CROSS} {message}", fg=C_ERR, bold=True, err=True)


def info(message: str) -> None:
    _echo(message, fg=C_INFO)


def muted(message: str) -> None:
    _echo(message, dim=True)


def heading(message: str) -> None:
    _echo("")
    _echo(message, fg=C_HEADING, bold=True)


def kv(key: str, value: Any, *, value_color: Optional[str] = None, indent: int = 2) -> None:
    """Print a padded ``key: value`` line.

    The caller is expected to pass aligned keys (e.g. by pre-padding);
    ``kv_block`` handles alignment automatically.
    """
    pad = " " * indent
    typer.secho(f"{pad}{key}", fg=C_MUTED, nl=False)
    typer.secho(": ", fg=C_MUTED, nl=False)
    typer.secho(str(value), fg=value_color)


def kv_block(pairs: Iterable[tuple[str, Any, Optional[str]]], *, indent: int = 2) -> None:
    """Render ``(key, value, color)`` tuples with aligned keys."""
    items = list(pairs)
    if not items:
        return
    width = max(len(k) for k, _, _ in items)
    pad = " " * indent
    for key, value, color in items:
        typer.secho(f"{pad}{key.ljust(width)}", fg=C_MUTED, nl=False)
        typer.secho("  ", nl=False)
        typer.secho(str(value), fg=color)


def source_color(source: str) -> Optional[str]:
    return SOURCE_COLORS.get(source.lower())


# ---------------------------------------------------------------------------
# logging


class _ColorFormatter(logging.Formatter):
    LEVEL_COLORS = {
        logging.DEBUG: C_MUTED,
        logging.INFO: C_INFO,
        logging.WARNING: C_WARN,
        logging.ERROR: C_ERR,
        logging.CRITICAL: C_ERR,
    }

    def __init__(self, use_color: bool) -> None:
        super().__init__("%(asctime)s %(levelname)-5s %(name)s %(message)s")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        if not self.use_color:
            return base
        color = self.LEVEL_COLORS.get(record.levelno)
        if not color:
            return base
        return typer.style(base, fg=color)


def configure_logging(verbose: bool) -> None:
    """Install a simple, color-aware logging handler on stderr."""
    level = logging.DEBUG if verbose else logging.INFO
    use_color = sys.stderr.isatty()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_ColorFormatter(use_color=use_color))
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level)


# ---------------------------------------------------------------------------
# JSON fallback


def as_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


# ---------------------------------------------------------------------------
# per-command renderers


def _fmt_int(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def _stats_block(stats: dict[str, Any], *, source_name: str) -> None:
    inserted = stats.get("inserted", 0)
    updated = stats.get("updated", 0)
    skipped = stats.get("skipped", 0)
    failed = stats.get("failed", 0)
    typer.secho("  ", nl=False)
    typer.secho(source_name.ljust(8), fg=source_color(source_name) or C_ACCENT, bold=True, nl=False)
    typer.secho("  ", nl=False)
    _counter("inserted", inserted, color=C_OK if inserted else C_MUTED)
    _counter("updated", updated, color=C_INFO if updated else C_MUTED)
    _counter("skipped", skipped, color=C_MUTED)
    _counter("failed", failed, color=C_ERR if failed else C_MUTED)
    typer.echo("")


def _counter(label: str, value: Any, *, color: str) -> None:
    typer.secho(label + "=", fg=C_MUTED, nl=False)
    typer.secho(_fmt_int(value) + " ", fg=color, bold=True, nl=False)


def render_init_config(path: Any) -> None:
    success(f"wrote example config to {path}")


def render_fetch(result: dict[str, Any]) -> None:
    any_source = False
    for source in ("arxiv", "dblp"):
        data = result.get(source)
        if data is None:
            continue
        any_source = True
        if isinstance(data, dict) and "error" in data:
            error(f"{source}: {data['error']}")
            if "stats" in data:
                _stats_block(data["stats"], source_name=source)
            continue
        if isinstance(data, dict) and "skipped" in data:
            warn(f"{source} skipped: {data['skipped']}")
            continue
        stats = data.get("stats", {}) if isinstance(data, dict) else {}
        _stats_block(stats, source_name=source)
        note_parts: list[str] = []
        if "pages_fetched" in data:
            note_parts.append(f"pages={data['pages_fetched']}")
        if "volumes_fetched" in data:
            note_parts.append(f"volumes={data['volumes_fetched']}")
        if "volumes_missing" in data:
            note_parts.append(f"missing={data['volumes_missing']}")
        if "mode" in data:
            note_parts.append(f"mode={data['mode']}")
        if "dump_state" in data:
            note_parts.append(f"dump={data['dump_state']}")
        if "records_considered" in data:
            note_parts.append(f"scanned={data['records_considered']}")
        if "skipped_ingestion" in data and data["skipped_ingestion"]:
            note_parts.append("skipped_ingestion=1")
        if "papers_seen" in data:
            note_parts.append(f"seen={data['papers_seen']}")
        if "elapsed_seconds" in data:
            note_parts.append(f"elapsed={data['elapsed_seconds']}s")
        reason = data.get("stopped_reason")
        if reason:
            note_parts.append(f"reason={reason}")
        if note_parts:
            typer.secho("          " + "  ".join(note_parts), fg=C_MUTED)
    if not any_source:
        muted("(no sources ran)")


def _render_enrich_source(source_name: str, result: dict[str, Any]) -> None:
    """Render one enricher's counters with a source-tagged heading."""
    status = result.get("status")
    if status == "disabled":
        muted(f"{source_name} enrichment disabled in config")
        return
    success(f"{source_name} enrich complete")
    pairs: list[tuple[str, Any, Optional[str]]] = [
        ("enriched", _fmt_int(result.get("enriched", 0)),
            C_OK if result.get("enriched") else C_MUTED),
        ("abstracts applied", _fmt_int(result.get("abstracts_applied", 0)),
            C_INFO if result.get("abstracts_applied") else C_MUTED),
        ("skipped", _fmt_int(result.get("skipped", 0)), C_MUTED),
        ("not-found", _fmt_int(result.get("not_found", 0)), C_MUTED),
        ("ambiguous", _fmt_int(result.get("ambiguous", 0)),
            C_WARN if result.get("ambiguous") else C_MUTED),
        ("failed", _fmt_int(result.get("failed", 0)),
            C_ERR if result.get("failed") else C_MUTED),
    ]
    if result.get("busy"):
        pairs.append(("busy", _fmt_int(result["busy"]), C_MUTED))
    if result.get("fresh"):
        pairs.append(("fresh", _fmt_int(result["fresh"]), C_MUTED))
    if result.get("workers"):
        pairs.append(("workers", _fmt_int(result["workers"]), C_ACCENT))
        pairs.append(("max in-flight", _fmt_int(result.get("max_inflight", 0)), C_ACCENT))
    kv_block(pairs)


def render_enrich(result: dict[str, Any]) -> None:
    """Render the multi-source enrich result dict.

    The pipeline returns ``{"crossref": {...}, "openalex": {...}, "arxiv": {...}}``
    where each sub-dict has its own counters. We render each present
    source in order. For backward compat: if the dict looks like a
    flat single-source payload (has an ``enriched`` key at the top
    level), render it as Crossref.
    """
    # Back-compat: flat single-source dict.
    if "enriched" in result and "crossref" not in result:
        _render_enrich_source("crossref", result)
        return
    # Multi-source dict: render each present source with a colored
    # heading to separate them visually.
    for source_name in ("crossref", "openalex", "arxiv"):
        if source_name in result:
            _render_enrich_source(source_name, result[source_name])


def render_acm(result: dict[str, Any]) -> None:
    if result.get("status") == "disabled":
        muted("acm indexing disabled in config")
        return
    success("acm index complete")
    kv_block(
        [
            ("indexed", _fmt_int(result.get("indexed", 0)),
                C_OK if result.get("indexed") else C_MUTED),
            ("ambiguous", _fmt_int(result.get("ambiguous", 0)),
                C_WARN if result.get("ambiguous") else C_MUTED),
            ("no-link", _fmt_int(result.get("no_link", 0)), C_MUTED),
            ("skipped", _fmt_int(result.get("skipped", 0)), C_MUTED),
            ("failed", _fmt_int(result.get("failed", 0)),
                C_ERR if result.get("failed") else C_MUTED),
        ]
    )


def render_classify(result: dict[str, Any]) -> None:
    if result.get("note") == "disabled":
        muted("classifier disabled in config")
        return
    if result.get("error"):
        error(f"classify: {result['error']}")
        return
    classified = result.get("classified", 0)
    failed = result.get("failed", 0)
    pending = result.get("pending", 0)
    skipped = result.get("skipped", 0)
    if classified or failed or pending or skipped:
        success("classify complete")
    else:
        muted("nothing to classify")
    pairs: list[tuple[str, Any, Optional[str]]] = [
        ("classified", _fmt_int(classified),
            C_OK if classified else C_MUTED),
        ("failed", _fmt_int(failed),
            C_ERR if failed else C_MUTED),
        ("pending", _fmt_int(pending), C_MUTED),
        ("skipped", _fmt_int(skipped), C_MUTED),
    ]
    if result.get("busy"):
        pairs.append(("busy", _fmt_int(result["busy"]), C_MUTED))
    if result.get("fresh"):
        pairs.append(("fresh", _fmt_int(result["fresh"]), C_MUTED))
    if result.get("stopped"):
        pairs.append(("stopped", _fmt_int(result["stopped"]), C_WARN))
    if result.get("workers"):
        pairs.append(("workers", _fmt_int(result["workers"]), C_ACCENT))
        pairs.append(("max in-flight", _fmt_int(result.get("max_inflight", 0)), C_ACCENT))
    kv_block(pairs)


def render_export(result: dict[str, Any]) -> None:
    papers = result.get("papers", 0)
    view = result.get("view", "?")
    groups = result.get("groups", 0)
    typer.secho(f"{CHECK} exported ", fg=C_OK, bold=True, nl=False)
    typer.secho(_fmt_int(papers), fg=C_OK, bold=True, nl=False)
    typer.secho(" paper(s)  ", fg=C_OK, bold=True, nl=False)
    typer.secho("view=", fg=C_MUTED, nl=False)
    typer.secho(view, fg=C_ACCENT, bold=True, nl=False)
    typer.secho("  groups=", fg=C_MUTED, nl=False)
    typer.secho(str(groups))
    md = result.get("markdown_path")
    js = result.get("json_path")
    pairs: list[tuple[str, Any, Optional[str]]] = []
    if md:
        pairs.append(("markdown", md, C_INFO))
    if js:
        pairs.append(("json", js, C_INFO))
    kv_block(pairs)


def render_stats(payload: dict[str, Any]) -> None:
    db_path = payload.get("db_path")
    papers = payload.get("papers") or {}
    sources = payload.get("sources") or []
    runs = payload.get("recent_runs") or []

    typer.secho("Database: ", fg=C_MUTED, nl=False)
    typer.secho(str(db_path), bold=True)
    if "view" in papers:
        typer.secho("View: ", fg=C_MUTED, nl=False)
        typer.secho(str(papers["view"]), fg=C_ACCENT, bold=True)

    total = papers.get("papers", 0)
    classified = papers.get("classified", 0)
    unclassified = papers.get("unclassified", 0)
    failed = papers.get("classification_failed", 0)
    enriched = papers.get("crossref_enriched", 0)
    acm_indexed = papers.get("acm_indexed", 0)

    openalex_enriched = papers.get("openalex_enriched", 0)
    arxiv_enriched = papers.get("arxiv_enriched", 0)
    abs_by_source = papers.get("abstracts_by_source") or {}

    heading("Papers")
    kv_block(
        [
            ("total", _fmt_int(total), C_HEADING),
            ("classified", _fmt_int(classified),
                C_OK if classified else C_MUTED),
            ("unclassified", _fmt_int(unclassified),
                C_WARN if unclassified else C_MUTED),
            ("classify failed", _fmt_int(failed),
                C_ERR if failed else C_MUTED),
            ("crossref enriched", _fmt_int(enriched),
                C_INFO if enriched else C_MUTED),
            ("openalex enriched", _fmt_int(openalex_enriched),
                C_INFO if openalex_enriched else C_MUTED),
            ("arxiv enriched", _fmt_int(arxiv_enriched),
                C_INFO if arxiv_enriched else C_MUTED),
            ("acm indexed", _fmt_int(acm_indexed),
                C_OK if acm_indexed else C_MUTED),
        ]
    )

    if abs_by_source:
        heading("Abstracts by source")
        kv_block(
            [
                (src, _fmt_int(n), source_color(src) or C_ACCENT)
                for src, n in sorted(abs_by_source.items(), key=lambda kv: -kv[1])
            ]
        )

    by_topic = papers.get("by_topic") or {}
    if by_topic:
        heading("By topic")
        kv_block(
            [(k, _fmt_int(v), C_ACCENT) for k, v in by_topic.items()]
        )

    by_source = papers.get("by_source") or {}
    if by_source:
        heading("By source")
        kv_block(
            [(k, _fmt_int(v), source_color(k) or C_ACCENT) for k, v in by_source.items()]
        )

    cache_total = papers.get("cache_total", 0)
    if cache_total:
        heading("Request cache")
        kv_block(
            [
                ("total", _fmt_int(cache_total), C_INFO),
                ("fresh", _fmt_int(papers.get("cache_fresh", 0)), C_OK),
            ]
        )

    if sources:
        heading("Sources")
        for row in sources:
            name = row.get("source", "?")
            qk = row.get("query_key", "")
            last = row.get("last_fetch_at") or "-"
            err = row.get("last_error")
            typer.secho("  " + name, fg=source_color(name) or C_ACCENT, bold=True, nl=False)
            typer.secho("  " + qk, nl=False)
            typer.secho("  " + last, fg=C_MUTED, nl=False)
            if err:
                typer.secho("  " + err[:60], fg=C_ERR)
            else:
                typer.echo("")

    dblp_dump = payload.get("dblp_dump") or {}
    if dblp_dump:
        heading("DBLP dump")
        size = dblp_dump.get("dump_size")
        size_str = f"{(size or 0) / (1024 * 1024):.1f} MiB" if size else "(none)"
        pairs: list[tuple[str, Any, Optional[str]]] = [
            ("path", dblp_dump.get("dump_path") or "(none)", C_INFO),
            ("size", size_str, C_INFO),
            ("sha256", dblp_dump.get("dump_sha256") or "(none)", C_MUTED),
            ("etag", dblp_dump.get("dump_etag") or "(none)", C_MUTED),
            ("downloaded", dblp_dump.get("downloaded_at") or "(none)", C_MUTED),
            ("checked", dblp_dump.get("checked_at") or "(none)", C_MUTED),
            (
                "papers in db",
                _fmt_int(dblp_dump.get("papers_in_db", 0)),
                source_color("dblp") or C_ACCENT,
            ),
            (
                "last ingested",
                _fmt_int(dblp_dump.get("ingested_count", 0))
                + (
                    f" at {dblp_dump['ingested_at']}"
                    if dblp_dump.get("ingested_at")
                    else ""
                ),
                C_OK if dblp_dump.get("ingested_count") else C_MUTED,
            ),
            (
                "ingestion hash",
                dblp_dump.get("ingestion_hash") or "(none)",
                C_MUTED,
            ),
        ]
        kv_block(pairs)

    if runs:
        heading("Recent runs")
        for r in runs:
            status = (r.get("status") or "").lower()
            color = {
                "ok": C_OK,
                "running": C_INFO,
                "error": C_ERR,
                "interrupted": C_WARN,
            }.get(status, C_MUTED)
            typer.secho("  " + (r.get("source") or "?").ljust(8),
                        fg=source_color(r.get("source") or "") or C_ACCENT,
                        nl=False)
            typer.secho(status.ljust(12), fg=color, bold=True, nl=False)
            counts = (
                f"+{_fmt_int(r.get('inserted', 0))}"
                f" ~{_fmt_int(r.get('updated', 0))}"
                f" !{_fmt_int(r.get('failed', 0))}"
            )
            typer.secho(counts, fg=C_MUTED, nl=False)
            typer.secho("  " + (r.get("started_at") or "-"), fg=C_MUTED)


def render_cache_stats(stats: dict[str, Any]) -> None:
    heading("Request cache")
    kv_block(
        [
            ("total", _fmt_int(stats.get("total", 0)), C_INFO),
            ("fresh", _fmt_int(stats.get("fresh", 0)), C_OK),
            ("empty", _fmt_int(stats.get("empty", 0)), C_MUTED),
        ]
    )
    by_source = stats.get("by_source") or {}
    if by_source:
        heading("By source")
        kv_block(
            [(k, _fmt_int(v), source_color(k) or C_ACCENT) for k, v in by_source.items()]
        )


def render_cache_clear(payload: dict[str, Any]) -> None:
    scope = payload.get("source") or "all"
    deleted = payload.get("deleted", 0)
    success(f"cleared {deleted} entr{'y' if deleted == 1 else 'ies'} ({scope})")


def render_run(payload: dict[str, Any]) -> None:
    heading("fetch")
    render_fetch(payload.get("fetch") or {})
    if "enrich" in payload:
        heading("enrich")
        render_enrich(payload["enrich"])
    if "acm_index" in payload:
        heading("acm-index")
        render_acm(payload["acm_index"])
    if "classify" in payload:
        heading("classify")
        render_classify(payload["classify"])
    if "export" in payload:
        heading("export")
        render_export(payload["export"])
