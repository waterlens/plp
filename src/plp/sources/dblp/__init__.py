"""DBLP source package.

Two backends live side by side:

- ``plp.sources.dblp.dump`` — the **default** — downloads DBLP's
  official full XML dataset, caches it locally, and stream-parses it.
  Far fewer HTTP requests than API mode and no reliance on
  per-venue-per-year search endpoints.
- ``plp.sources.dblp.api`` — **fallback** — fetches per-volume BHT
  XML from ``https://dblp.org/db/...``. Preserved for users who can't
  afford the full-dump download.

The ``DblpBackendResult`` dataclass is the common summary every
backend returns. ``pipeline.run_fetch`` calls :func:`fetch` which
dispatches based on ``cfg.mode``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from plp.cache import RequestCache
from plp.config import DblpConfig
from plp.models import PaperRecord

from plp.sources.dblp import api as api_backend
from plp.sources.dblp import dump as dump_backend


log = logging.getLogger("plp.dblp")


@dataclass
class DblpBackendResult:
    """Cross-backend summary returned to the pipeline layer."""

    mode: str
    papers_seen: int = 0
    stopped_reason: str = "ok"
    # Backend-specific counters that the UI renders opportunistically.
    extras: dict[str, Any] = field(default_factory=dict)


def fetch(
    *,
    cfg: DblpConfig,
    conn,  # sqlite3.Connection; typed loosely to avoid a hard import
    cache: RequestCache,
    upsert: Callable[[PaperRecord], tuple[int, str]],
    load_checkpoint: Callable[[str], dict],
    save_checkpoint: Callable[[str, dict, Optional[str]], None],
    bypass_cache: bool = False,
    force_download: bool = False,
    reindex: bool = False,
    stop_event: Optional[object] = None,
) -> DblpBackendResult:
    """Dispatch to the configured DBLP backend."""
    mode = (cfg.mode or "dump").lower()
    if mode == "dump":
        return dump_backend.fetch(
            cfg=cfg,
            conn=conn,
            cache=cache,
            upsert=upsert,
            load_checkpoint=load_checkpoint,
            save_checkpoint=save_checkpoint,
            bypass_cache=bypass_cache,
            force_download=force_download,
            reindex=reindex,
            stop_event=stop_event,
        )
    if mode == "api":
        result = api_backend.fetch(
            cfg=cfg.api,
            year_from=cfg.year_from,
            year_to=cfg.year_to,
            cache=cache,
            upsert=upsert,
            load_checkpoint=load_checkpoint,
            save_checkpoint=save_checkpoint,
            bypass_cache=bypass_cache,
            stop_event=stop_event,
        )
        return DblpBackendResult(
            mode="api",
            papers_seen=result.papers_seen,
            stopped_reason=result.stopped_reason,
            extras={
                "volumes_fetched": result.volumes_fetched,
                "volumes_missing": result.volumes_missing,
            },
        )
    raise ValueError(
        f"dblp.mode must be 'dump' or 'api', got {cfg.mode!r}"
    )
