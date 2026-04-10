"""Request cache.

Wraps ``request_cache`` table entries with TTL and JSON-stable keying.

Usage::

    rc = RequestCache(conn, cache_cfg)
    hit = rc.get(source="arxiv", endpoint="query", params={...})
    if hit is None:
        response = http_fetch(...)
        rc.put(source="arxiv", endpoint="query", params={...},
                body=response, status_code=200, is_empty=len(results)==0)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from plp.config import CacheConfig
from plp.db import transaction, utcnow_iso


@dataclass
class CacheHit:
    body: str
    status_code: Optional[int]
    fetched_at: str
    expires_at: str
    is_empty: bool


def _stable_json(params: Any) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def make_key(source: str, endpoint: str, params: Any) -> str:
    """Deterministic cache key for ``(source, endpoint, params)``."""
    material = f"{source}|{endpoint}|{_stable_json(params)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _iso_in(seconds: int) -> str:
    return (
        datetime.now(timezone.utc) + timedelta(seconds=max(0, int(seconds)))
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


class RequestCache:
    def __init__(self, conn: sqlite3.Connection, cfg: CacheConfig):
        self.conn = conn
        self.cfg = cfg

    # -- reads ----------------------------------------------------------------

    def get(
        self,
        *,
        source: str,
        endpoint: str,
        params: Any,
        bypass: bool = False,
    ) -> Optional[CacheHit]:
        """Return a fresh cache entry, or ``None`` if missing/expired/bypassed."""
        if bypass:
            return None
        key = make_key(source, endpoint, params)
        row = self.conn.execute(
            "SELECT * FROM request_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] <= utcnow_iso():
            return None
        return CacheHit(
            body=row["response_body"] or "",
            status_code=row["status_code"],
            fetched_at=row["fetched_at"],
            expires_at=row["expires_at"],
            is_empty=bool(row["is_empty"]),
        )

    # -- writes ---------------------------------------------------------------

    def put(
        self,
        *,
        source: str,
        endpoint: str,
        params: Any,
        body: str,
        status_code: Optional[int],
        is_empty: bool,
        ttl_kind: str = "recent",
    ) -> None:
        """Write a successful response to the cache.

        ``ttl_kind`` picks a TTL: ``"recent"``, ``"stable"``, ``"empty"``.
        Network failures should NOT be put into the cache.
        """
        key = make_key(source, endpoint, params)
        if is_empty:
            ttl = self.cfg.empty_ttl_seconds
        elif ttl_kind == "stable":
            ttl = self.cfg.stable_ttl_seconds
        else:
            ttl = self.cfg.recent_ttl_seconds
        now = utcnow_iso()
        expires = _iso_in(ttl)
        with transaction(self.conn):
            self.conn.execute(
                """
                INSERT INTO request_cache
                    (cache_key, source, endpoint, params, response_body,
                     status_code, fetched_at, expires_at, is_empty)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    response_body = excluded.response_body,
                    status_code   = excluded.status_code,
                    fetched_at    = excluded.fetched_at,
                    expires_at    = excluded.expires_at,
                    is_empty      = excluded.is_empty
                """,
                (
                    key,
                    source,
                    endpoint,
                    _stable_json(params),
                    body,
                    status_code,
                    now,
                    expires,
                    1 if is_empty else 0,
                ),
            )

    # -- maintenance ----------------------------------------------------------

    def clear(self, source: Optional[str] = None) -> int:
        with transaction(self.conn):
            if source:
                cur = self.conn.execute(
                    "DELETE FROM request_cache WHERE source = ?", (source,)
                )
            else:
                cur = self.conn.execute("DELETE FROM request_cache")
        return cur.rowcount or 0

    def stats(self) -> dict[str, Any]:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN expires_at > ? THEN 1 ELSE 0 END) AS fresh,
                   SUM(CASE WHEN is_empty = 1 THEN 1 ELSE 0 END) AS empty
              FROM request_cache
            """,
            (utcnow_iso(),),
        ).fetchone()
        by_source = self.conn.execute(
            "SELECT source, COUNT(*) AS n FROM request_cache GROUP BY source"
        ).fetchall()
        return {
            "total": row["total"] or 0,
            "fresh": row["fresh"] or 0,
            "empty": row["empty"] or 0,
            "by_source": {r["source"]: r["n"] for r in by_source},
        }
