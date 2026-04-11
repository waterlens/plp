"""SQLite persistence layer.

The database is the source of truth. Fetchers upsert ``PaperRecord``s,
the classifier updates classification columns in place, and the
exporters read rows back out. All writes commit per row (or small
batch) so interruption never loses more than the currently running
operation.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from plp.models import Classification, PaperRecord
from plp.normalize import (
    dedupe_key,
    normalize_arxiv_id,
    normalize_doi,
    normalize_dblp_key,
    normalize_title,
)


SCHEMA_VERSION = 5


# Abstract provenance priority: the higher, the harder to replace.
# Rationale:
#   - arxiv    (4) — author-deposited preprint text, most authoritative.
#   - crossref (3) — publisher-deposited metadata, reliable.
#   - openalex (2) — aggregator; text reconstructed from secondary sources.
#   - dblp     (1) — never supplies abstracts; ranked low as a safety net.
ABSTRACT_PRIORITY: dict[str, int] = {
    "arxiv": 4,
    "crossref": 3,
    "openalex": 2,
    "dblp": 1,
}


def _abstract_priority(source: Optional[str]) -> int:
    if not source:
        return 0
    return ABSTRACT_PRIORITY.get(source, 0)


def should_replace_abstract(
    existing: Optional[str],
    existing_source: Optional[str],
    incoming: Optional[str],
    incoming_source: Optional[str],
) -> bool:
    """Decide whether ``incoming`` abstract should replace ``existing``.

    Rules:

    1. Empty incoming never wins.
    2. Empty existing always loses.
    3. Higher-priority source wins.
    4. Same priority: only replace if the incoming text is strictly
       longer (a proxy for "richer").
    5. Lower-priority incoming never wins.
    """
    if not incoming or not incoming.strip():
        return False
    if not existing or not existing.strip():
        return True
    prio_e = _abstract_priority(existing_source)
    prio_i = _abstract_priority(incoming_source)
    if prio_i > prio_e:
        return True
    if prio_i < prio_e:
        return False
    return len(incoming) > len(existing)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    id                           INTEGER PRIMARY KEY AUTOINCREMENT,
    title                        TEXT NOT NULL,
    normalized_title             TEXT NOT NULL,
    authors                      TEXT NOT NULL DEFAULT '[]',  -- JSON list
    year                         INTEGER,
    published                    TEXT,
    venue                        TEXT,
    abstract                     TEXT,
    abstract_source              TEXT,
    doi                          TEXT,
    arxiv_id                     TEXT,
    dblp_key                     TEXT,
    source_urls                  TEXT NOT NULL DEFAULT '[]',  -- JSON list
    pdf_url                      TEXT,
    sources                      TEXT NOT NULL DEFAULT '[]',  -- JSON list
    fetched_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,

    -- classification fields
    topic                        TEXT,
    secondary_topics             TEXT,       -- JSON list
    confidence                   REAL,
    reason                       TEXT,
    keywords                     TEXT,       -- JSON list
    classification_input_hash    TEXT,
    classification_prompt_version TEXT,
    classification_model         TEXT,
    classification_taxonomy_hash TEXT,
    classified_at                TEXT,
    classification_attempted_at  TEXT,
    classification_error         TEXT,

    -- per-paper lease-based claims used by parallel workers to avoid
    -- double work. Each acquired claim stamps a token and an expiry;
    -- expired tokens are reclaimable by any worker. Each enrichment
    -- source gets its own lock so a Crossref enrichment and an
    -- OpenAlex enrichment on the same paper can run in parallel.
    classify_claim_token         TEXT,
    classify_claim_expires_at    TEXT,
    enrich_claim_token           TEXT,
    enrich_claim_expires_at      TEXT,
    openalex_claim_token         TEXT,
    openalex_claim_expires_at    TEXT,
    arxiv_enrich_claim_token     TEXT,
    arxiv_enrich_claim_expires_at TEXT
);

-- partial unique indexes (NULL values don't collide)
CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_doi
    ON papers(doi) WHERE doi IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_arxiv
    ON papers(arxiv_id) WHERE arxiv_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_dblp
    ON papers(dblp_key) WHERE dblp_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_papers_normtitle_year
    ON papers(normalized_title, year);
CREATE INDEX IF NOT EXISTS idx_papers_topic
    ON papers(topic);

CREATE TABLE IF NOT EXISTS source_state (
    source        TEXT NOT NULL,
    query_key     TEXT NOT NULL,
    last_fetch_at TEXT,
    checkpoint    TEXT NOT NULL DEFAULT '{}',  -- JSON
    last_error    TEXT,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (source, query_key)
);

CREATE TABLE IF NOT EXISTS request_cache (
    cache_key     TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    endpoint      TEXT NOT NULL,
    params        TEXT NOT NULL,          -- JSON
    response_body TEXT,                   -- raw or normalized JSON/text
    status_code   INTEGER,
    fetched_at    TEXT NOT NULL,
    expires_at    TEXT NOT NULL,
    is_empty      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_request_cache_source ON request_cache(source);
CREATE INDEX IF NOT EXISTS idx_request_cache_expires ON request_cache(expires_at);

CREATE TABLE IF NOT EXISTS fetch_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source       TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL,            -- running|ok|error|interrupted
    inserted     INTEGER NOT NULL DEFAULT 0,
    updated      INTEGER NOT NULL DEFAULT 0,
    skipped      INTEGER NOT NULL DEFAULT 0,
    failed       INTEGER NOT NULL DEFAULT 0,
    note         TEXT
);

CREATE TABLE IF NOT EXISTS crossref_enrichment (
    paper_id        INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    doi             TEXT,
    work_url        TEXT,
    member          TEXT,
    publisher       TEXT,
    container_title TEXT,
    type            TEXT,
    published_date  TEXT,
    crossref_indexed_at TEXT,
    enriched_at     TEXT NOT NULL,
    input_hash      TEXT,
    status          TEXT NOT NULL,   -- enriched|no-doi|not-found|ambiguous|failed
    note            TEXT
);
CREATE INDEX IF NOT EXISTS idx_crossref_status ON crossref_enrichment(status);

CREATE TABLE IF NOT EXISTS acm_index (
    paper_id          INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    doi               TEXT,
    acm_doi_url       TEXT,
    acm_dl_url        TEXT,
    acm_article_id    TEXT,
    source_dblp_key   TEXT,
    crossref_verified INTEGER NOT NULL DEFAULT 0,  -- 0/1
    input_hash        TEXT,
    indexed_at        TEXT NOT NULL,
    status            TEXT NOT NULL,  -- indexed|no-acm-link|ambiguous|failed
    reason            TEXT
);
CREATE INDEX IF NOT EXISTS idx_acm_status ON acm_index(status);

CREATE TABLE IF NOT EXISTS openalex_enrichment (
    paper_id        INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    openalex_id     TEXT,        -- e.g. "W2763895533"
    doi             TEXT,
    work_url        TEXT,        -- https://openalex.org/W...
    venue_name      TEXT,
    publisher       TEXT,
    type            TEXT,
    year            INTEGER,
    enriched_at     TEXT NOT NULL,
    input_hash      TEXT,
    status          TEXT NOT NULL,   -- enriched|no-doi|not-found|ambiguous|failed
    note            TEXT
);
CREATE INDEX IF NOT EXISTS idx_openalex_status ON openalex_enrichment(status);

CREATE TABLE IF NOT EXISTS arxiv_enrichment (
    paper_id        INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    arxiv_id        TEXT,
    published_date  TEXT,
    pdf_url         TEXT,
    enriched_at     TEXT NOT NULL,
    input_hash      TEXT,
    status          TEXT NOT NULL,   -- enriched|not-found|ambiguous|failed
    note            TEXT
);
CREATE INDEX IF NOT EXISTS idx_arxiv_enrich_status ON arxiv_enrichment(status);
"""


def utcnow_iso() -> str:
    """Current UTC time in ISO-8601 format (seconds precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Low-level connection open with the standard pragmas.

    Used by ``connect`` and by ``open_worker_connection``.
    ``check_same_thread=False`` lets a single connection be used
    across threads if callers want to; parallel workers still get
    their own connection for isolation.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path),
        timeout=30.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection and run schema init + migrations."""
    conn = _open_sqlite(db_path)
    init_schema(conn)
    return conn


def open_worker_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection for a parallel worker.

    Workers skip ``init_schema`` because the main thread already
    created/migrated the schema before spawning them. Each worker
    should ``close()`` its connection when done.
    """
    return _open_sqlite(db_path)


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    _migrate(conn)
    conn.execute(
        """
        INSERT INTO schema_meta(key, value) VALUES('schema_version', ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (str(SCHEMA_VERSION),),
    )


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply any incremental ALTERs for databases created by older versions.

    ``CREATE TABLE IF NOT EXISTS`` in ``SCHEMA_SQL`` already handles
    fresh installs; this function handles existing rows.
    """
    existing_cols = {
        r["name"]
        for r in conn.execute("PRAGMA table_info(papers)").fetchall()
    }
    if "abstract_source" not in existing_cols:
        conn.execute("ALTER TABLE papers ADD COLUMN abstract_source TEXT")
    for col in (
        "classify_claim_token",
        "classify_claim_expires_at",
        "enrich_claim_token",
        "enrich_claim_expires_at",
        "openalex_claim_token",
        "openalex_claim_expires_at",
        "arxiv_enrich_claim_token",
        "arxiv_enrich_claim_expires_at",
    ):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE papers ADD COLUMN {col} TEXT")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Short explicit transaction. Commits on success, rolls back on error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


# ---------------------------------------------------------------------------
# papers


def _json_load_list(value: Optional[str]) -> list:
    if not value:
        return []
    try:
        out = json.loads(value)
        return out if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []


def _merge_lists(a: Iterable[str], b: Iterable[str]) -> list[str]:
    """Merge two lists preserving order, removing duplicates (case-preserving)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in list(a) + list(b):
        if item is None:
            continue
        key = item.strip()
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _pick_richer(existing: Optional[str], incoming: Optional[str]) -> Optional[str]:
    """Prefer the longer non-empty string. Falsy ``incoming`` never wins."""
    if not incoming:
        return existing
    if not existing:
        return incoming
    return incoming if len(incoming) > len(existing) else existing


def find_paper(conn: sqlite3.Connection, record: PaperRecord) -> Optional[sqlite3.Row]:
    """Locate an existing paper by the precedence rules.

    DOI -> arXiv id -> DBLP key -> normalized_title + year.
    """
    doi = normalize_doi(record.doi)
    arxiv_id = normalize_arxiv_id(record.arxiv_id)
    dblp_key = normalize_dblp_key(record.dblp_key)

    if doi:
        row = conn.execute("SELECT * FROM papers WHERE doi = ?", (doi,)).fetchone()
        if row:
            return row
    if arxiv_id:
        row = conn.execute(
            "SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()
        if row:
            return row
    if dblp_key:
        row = conn.execute(
            "SELECT * FROM papers WHERE dblp_key = ?", (dblp_key,)
        ).fetchone()
        if row:
            return row

    norm_title = normalize_title(record.title)
    if norm_title:
        # Match same normalized title and year (or both with missing year).
        if record.year is not None:
            row = conn.execute(
                "SELECT * FROM papers WHERE normalized_title = ? AND year = ?",
                (norm_title, record.year),
            ).fetchone()
            if row:
                return row
        row = conn.execute(
            "SELECT * FROM papers WHERE normalized_title = ? AND year IS NULL",
            (norm_title,),
        ).fetchone()
        if row:
            return row
    return None


def _fields_affecting_classification_changed(
    old: sqlite3.Row, merged: dict[str, Any]
) -> bool:
    """True if title/abstract/venue/year changed in a classifier-observable way."""
    keys = ("title", "abstract", "venue", "year")
    for k in keys:
        if (old[k] or None) != (merged.get(k) or None):
            return True
    return False


def upsert_paper(
    conn: sqlite3.Connection, record: PaperRecord
) -> tuple[int, str]:
    """Insert or merge a paper. Returns ``(paper_id, action)`` where ``action`` is
    ``"inserted"``, ``"updated"``, or ``"skipped"`` (no changes).
    """
    doi = normalize_doi(record.doi)
    arxiv_id = normalize_arxiv_id(record.arxiv_id)
    dblp_key = normalize_dblp_key(record.dblp_key)
    norm_title = normalize_title(record.title)
    now = utcnow_iso()

    existing = find_paper(conn, record)

    if existing is None:
        incoming_abstract_source = (
            record.abstract_source if record.abstract else None
        )
        with transaction(conn):
            cur = conn.execute(
                """
                INSERT INTO papers (
                    title, normalized_title, authors, year, published, venue,
                    abstract, abstract_source, doi, arxiv_id, dblp_key,
                    source_urls, pdf_url, sources, fetched_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.title or "",
                    norm_title,
                    json.dumps(record.authors or []),
                    record.year,
                    record.published,
                    record.venue,
                    record.abstract,
                    incoming_abstract_source,
                    doi,
                    arxiv_id,
                    dblp_key,
                    json.dumps(record.source_urls or []),
                    record.pdf_url,
                    json.dumps(record.sources or []),
                    now,
                    now,
                ),
            )
        return int(cur.lastrowid or 0), "inserted"

    # Merge: never overwrite richer existing data with emptiness.
    existing_abstract = existing["abstract"]
    existing_abstract_source = existing["abstract_source"]
    if should_replace_abstract(
        existing_abstract,
        existing_abstract_source,
        record.abstract,
        record.abstract_source,
    ):
        merged_abstract: Optional[str] = record.abstract
        merged_abstract_source: Optional[str] = record.abstract_source
    else:
        merged_abstract = existing_abstract
        merged_abstract_source = existing_abstract_source

    merged = {
        "title": _pick_richer(existing["title"], record.title),
        "abstract": merged_abstract,
        "abstract_source": merged_abstract_source,
        "venue": _pick_richer(existing["venue"], record.venue),
        "year": record.year if record.year is not None else existing["year"],
        "published": _pick_richer(existing["published"], record.published),
        "pdf_url": _pick_richer(existing["pdf_url"], record.pdf_url),
        "doi": doi or existing["doi"],
        "arxiv_id": arxiv_id or existing["arxiv_id"],
        "dblp_key": dblp_key or existing["dblp_key"],
    }
    # Always rebuild normalized_title from whichever title won the merge.
    merged["normalized_title"] = normalize_title(merged["title"])

    existing_authors = _json_load_list(existing["authors"])
    merged_authors = existing_authors if existing_authors else (record.authors or [])
    if record.authors and len(record.authors) > len(existing_authors):
        merged_authors = record.authors

    merged_source_urls = _merge_lists(
        _json_load_list(existing["source_urls"]), record.source_urls or []
    )
    merged_sources = _merge_lists(
        _json_load_list(existing["sources"]), record.sources or []
    )

    # Detect whether anything meaningful actually changed.
    changed = False
    for k in (
        "title",
        "normalized_title",
        "abstract",
        "venue",
        "year",
        "published",
        "pdf_url",
        "doi",
        "arxiv_id",
        "dblp_key",
    ):
        if (existing[k] or None) != (merged[k] or None):
            changed = True
            break
    if not changed and merged_authors != existing_authors:
        changed = True
    if not changed and merged_source_urls != _json_load_list(existing["source_urls"]):
        changed = True
    if not changed and merged_sources != _json_load_list(existing["sources"]):
        changed = True

    if not changed:
        return int(existing["id"]), "skipped"

    # If classification-affecting fields changed, clear the stored input hash
    # so the next classify run treats this paper as stale.
    clear_hash = _fields_affecting_classification_changed(existing, merged)

    with transaction(conn):
        conn.execute(
            """
            UPDATE papers
               SET title = ?, normalized_title = ?, authors = ?, year = ?,
                   published = ?, venue = ?, abstract = ?, abstract_source = ?,
                   doi = ?, arxiv_id = ?, dblp_key = ?, source_urls = ?,
                   pdf_url = ?, sources = ?, updated_at = ?
                   {hash_reset}
             WHERE id = ?
            """.format(
                hash_reset=", classification_input_hash = NULL" if clear_hash else "",
            ),
            (
                merged["title"] or "",
                merged["normalized_title"],
                json.dumps(merged_authors),
                merged["year"],
                merged["published"],
                merged["venue"],
                merged["abstract"],
                merged["abstract_source"],
                merged["doi"],
                merged["arxiv_id"],
                merged["dblp_key"],
                json.dumps(merged_source_urls),
                merged["pdf_url"],
                json.dumps(merged_sources),
                now,
                int(existing["id"]),
            ),
        )
    return int(existing["id"]), "updated"


def update_paper_abstract(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    abstract: Optional[str],
    source: str,
) -> bool:
    """Apply an enrichment-supplied abstract, honoring the priority rules.

    Returns ``True`` if the row was actually updated. Clears the
    classification input hash when the abstract changes so the next
    ``classify`` run reconsiders the paper.
    """
    if not abstract or not abstract.strip():
        return False
    row = conn.execute(
        "SELECT abstract, abstract_source FROM papers WHERE id = ?",
        (paper_id,),
    ).fetchone()
    if row is None:
        return False
    if not should_replace_abstract(
        row["abstract"], row["abstract_source"], abstract, source
    ):
        return False
    with transaction(conn):
        conn.execute(
            """
            UPDATE papers
               SET abstract = ?, abstract_source = ?, updated_at = ?,
                   classification_input_hash = NULL
             WHERE id = ?
            """,
            (abstract, source, utcnow_iso(), paper_id),
        )
    return True


def iter_papers_needing_classification(
    conn: sqlite3.Connection,
    *,
    current_input_hash_fn,
    cooldown_cutoff_iso: Optional[str],
    force: bool = False,
) -> Iterator[sqlite3.Row]:
    """Yield papers whose classification is missing or stale.

    ``current_input_hash_fn(row) -> str`` computes the hash the paper
    *should* have under current settings; if that doesn't match what's
    stored, the paper is stale.
    """
    rows = conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
    for row in rows:
        current_hash = current_input_hash_fn(row)
        stored_hash = row["classification_input_hash"]
        if not force:
            if stored_hash == current_hash and row["topic"]:
                continue
            # Cooldown for previously-failed papers.
            attempted = row["classification_attempted_at"]
            if (
                cooldown_cutoff_iso
                and attempted
                and attempted > cooldown_cutoff_iso
                and (stored_hash != current_hash or not row["topic"])
                and row["classification_error"]
            ):
                continue
        yield row


def update_classification(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    classification: Classification,
    input_hash: str,
    prompt_version: str,
    model: str,
    taxonomy_hash: str,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            UPDATE papers
               SET topic = ?, secondary_topics = ?, confidence = ?, reason = ?,
                   keywords = ?, classification_input_hash = ?,
                   classification_prompt_version = ?, classification_model = ?,
                   classification_taxonomy_hash = ?, classified_at = ?,
                   classification_attempted_at = ?, classification_error = NULL
             WHERE id = ?
            """,
            (
                classification.topic,
                json.dumps(classification.secondary_topics),
                float(classification.confidence),
                classification.reason,
                json.dumps(classification.keywords),
                input_hash,
                prompt_version,
                model,
                taxonomy_hash,
                now,
                now,
                paper_id,
            ),
        )


def record_classification_failure(
    conn: sqlite3.Connection, *, paper_id: int, error: str
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            UPDATE papers
               SET classification_attempted_at = ?, classification_error = ?
             WHERE id = ?
            """,
            (now, error[:500], paper_id),
        )


# ---------------------------------------------------------------------------
# per-paper claims used by parallel workers
#
# The goal is to prevent two workers from classifying or enriching the same
# paper at the same time, while surviving worker crashes gracefully. Each
# claim is a short-lived lease identified by a token + expiry timestamp.
#
# Acquisition is a single ``UPDATE ... WHERE`` statement: under SQLite's
# WAL + autocommit mode it's atomic, and ``rowcount`` tells us whether we
# won the claim. Expired claims are transparently reclaimable because the
# WHERE clause accepts either "no claim" or "claim expired".


def _lease_expiry_iso(lease_seconds: int) -> str:
    return (
        datetime.now(timezone.utc)
        + timedelta(seconds=max(1, lease_seconds))
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def _try_acquire_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    lease_seconds: int,
    token_col: str,
    expires_col: str,
) -> bool:
    """Atomically claim a paper for a given lock column.

    Returns ``True`` if this caller owns the claim after the call.
    """
    now_iso = utcnow_iso()
    expires_iso = _lease_expiry_iso(lease_seconds)
    cur = conn.execute(
        f"""
        UPDATE papers
           SET {token_col} = ?,
               {expires_col} = ?
         WHERE id = ?
           AND (
               {token_col} IS NULL
               OR {expires_col} IS NULL
               OR {expires_col} <= ?
           )
        """,
        (token, expires_iso, paper_id, now_iso),
    )
    return bool(cur.rowcount)


def _release_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    token_col: str,
    expires_col: str,
) -> None:
    """Release a claim we own.

    No-op if the claim was stolen (lease expired + another worker
    reclaimed it). The ``AND token = ?`` guard makes the release
    idempotent and safe.
    """
    try:
        conn.execute(
            f"""
            UPDATE papers
               SET {token_col} = NULL,
                   {expires_col} = NULL
             WHERE id = ? AND {token_col} = ?
            """,
            (paper_id, token),
        )
    except sqlite3.Error:
        pass


def try_acquire_classify_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    lease_seconds: int,
) -> bool:
    return _try_acquire_claim(
        conn,
        paper_id=paper_id,
        token=token,
        lease_seconds=lease_seconds,
        token_col="classify_claim_token",
        expires_col="classify_claim_expires_at",
    )


def release_classify_claim(
    conn: sqlite3.Connection, *, paper_id: int, token: str
) -> None:
    _release_claim(
        conn,
        paper_id=paper_id,
        token=token,
        token_col="classify_claim_token",
        expires_col="classify_claim_expires_at",
    )


def try_acquire_enrich_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    lease_seconds: int,
) -> bool:
    return _try_acquire_claim(
        conn,
        paper_id=paper_id,
        token=token,
        lease_seconds=lease_seconds,
        token_col="enrich_claim_token",
        expires_col="enrich_claim_expires_at",
    )


def release_enrich_claim(
    conn: sqlite3.Connection, *, paper_id: int, token: str
) -> None:
    _release_claim(
        conn,
        paper_id=paper_id,
        token=token,
        token_col="enrich_claim_token",
        expires_col="enrich_claim_expires_at",
    )


def try_acquire_openalex_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    lease_seconds: int,
) -> bool:
    return _try_acquire_claim(
        conn,
        paper_id=paper_id,
        token=token,
        lease_seconds=lease_seconds,
        token_col="openalex_claim_token",
        expires_col="openalex_claim_expires_at",
    )


def release_openalex_claim(
    conn: sqlite3.Connection, *, paper_id: int, token: str
) -> None:
    _release_claim(
        conn,
        paper_id=paper_id,
        token=token,
        token_col="openalex_claim_token",
        expires_col="openalex_claim_expires_at",
    )


def try_acquire_arxiv_enrich_claim(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    token: str,
    lease_seconds: int,
) -> bool:
    return _try_acquire_claim(
        conn,
        paper_id=paper_id,
        token=token,
        lease_seconds=lease_seconds,
        token_col="arxiv_enrich_claim_token",
        expires_col="arxiv_enrich_claim_expires_at",
    )


def release_arxiv_enrich_claim(
    conn: sqlite3.Connection, *, paper_id: int, token: str
) -> None:
    _release_claim(
        conn,
        paper_id=paper_id,
        token=token,
        token_col="arxiv_enrich_claim_token",
        expires_col="arxiv_enrich_claim_expires_at",
    )


def load_all_papers(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM papers ORDER BY COALESCE(published, ''), id"
    ).fetchall()


# ---------------------------------------------------------------------------
# source_state


def get_source_state(
    conn: sqlite3.Connection, source: str, query_key: str
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM source_state WHERE source = ? AND query_key = ?",
        (source, query_key),
    ).fetchone()


def load_source_checkpoint(
    conn: sqlite3.Connection, source: str, query_key: str
) -> dict[str, Any]:
    row = get_source_state(conn, source, query_key)
    if not row:
        return {}
    try:
        value = json.loads(row["checkpoint"] or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def save_source_state(
    conn: sqlite3.Connection,
    *,
    source: str,
    query_key: str,
    checkpoint: dict[str, Any],
    last_error: Optional[str] = None,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO source_state (source, query_key, last_fetch_at, checkpoint, last_error, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, query_key) DO UPDATE SET
                last_fetch_at = excluded.last_fetch_at,
                checkpoint    = excluded.checkpoint,
                last_error    = excluded.last_error,
                updated_at    = excluded.updated_at
            """,
            (source, query_key, now, json.dumps(checkpoint), last_error, now),
        )


# ---------------------------------------------------------------------------
# fetch_runs


def start_fetch_run(conn: sqlite3.Connection, source: str) -> int:
    now = utcnow_iso()
    cur = conn.execute(
        "INSERT INTO fetch_runs (source, started_at, status) VALUES (?, ?, ?)",
        (source, now, "running"),
    )
    return int(cur.lastrowid or 0)


def finish_fetch_run(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    status: str,
    inserted: int,
    updated: int,
    skipped: int,
    failed: int,
    note: Optional[str] = None,
) -> None:
    conn.execute(
        """
        UPDATE fetch_runs
           SET finished_at = ?, status = ?, inserted = ?, updated = ?,
               skipped = ?, failed = ?, note = ?
         WHERE id = ?
        """,
        (
            utcnow_iso(),
            status,
            inserted,
            updated,
            skipped,
            failed,
            note,
            run_id,
        ),
    )


def mark_stale_fetch_runs_interrupted(conn: sqlite3.Connection) -> None:
    """On startup, any still-running fetch_runs from a crashed process become 'interrupted'."""
    conn.execute(
        "UPDATE fetch_runs SET status='interrupted', finished_at = COALESCE(finished_at, ?) WHERE status='running'",
        (utcnow_iso(),),
    )


# ---------------------------------------------------------------------------
# crossref_enrichment


def get_crossref_row(
    conn: sqlite3.Connection, paper_id: int
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM crossref_enrichment WHERE paper_id = ?", (paper_id,)
    ).fetchone()


def upsert_crossref_enrichment(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    doi: Optional[str],
    work_url: Optional[str],
    member: Optional[str],
    publisher: Optional[str],
    container_title: Optional[str],
    type_: Optional[str],
    published_date: Optional[str],
    crossref_indexed_at: Optional[str],
    input_hash: str,
    status: str,
    note: Optional[str] = None,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO crossref_enrichment (
                paper_id, doi, work_url, member, publisher, container_title,
                type, published_date, crossref_indexed_at, enriched_at,
                input_hash, status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                doi                 = excluded.doi,
                work_url            = excluded.work_url,
                member              = excluded.member,
                publisher           = excluded.publisher,
                container_title     = excluded.container_title,
                type                = excluded.type,
                published_date      = excluded.published_date,
                crossref_indexed_at = excluded.crossref_indexed_at,
                enriched_at         = excluded.enriched_at,
                input_hash          = excluded.input_hash,
                status              = excluded.status,
                note                = excluded.note
            """,
            (
                paper_id,
                doi,
                work_url,
                member,
                publisher,
                container_title,
                type_,
                published_date,
                crossref_indexed_at,
                now,
                input_hash,
                status,
                note,
            ),
        )


def load_crossref_by_paper_ids(
    conn: sqlite3.Connection, paper_ids: Iterable[int]
) -> dict[int, sqlite3.Row]:
    ids = list(paper_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT * FROM crossref_enrichment WHERE paper_id IN ({placeholders})",
        ids,
    ).fetchall()
    return {r["paper_id"]: r for r in rows}


# ---------------------------------------------------------------------------
# openalex_enrichment


def get_openalex_row(
    conn: sqlite3.Connection, paper_id: int
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM openalex_enrichment WHERE paper_id = ?", (paper_id,)
    ).fetchone()


def upsert_openalex_enrichment(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    openalex_id: Optional[str],
    doi: Optional[str],
    work_url: Optional[str],
    venue_name: Optional[str],
    publisher: Optional[str],
    type_: Optional[str],
    year: Optional[int],
    input_hash: str,
    status: str,
    note: Optional[str] = None,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO openalex_enrichment (
                paper_id, openalex_id, doi, work_url, venue_name, publisher,
                type, year, enriched_at, input_hash, status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                openalex_id = excluded.openalex_id,
                doi         = excluded.doi,
                work_url    = excluded.work_url,
                venue_name  = excluded.venue_name,
                publisher   = excluded.publisher,
                type        = excluded.type,
                year        = excluded.year,
                enriched_at = excluded.enriched_at,
                input_hash  = excluded.input_hash,
                status      = excluded.status,
                note        = excluded.note
            """,
            (
                paper_id,
                openalex_id,
                doi,
                work_url,
                venue_name,
                publisher,
                type_,
                year,
                now,
                input_hash,
                status,
                note,
            ),
        )


def load_openalex_by_paper_ids(
    conn: sqlite3.Connection, paper_ids: Iterable[int]
) -> dict[int, sqlite3.Row]:
    ids = list(paper_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT * FROM openalex_enrichment WHERE paper_id IN ({placeholders})",
        ids,
    ).fetchall()
    return {r["paper_id"]: r for r in rows}


# ---------------------------------------------------------------------------
# arxiv_enrichment (title-search)


def get_arxiv_enrichment_row(
    conn: sqlite3.Connection, paper_id: int
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM arxiv_enrichment WHERE paper_id = ?", (paper_id,)
    ).fetchone()


def upsert_arxiv_enrichment(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    arxiv_id: Optional[str],
    published_date: Optional[str],
    pdf_url: Optional[str],
    input_hash: str,
    status: str,
    note: Optional[str] = None,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO arxiv_enrichment (
                paper_id, arxiv_id, published_date, pdf_url,
                enriched_at, input_hash, status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                arxiv_id       = excluded.arxiv_id,
                published_date = excluded.published_date,
                pdf_url        = excluded.pdf_url,
                enriched_at    = excluded.enriched_at,
                input_hash     = excluded.input_hash,
                status         = excluded.status,
                note           = excluded.note
            """,
            (
                paper_id,
                arxiv_id,
                published_date,
                pdf_url,
                now,
                input_hash,
                status,
                note,
            ),
        )


def load_arxiv_enrichment_by_paper_ids(
    conn: sqlite3.Connection, paper_ids: Iterable[int]
) -> dict[int, sqlite3.Row]:
    ids = list(paper_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT * FROM arxiv_enrichment WHERE paper_id IN ({placeholders})",
        ids,
    ).fetchall()
    return {r["paper_id"]: r for r in rows}


# ---------------------------------------------------------------------------
# acm_index


def get_acm_row(conn: sqlite3.Connection, paper_id: int) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM acm_index WHERE paper_id = ?", (paper_id,)
    ).fetchone()


def upsert_acm_index(
    conn: sqlite3.Connection,
    *,
    paper_id: int,
    doi: Optional[str],
    acm_doi_url: Optional[str],
    acm_dl_url: Optional[str],
    acm_article_id: Optional[str],
    source_dblp_key: Optional[str],
    crossref_verified: bool,
    input_hash: str,
    status: str,
    reason: Optional[str] = None,
) -> None:
    now = utcnow_iso()
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO acm_index (
                paper_id, doi, acm_doi_url, acm_dl_url, acm_article_id,
                source_dblp_key, crossref_verified, input_hash, indexed_at,
                status, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                doi               = excluded.doi,
                acm_doi_url       = excluded.acm_doi_url,
                acm_dl_url        = excluded.acm_dl_url,
                acm_article_id    = excluded.acm_article_id,
                source_dblp_key   = excluded.source_dblp_key,
                crossref_verified = excluded.crossref_verified,
                input_hash        = excluded.input_hash,
                indexed_at        = excluded.indexed_at,
                status            = excluded.status,
                reason            = excluded.reason
            """,
            (
                paper_id,
                doi,
                acm_doi_url,
                acm_dl_url,
                acm_article_id,
                source_dblp_key,
                1 if crossref_verified else 0,
                input_hash,
                now,
                status,
                reason,
            ),
        )


def load_acm_by_paper_ids(
    conn: sqlite3.Connection, paper_ids: Iterable[int]
) -> dict[int, sqlite3.Row]:
    ids = list(paper_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT * FROM acm_index WHERE paper_id IN ({placeholders})", ids
    ).fetchall()
    return {r["paper_id"]: r for r in rows}


# ---------------------------------------------------------------------------
# stats helpers (used by `plp stats`)


def stats(
    conn: sqlite3.Connection,
    *,
    paper_ids: Optional[Iterable[int]] = None,
) -> dict[str, Any]:
    """Return stats for the whole corpus (default) or a filtered subset.

    ``paper_ids`` lets callers scope stats to a view-mode result set.
    """
    if paper_ids is not None:
        ids = list(paper_ids)
        if not ids:
            return _empty_stats()
        placeholders = ",".join("?" * len(ids))
        where_paper = f" WHERE id IN ({placeholders})"
        args: tuple = tuple(ids)
    else:
        where_paper = ""
        args = ()

    total = conn.execute(
        f"SELECT COUNT(*) FROM papers{where_paper}", args
    ).fetchone()[0]
    classified = conn.execute(
        f"SELECT COUNT(*) FROM papers{where_paper}"
        f" {'AND' if args else 'WHERE'} topic IS NOT NULL AND topic != 'uncategorized'",
        args,
    ).fetchone()[0]
    unclassified = conn.execute(
        f"SELECT COUNT(*) FROM papers{where_paper}"
        f" {'AND' if args else 'WHERE'} (topic IS NULL OR topic = 'uncategorized')",
        args,
    ).fetchone()[0]
    class_failed = conn.execute(
        f"SELECT COUNT(*) FROM papers{where_paper}"
        f" {'AND' if args else 'WHERE'} classification_error IS NOT NULL",
        args,
    ).fetchone()[0]
    by_topic_rows = conn.execute(
        f"SELECT topic, COUNT(*) AS n FROM papers{where_paper}"
        f" {'AND' if args else 'WHERE'} topic IS NOT NULL GROUP BY topic ORDER BY n DESC",
        args,
    ).fetchall()
    src_rows = conn.execute(
        f"SELECT sources FROM papers{where_paper}", args
    ).fetchall()
    source_counts: dict[str, int] = {}
    for r in src_rows:
        for s in _json_load_list(r["sources"]):
            source_counts[s] = source_counts.get(s, 0) + 1

    def _count_enriched(table: str) -> int:
        if args:
            return conn.execute(
                f"SELECT COUNT(*) FROM {table} "
                f"WHERE status='enriched' AND paper_id IN ({placeholders})",
                args,
            ).fetchone()[0]
        return conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE status='enriched'"
        ).fetchone()[0]

    crossref_total = _count_enriched("crossref_enrichment")
    openalex_total = _count_enriched("openalex_enrichment")
    arxiv_enrich_total = _count_enriched("arxiv_enrichment")
    if args:
        acm_total = conn.execute(
            f"SELECT COUNT(*) FROM acm_index "
            f"WHERE status='indexed' AND paper_id IN ({placeholders})",
            args,
        ).fetchone()[0]
    else:
        acm_total = conn.execute(
            "SELECT COUNT(*) FROM acm_index WHERE status='indexed'"
        ).fetchone()[0]

    # Abstracts broken down by provenance — useful to see which
    # enricher is actually moving the needle.
    abs_by_source_sql = (
        "SELECT abstract_source, COUNT(*) AS n FROM papers "
        f"{where_paper} "
        f"{'AND' if args else 'WHERE'} abstract IS NOT NULL "
        "GROUP BY abstract_source"
    )
    abs_by_source = {
        (r["abstract_source"] or "unknown"): r["n"]
        for r in conn.execute(abs_by_source_sql, args).fetchall()
    }

    cache_rows = conn.execute(
        "SELECT COUNT(*) AS n, SUM(CASE WHEN expires_at > ? THEN 1 ELSE 0 END) AS fresh FROM request_cache",
        (utcnow_iso(),),
    ).fetchone()

    return {
        "papers": total,
        "classified": classified,
        "unclassified": unclassified,
        "classification_failed": class_failed,
        "crossref_enriched": crossref_total,
        "openalex_enriched": openalex_total,
        "arxiv_enriched": arxiv_enrich_total,
        "acm_indexed": acm_total,
        "abstracts_by_source": abs_by_source,
        "by_topic": {r["topic"]: r["n"] for r in by_topic_rows},
        "by_source": source_counts,
        "cache_total": cache_rows["n"] or 0,
        "cache_fresh": cache_rows["fresh"] or 0,
    }


def dblp_dump_status(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return a summary of the DBLP dump / ingestion state."""
    dump = load_source_checkpoint(conn, "dblp", "dump")
    ingestion = load_source_checkpoint(conn, "dblp", "ingestion")
    dump_path = dump.get("path") if dump else None
    dump_exists = bool(dump_path) and Path(dump_path).exists() if dump_path else False
    dblp_papers = conn.execute(
        "SELECT COUNT(*) FROM papers WHERE sources LIKE '%\"dblp\"%'"
    ).fetchone()[0]
    return {
        "dump_exists": dump_exists,
        "dump_path": dump_path,
        "dump_size": dump.get("size") if dump else None,
        "dump_sha256": (dump.get("sha256") or "")[:16] if dump else None,
        "dump_etag": dump.get("etag") if dump else None,
        "downloaded_at": dump.get("downloaded_at") if dump else None,
        "checked_at": dump.get("checked_at") if dump else None,
        "ingestion_hash": (ingestion.get("hash") or "")[:16] if ingestion else None,
        "ingested_count": ingestion.get("papers_ingested") if ingestion else None,
        "ingested_at": ingestion.get("completed_at") if ingestion else None,
        "papers_in_db": dblp_papers,
    }


def _empty_stats() -> dict[str, Any]:
    return {
        "papers": 0,
        "classified": 0,
        "unclassified": 0,
        "classification_failed": 0,
        "crossref_enriched": 0,
        "openalex_enriched": 0,
        "arxiv_enriched": 0,
        "acm_indexed": 0,
        "abstracts_by_source": {},
        "by_topic": {},
        "by_source": {},
        "cache_total": 0,
        "cache_fresh": 0,
    }
