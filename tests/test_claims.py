"""Unit tests for the lease-based per-paper claim helpers."""

from __future__ import annotations

import time
import uuid

import pytest

from plp import db
from plp.models import PaperRecord


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "claims.sqlite")
    yield c
    c.close()


def _insert(conn, title="A paper", doi="10.1/x"):
    rec = PaperRecord(title=title, year=2024, doi=doi, sources=["t"])
    pid, _ = db.upsert_paper(conn, rec)
    return pid


# ---------------------------------------------------------------------------
# classify claim


def test_classify_claim_first_caller_wins(conn):
    pid = _insert(conn)
    t1 = uuid.uuid4().hex
    t2 = uuid.uuid4().hex
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t1, lease_seconds=60
    )
    # Second caller can't steal an unexpired claim.
    assert not db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t2, lease_seconds=60
    )


def test_classify_claim_release_allows_reclaim(conn):
    pid = _insert(conn)
    t1 = uuid.uuid4().hex
    t2 = uuid.uuid4().hex
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t1, lease_seconds=60
    )
    db.release_classify_claim(conn, paper_id=pid, token=t1)
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t2, lease_seconds=60
    )


def test_classify_claim_expired_lease_reclaimable(conn):
    pid = _insert(conn)
    t1 = uuid.uuid4().hex
    # Sub-second lease forces quick expiry.
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t1, lease_seconds=1
    )
    time.sleep(1.1)
    t2 = uuid.uuid4().hex
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t2, lease_seconds=60
    )
    # The new token should now be stored.
    row = conn.execute(
        "SELECT classify_claim_token FROM papers WHERE id=?", (pid,)
    ).fetchone()
    assert row["classify_claim_token"] == t2


def test_classify_claim_release_with_wrong_token_is_noop(conn):
    pid = _insert(conn)
    t1 = uuid.uuid4().hex
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=t1, lease_seconds=60
    )
    # An impostor tries to release; must not drop the real owner's claim.
    db.release_classify_claim(conn, paper_id=pid, token="not-my-token")
    assert not db.try_acquire_classify_claim(
        conn, paper_id=pid, token="impostor", lease_seconds=60
    )
    # Owner can still release.
    db.release_classify_claim(conn, paper_id=pid, token=t1)
    row = conn.execute(
        "SELECT classify_claim_token FROM papers WHERE id=?", (pid,)
    ).fetchone()
    assert row["classify_claim_token"] is None


# ---------------------------------------------------------------------------
# enrich claim


def test_enrich_claim_independent_from_classify(conn):
    pid = _insert(conn)
    ct = uuid.uuid4().hex
    et = uuid.uuid4().hex
    # Holding the classify claim must not block the enrich claim.
    assert db.try_acquire_classify_claim(
        conn, paper_id=pid, token=ct, lease_seconds=60
    )
    assert db.try_acquire_enrich_claim(
        conn, paper_id=pid, token=et, lease_seconds=60
    )


def test_enrich_claim_expired_lease_reclaimable(conn):
    pid = _insert(conn)
    assert db.try_acquire_enrich_claim(
        conn, paper_id=pid, token="a", lease_seconds=1
    )
    time.sleep(1.1)
    assert db.try_acquire_enrich_claim(
        conn, paper_id=pid, token="b", lease_seconds=60
    )


# ---------------------------------------------------------------------------
# concurrent claim race (threads)


def test_classify_claim_race_only_one_wins(conn, tmp_path):
    """Spin up N threads against the same paper and assert exactly one
    wins the claim. This exercises the SQLite atomic-UPDATE contract.
    """
    import threading

    pid = _insert(conn)
    N = 10
    winners = []
    lock = threading.Lock()
    db_path = tmp_path / "claims.sqlite"

    def _worker():
        wc = db.open_worker_connection(db_path)
        try:
            token = uuid.uuid4().hex
            ok = db.try_acquire_classify_claim(
                wc, paper_id=pid, token=token, lease_seconds=60
            )
            if ok:
                with lock:
                    winners.append(token)
        finally:
            wc.close()

    threads = [threading.Thread(target=_worker) for _ in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(winners) == 1
