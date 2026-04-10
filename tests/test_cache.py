import time

import pytest

from plp import db
from plp.cache import RequestCache, make_key
from plp.config import CacheConfig


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "test.sqlite")
    yield c
    c.close()


def test_cache_key_stable_with_param_order():
    k1 = make_key("arxiv", "query", {"a": 1, "b": 2})
    k2 = make_key("arxiv", "query", {"b": 2, "a": 1})
    assert k1 == k2


def test_cache_key_differs_by_source():
    assert make_key("arxiv", "q", {"x": 1}) != make_key("dblp", "q", {"x": 1})


def test_cache_put_and_get(conn):
    rc = RequestCache(conn, CacheConfig())
    params = {"q": "foo"}
    assert rc.get(source="arxiv", endpoint="query", params=params) is None
    rc.put(
        source="arxiv",
        endpoint="query",
        params=params,
        body="<xml/>",
        status_code=200,
        is_empty=False,
    )
    hit = rc.get(source="arxiv", endpoint="query", params=params)
    assert hit is not None
    assert hit.body == "<xml/>"


def test_cache_bypass(conn):
    rc = RequestCache(conn, CacheConfig())
    params = {"q": "foo"}
    rc.put(
        source="arxiv",
        endpoint="query",
        params=params,
        body="cached",
        status_code=200,
        is_empty=False,
    )
    assert (
        rc.get(source="arxiv", endpoint="query", params=params, bypass=True) is None
    )


def test_empty_ttl_is_short(conn):
    cfg = CacheConfig(recent_ttl_seconds=3600, empty_ttl_seconds=0)
    rc = RequestCache(conn, cfg)
    params = {"q": "x"}
    rc.put(
        source="arxiv",
        endpoint="query",
        params=params,
        body="",
        status_code=200,
        is_empty=True,
    )
    # empty_ttl_seconds=0 means the entry is already expired.
    time.sleep(1.1)
    assert rc.get(source="arxiv", endpoint="query", params=params) is None


def test_clear_scoped_to_source(conn):
    rc = RequestCache(conn, CacheConfig())
    rc.put(source="arxiv", endpoint="q", params={"a": 1}, body="1", status_code=200, is_empty=False)
    rc.put(source="dblp", endpoint="q", params={"b": 2}, body="2", status_code=200, is_empty=False)
    n = rc.clear("arxiv")
    assert n == 1
    assert rc.get(source="dblp", endpoint="q", params={"b": 2}) is not None
