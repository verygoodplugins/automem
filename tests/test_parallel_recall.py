"""Candidate retrieval may overlap. Ranking and state handling stay ordered."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import pytest
from flask import request

import app
import automem.api.recall as recall
from tests.support.fake_graph import FakeGraph


def _recall(params, vector_search, **kwargs):
    logger = Mock()
    with app.app.test_request_context("/recall", query_string=params):
        response = recall.handle_recall(
            get_memory_graph=FakeGraph,
            get_qdrant_client=object,
            normalize_tag_list=lambda value: value if isinstance(value, list) else [],
            normalize_timestamp=lambda value: value,
            parse_time_expression=lambda value: (None, None),
            extract_keywords=lambda text: text.split(),
            compute_metadata_score=lambda row, *_: (row["score"], {}),
            result_passes_filters=lambda *_: True,
            graph_keyword_search=lambda *_args, **_kwargs: [],
            vector_search=vector_search,
            vector_filter_only_tag_search=lambda *_args, **_kwargs: [],
            recall_max_limit=50,
            logger=logger,
            **kwargs,
        )
    payload = response.get_json()
    payload.pop("query_time_ms")
    return payload, logger.info.call_args.kwargs["extra"]


def _hit(key, score):
    return {"id": key, "memory": {"id": key, "content": key}, "score": score}


@pytest.fixture
def workers(monkeypatch):
    with ThreadPoolExecutor(max_workers=3) as pool:
        monkeypatch.setattr(recall, "_query_pool", pool)
        monkeypatch.setattr(recall, "RECALL_QUERY_WORKERS", 3)
        yield


def test_parallel_matches_serial_with_ties_duplicates_and_out_of_order_reads(workers, monkeypatch):
    owner = get_ident()
    params = {"queries": ["alpha", "beta", "gamma", "delta"], "limit": 5}
    ready = Barrier(3, timeout=5)
    last_read = Event()
    ranked = []

    def search(_client, _graph, query, *_):
        assert request.args["limit"] == "5"
        if recall.RECALL_QUERY_WORKERS == 3 and query != "delta":
            ready.wait()
            if query == "gamma":
                last_read.set()
            else:
                assert last_read.wait(5)
        return [_hit(query, 0.8), _hit("shared", 0.95 if query == "beta" else 0.7)]

    def originals(_graph, query, *args, **kwargs):
        assert get_ident() == owner
        ranked.append(query)
        return []

    parallel, stats = _recall(params, search, original_text_search=originals)
    assert ranked == params["queries"]
    assert stats["query_count"] == 4
    assert stats["max_vector_ms"] >= 0
    assert stats["max_metadata_ms"] == 0
    monkeypatch.setattr(recall, "RECALL_QUERY_WORKERS", 1)
    serial, _ = _recall(params, search, original_text_search=originals)
    assert parallel == serial
    assert [row["id"] for row in parallel["results"]] == ["shared", *params["queries"]]


def test_single_query_stays_on_request_thread(monkeypatch):
    owner = get_ident()
    pool = Mock()
    monkeypatch.setattr(recall, "_query_pool", pool)

    def search(*args):
        assert get_ident() == owner
        return [_hit("one", 0.9)]

    result, _ = _recall({"query": "alpha"}, search)
    assert result["results"][0]["id"] == "one"
    pool.submit.assert_not_called()


def test_failed_batch_drains_reads_and_does_not_schedule_later_queries(workers):
    started = Barrier(3, timeout=5)
    finished = set()

    def search(_client, _graph, query, *_):
        started.wait()
        if query == "alpha":
            raise ValueError("invalid embedding")
        finished.add(query)
        return []

    with pytest.raises(ValueError, match="invalid embedding"):
        _recall({"queries": ["alpha", "beta", "gamma", "delta"]}, search)
    assert finished == {"beta", "gamma"}


def test_slow_batch_does_not_queue_an_unrelated_request(workers):
    saturated = Barrier(4, timeout=5)
    release = Event()
    owner = get_ident()

    def slow(query):
        saturated.wait()
        assert release.wait(5)
        return query

    def fast(query):
        assert get_ident() == owner
        return query

    with ThreadPoolExecutor(max_workers=1) as client:
        pending = client.submit(list, recall._load_in_order(["a", "b", "c"], slow))
        try:
            saturated.wait()
            assert list(recall._load_in_order(["d", "e"], fast)) == ["d", "e"]
        finally:
            release.set()
        assert pending.result() == ["a", "b", "c"]
