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


def test_metadata_scan_overlaps_vector_search_but_upgrades_in_order(workers, monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    overlap = Barrier(2, timeout=5)
    owner = get_ident()
    calls = []

    def scan(_graph, query, *_, prefetch=False):
        assert request.args["query"] == query == "blue ocean"
        calls.append(query)
        if recall.RECALL_QUERY_WORKERS > 1:
            assert get_ident() != owner
            overlap.wait()
        else:
            assert get_ident() == owner
        rows = [
            ({"id": key, "content": key, "metadata": {"project": "blue-ocean"}},)
            for key in ["shared", "extra"]
        ]
        if prefetch:
            _graph.memories.update({r[0]["id"]: r[0] for r in rows})
            return [
                (i, key, None, data["metadata"], 1)
                for i, (key, data) in enumerate(_graph.memories.items())
            ]
        return rows

    def search(*args):
        assert get_ident() == owner
        if recall.RECALL_QUERY_WORKERS > 1:
            overlap.wait()
        return [_hit("shared", 0.1)]

    def relations(_graph, key):
        assert get_ident() == owner
        return []

    monkeypatch.setattr(helpers, "_metadata_rows", scan)
    monkeypatch.setattr(helpers, "_serialize_node", dict)
    monkeypatch.setattr(helpers, "_fetch_relations", relations)
    monkeypatch.setattr(recall, "_metadata_rows", scan)
    monkeypatch.setattr(recall, "RECALL_METADATA_SEARCH_ENABLED", True)
    params = {"query": "blue ocean", "limit": 2, "current_only": "false"}
    parallel, _ = _recall(params, search, metadata_keyword_search=helpers._metadata_keyword_search)
    assert calls == ["blue ocean"]
    assert {row["id"] for row in parallel["results"]} == {"shared", "extra"}
    shared = next(row for row in parallel["results"] if row["id"] == "shared")
    assert shared["match_type"] == "metadata"
    monkeypatch.setattr(recall, "RECALL_QUERY_WORKERS", 1)
    serial, _ = _recall(params, search, metadata_keyword_search=helpers._metadata_keyword_search)
    assert parallel == serial
    assert len(calls) == 2


def test_failed_search_releases_metadata_slot(workers, monkeypatch):
    started = Event()
    finished = Event()

    def scan(*args, **kwargs):
        started.set()
        finished.set()
        return []

    def fail(*args):
        assert started.wait(5)
        raise ValueError("provider failed")

    monkeypatch.setattr(recall, "_metadata_rows", scan)
    monkeypatch.setattr(recall, "RECALL_METADATA_SEARCH_ENABLED", True)
    with pytest.raises(ValueError, match="provider failed"):
        _recall(
            {"query": "blue ocean"}, fail, metadata_keyword_search=recall._metadata_keyword_search
        )
    assert finished.is_set()
    assert not recall._metadata_slot.locked()


def test_busy_metadata_slot_uses_inline_scan_once(workers, monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    owner = get_ident()
    calls = []

    def scan(*args, **kwargs):
        calls.append(get_ident())
        return []

    monkeypatch.setattr(recall, "RECALL_METADATA_SEARCH_ENABLED", True)
    monkeypatch.setattr(helpers, "_metadata_rows", scan)
    monkeypatch.setattr(recall, "_metadata_rows", scan)
    with recall._metadata_slot:
        _recall(
            {"query": "blue ocean"},
            lambda *_: [],
            metadata_keyword_search=helpers._metadata_keyword_search,
        )
    assert calls == [owner]


def test_metadata_overlap_does_not_return_deleted_or_edited_content(workers, monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    captured = Event()
    stored = {
        key: {"id": key, "content": "old " + key, "metadata": {"project": "blue-ocean"}}
        for key in ["deleted", "edited", "retagged"]
    }

    def query(graph, statement, params=None, **kwargs):
        if "metadata_text" in statement:
            rows = [
                (
                    (i, key, None, data["metadata"], 1)
                    if "RETURN id(m)" in statement
                    else (dict(data), 1)
                )
                for i, (key, data) in enumerate(stored.items())
                if data["metadata"]["project"] == "blue-ocean"
            ]
            captured.set()
        elif "WHERE id(m) = node_id" in statement:
            rows = list(enumerate(stored.values()))
        else:
            rows = []
        return Mock(result_set=rows)

    def search(*args):
        assert captured.wait(5)
        stored["replacement"] = {
            "id": "replacement",
            "content": "new match",
            "metadata": {"project": "blue-ocean"},
        }
        del stored["deleted"]
        stored["edited"]["content"] = "new text"
        stored["retagged"]["metadata"] = {"project": "forest"}
        return []

    monkeypatch.setattr(FakeGraph, "query", query)
    monkeypatch.setattr(recall, "RECALL_METADATA_SEARCH_ENABLED", True)
    monkeypatch.setattr(helpers, "_serialize_node", dict)
    monkeypatch.setattr(helpers, "_fetch_relations", lambda *_: [])
    result, _ = _recall(
        {"query": "blue ocean"}, search, metadata_keyword_search=helpers._metadata_keyword_search
    )
    assert {row["memory"]["content"] for row in result["results"]} == {"new text", "new match"}
