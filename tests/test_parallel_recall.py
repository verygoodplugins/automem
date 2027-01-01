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
            get_memory_graph=kwargs.pop("get_memory_graph", FakeGraph),
            get_qdrant_client=object,
            normalize_tag_list=lambda value: value if isinstance(value, list) else [],
            normalize_timestamp=lambda value: value,
            parse_time_expression=lambda value: (None, None),
            extract_keywords=lambda text: text.split(),
            compute_metadata_score=lambda row, *_: (row["score"], {}),
            result_passes_filters=lambda *_: True,
            graph_keyword_search=kwargs.pop("graph_keyword_search", lambda *_args, **_kwargs: []),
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
        elif "RETURN collect([source_id" in statement:
            rows = [[[]]]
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


def test_recall_timing_tracks_parallel_and_busy_batches(workers):
    params = {"queries": ["red apple", "green pear"], "limit": 1}

    def search(*args):
        return [_hit("shared", 0.9)]

    parallel, stats = _recall(params, search, original_text_search=lambda *a, **k: [])
    assert "phase_ms" not in parallel and "work" not in parallel
    work = stats["work"]
    assert work["worker_wait_count"] == 2
    assert 0 <= work["worker_wait_max_ms"] <= work["worker_wait_ms"]
    assert work["candidate_count"] == work["score_count"] == work["original_text_count"] == 2
    assert work["dedupe_count"] == 3
    assert sum(stats["phase_ms"].values()) == pytest.approx(stats["latency_ms"], abs=0.07)
    with recall._pool_available:
        serial, stats = _recall(params, search, original_text_search=lambda *a, **k: [])
    assert stats["work"]["busy_batches"] == 1
    assert "worker_wait_count" not in stats["work"]
    assert serial == parallel


@pytest.mark.parametrize("queries", [["blue ocean"], ["blue ocean", "green forest"]])
def test_recall_timing_counts_metadata_timeouts_inside_successful_requests(
    workers, monkeypatch, queries
):
    from automem.search import runtime_recall_helpers as helpers

    original = FakeGraph.query

    def fail_scan(graph, statement, *args, **kwargs):
        if "metadata_text" in statement:
            raise RuntimeError("Query timed out: PRIVATE_VALUE")
        return original(graph, statement, *args, **kwargs)

    monkeypatch.setattr(FakeGraph, "query", fail_scan)
    monkeypatch.setattr(helpers, "_logger", Mock())
    monkeypatch.setattr(recall, "RECALL_METADATA_SEARCH_ENABLED", True)
    params = {"query": queries[0]} if len(queries) == 1 else {"queries": queries}
    result, stats = _recall(
        params,
        lambda *_: [_hit("vector", 0.9)],
        metadata_keyword_search=helpers._metadata_keyword_search,
    )
    assert result["results"][0]["id"] == "vector"
    assert "PRIVATE_VALUE" not in str(stats)
    work = stats["work"]
    assert work["metadata_scan_count"] == len(queries)
    assert work["metadata_errors"] == work["metadata_timeouts"] == len(queries)
    assert work.get("prefetch_wait_count", 0) == int(len(queries) == 1)
    assert recall.timing.active() is None


def test_recall_timing_isolated_after_error_and_during_concurrent_recall():
    ready = Barrier(2, timeout=5)

    def call(failing):
        def read(*args):
            if failing:
                recall.timing.graph_failure("keyword", ValueError("unavailable"))
            ready.wait()
            return []

        return _recall({"query": "parallel"}, read)[1]["work"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(call, [True, False])
    assert first["keyword_errors"] == 1 and "keyword_timeouts" not in first
    assert "keyword_errors" not in second
    with pytest.raises(RuntimeError):
        _recall({"query": "failure"}, Mock(side_effect=RuntimeError()))
    assert recall.timing.active() is None


@pytest.mark.parametrize("query", ["*", "", "blue ocean"])
def test_graph_timeout_counted_for_trending_and_keyword_reads(query, monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    graph = Mock()
    graph.query.side_effect = TimeoutError()
    monkeypatch.setattr(helpers, "_logger", Mock())
    with app.app.test_request_context("/recall"), recall.timing.collect():
        assert helpers._graph_keyword_search(graph, query, 5, set()) == []
        work = recall.timing.current().fields()["work"]
    graph.query.assert_called_once()
    assert work["keyword_count"] == work["keyword_timeouts"] == work["keyword_errors"] == 1


def test_primary_state_is_checked_after_pagination_and_score_filter(monkeypatch):
    checks = []
    replaced = False

    def replacements(graph, ids, now, logger):
        checks.append(set(ids))
        if replaced and "old" in ids:
            return {"old": {"id": "current", "content": "current"}}
        return {}

    def originals(*args, candidate_filter, **kwargs):
        nonlocal replaced
        page = candidate_filter([_hit("one", 0.6)])
        # A concurrent write supersedes a pending hit during the final empty page.
        replaced = True
        return page

    monkeypatch.setattr(recall, "_active_replacements_for_memories", replacements)
    result, _ = _recall(
        {"query": "blue ocean", "limit": 5, "min_score": 0.5, "adaptive_floor": "false"},
        lambda *_: [_hit("old", 0.9), _hit("excluded", 0.1)],
        original_text_search=originals,
    )
    assert {v["id"] for v in result["results"]} == {"current", "one"}
    assert checks == [{"one"}, {"old"}]


def test_enrichment_skip_requires_positive_graph_evidence(monkeypatch):
    graph = FakeGraph()
    for key in ("done", "enriched", "fresh"):
        graph.memories[key] = {"id": key, "summary": "stored", key: True}
    graph.memories["done"]["processed"] = True

    def search(*args):
        hits = [_hit(key, 0.9) for key in ("done", "enriched", "fresh", "missing")]
        hits[0]["memory"]["summary"] = "keep this"
        return hits

    calls = []
    result, stats = _recall(
        {"query": "blue ocean", "state_mode": "history"},
        search,
        get_memory_graph=lambda: graph,
        jit_enrich_fn=lambda key, _: calls.append(key),
    )
    assert sorted(calls) == ["fresh", "missing"]
    memories = {r["id"]: r["memory"] for r in result["results"]}
    assert memories["done"]["summary"] == "keep this"
    assert memories["enriched"]["summary"] == "stored"
    assert "processed" not in memories["done"]
    assert stats["work"]["enrichment_skipped"] == 2
    assert len([q for q, _ in graph.queries if "m.processed" in q]) == 1

    monkeypatch.setattr(graph, "query", Mock(side_effect=TimeoutError()))
    calls.clear()
    _recall(
        {"query": "blue ocean", "state_mode": "history"},
        search,
        get_memory_graph=lambda: graph,
        jit_enrich_fn=lambda key, _: calls.append(key),
    )
    assert sorted(calls) == ["done", "enriched", "fresh", "missing"]


def test_batch_relationships_preserve_sources_and_retry_failed_reads(monkeypatch):
    from automem.search import runtime_recall_helpers as helpers
    from automem.search.runtime_relations import fetch_relations_batch

    graph = Mock()
    edges = [
        ["two", "RELATES_TO", 0.3, None, {"id": "c"}],
        ["one", "RELATES_TO", 0.8, None, {"id": "a"}],
        ["one", "RELATES_TO", 0.6, None, {"id": "b"}],
    ]
    graph.query.return_value.result_set = [[edges]]
    grouped = fetch_relations_batch(graph, ["one", "two", "zero"], 2, dict, dict)
    assert graph.query.call_args.args[1] == {"ids": ["one", "two", "zero"], "limit": 2}
    assert [r["memory"]["id"] for r in grouped["one"]] == ["a", "b"]
    assert len(grouped["two"]) == 1
    assert grouped["zero"] == []

    rows = [
        {"id": "one", "source": "qdrant", "match_type": "vector"},
        {"id": "two", "_hydrate_original_text_relations": True},
        {"id": "keep", "source": "qdrant", "match_type": "vector", "relations": ["existing"]},
    ]
    monkeypatch.setattr(helpers, "_fetch_relations", lambda graph, key: grouped[key])
    batch = Mock(side_effect=TimeoutError())
    helpers._hydrate_vector_relations(graph, rows, Mock(), batch)
    batch.assert_called_once_with(graph, ["one", "two"])
    assert [row["relations"] for row in rows] == [grouped["one"], grouped["two"], ["existing"]]
    assert "_hydrate_original_text_relations" not in rows[1]


@pytest.mark.parametrize("query", ["*", "falcon", "a"])
def test_graph_candidate_relations_loaded_once_before_ranking(monkeypatch, query):
    from automem.search import runtime_recall_helpers as helpers

    graph = FakeGraph()
    original = graph.query

    def read(statement, params=None):
        if "ORDER BY m.importance DESC" in statement or "RETURN m, score" in statement:
            return Mock(
                result_set=[
                    [{"id": key, "content": f"falcon {key}", "importance": 0.6}, 3]
                    for key in ["one", "one", None, "two"]
                ]
            )
        return original(statement, params)

    monkeypatch.setattr(graph, "query", read)
    monkeypatch.setattr(helpers, "_serialize_node", dict)
    monkeypatch.setattr(helpers, "_extract_keywords", lambda text: [text] if len(text) > 1 else [])
    single = Mock(return_value=[])
    monkeypatch.setattr(helpers, "_fetch_relations", single)
    batch = Mock(return_value={"two": [], "one": []})
    result, _ = _recall(
        {"query": query, "limit": 5, "current_only": "false"},
        lambda *args: [],
        get_memory_graph=lambda: graph,
        graph_keyword_search=helpers._graph_keyword_search,
        batch_relations=batch,
    )
    batch.assert_called_once_with(graph, ["one", "two"])
    single.assert_not_called()
    assert {row["id"] for row in result["results"]} == {"one", "two"}


@pytest.mark.parametrize("failed", [True, False])
def test_keyword_batch_keeps_seen_ids_and_order_on_fallback(monkeypatch, failed):
    from automem.search import runtime_recall_helpers as helpers

    graph = Mock()
    graph.query.return_value.result_set = [[{"id": key}, 3] for key in ("skip", "b", "a")]
    expected = {"a": [], "b": [{"strength": 0.8}, {"strength": 0.6}]}
    single = Mock(side_effect=lambda graph, key: expected[key])
    batch = Mock(return_value=expected, side_effect=TimeoutError() if failed else None)
    monkeypatch.setattr(helpers, "_serialize_node", dict)
    monkeypatch.setattr(helpers, "_fetch_relations", single)
    seen = {"skip"}
    rows = helpers._graph_keyword_search(graph, "falcon", 5, seen, batch_relations=batch)
    batch.assert_called_once_with(graph, ["b", "a"])
    assert single.call_count == (2 if failed else 0)
    assert seen == {"skip", "a", "b"}
    assert [(row["id"], row["relations"]) for row in rows] == [("b", expected["b"]), ("a", [])]
