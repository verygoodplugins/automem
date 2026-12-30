import logging
import os
import sys
import time
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from automem.search import runtime_recall_helpers as helpers
from automem.stores import metadata_index as ix
from automem.utils.graph import _serialize_node


def result(*rows):
    return SimpleNamespace(result_set=list(rows))


def ready():
    return result([[ix.FIELD], {ix.FIELD: ["FULLTEXT"]}, "OPERATIONAL"])


@pytest.mark.parametrize("term", ["ab", "a" * 65, "a|b", "foo*", "a b"])
def test_any_unrepresentable_term_forces_scan(term):
    assert ix.needle(["orchid", term]) is None


def test_index_uses_distinct_grams_and_always_rechecks_large_values(monkeypatch):
    monkeypatch.setattr(ix, "MODE", "on")
    assert ix.projection("Foobar-FOO") == "zbar zfoo zoba zoob"
    assert ix.needle(["aaa", "novel"]) == "(zaaa) | (znov zove zvel) | zoverflow"
    assert ix.projection("x" * 33000 + "foo") == "zoverflow"
    assert ix.projection("{}") == "zempty"
    assert ix.FIELD not in _serialize_node({"id": "a", ix.FIELD: "hidden"})
    monkeypatch.setattr(ix, "MODE", "off")
    assert ix.projection("Foobar") is None


@pytest.mark.parametrize("failure", ["absent", "incomplete", "tie", "error", "conflict"])
def test_unusable_index_rescans_including_tie_at_limit(monkeypatch, failure):
    monkeypatch.setattr(ix, "MODE", "on")
    graph = Mock()
    responses = {
        "absent": [result()],
        "incomplete": [ready(), result(["gap", -1, None, None])],
        "tie": [ready(), result(["a", 1, 0.7, "2025"], ["b", 1, 0.7, "2025"])],
        "error": [ready(), TimeoutError("test")],
        "conflict": [result([["content"], {"content": ["FULLTEXT"]}, "OPERATIONAL"])],
    }
    graph.query.side_effect = responses[failure]
    scan = Mock(return_value=[["baseline", 1]])
    assert ix.search(graph, scan, "query", {"limit": 1}, ["abc"], False) == scan.return_value
    scan.assert_called_once()
    assert graph.query.call_count == len(responses[failure])


def test_success_does_not_scan_even_when_empty(monkeypatch):
    monkeypatch.setattr(ix, "MODE", "on")
    graph = Mock()
    graph.query.side_effect = [ready(), result()]
    scan = Mock()
    assert ix.search(graph, scan, "query", {"limit": 1}, ["abc"], False) == []
    scan.assert_not_called()
    assert graph.query.call_args.args[1] == {"limit": 2, "needle": "(zabc) | zoverflow"}


@pytest.mark.parametrize("path", ["equal", "different", "error"])
def test_shadow_returns_scan_and_never_logs_inputs(monkeypatch, caplog, path):
    monkeypatch.setattr(ix, "MODE", "shadow")
    monkeypatch.setattr(ix.random, "random", lambda: 0)
    queued = []
    monkeypatch.setattr(ix._pool, "submit", queued.append)
    graph = Mock()
    baseline = [[1, "private-id", "date", "private-value", 1]]
    expected = baseline[0] + [1, "date"]
    response = {
        "equal": result(expected),
        "different": result(),
        "error": TimeoutError("private-error"),
    }
    graph.query.side_effect = [ready(), response[path]]

    def search():
        return ix.search(graph, lambda: baseline, "private-query", {"limit": 5}, ["private"], True)

    with caplog.at_level(logging.INFO, logger=ix.__name__):
        assert search() is baseline
        assert search() is baseline
        assert len(queued) == 1
        graph.query.assert_not_called()
        queued.pop()()
    assert "private" not in caplog.text
    assert ("shadow_error=TimeoutError" if path == "error" else "path=" + path) in caplog.text


def test_backfill_retries_after_concurrent_edit(monkeypatch):
    monkeypatch.setattr(ix.time, "sleep", lambda s: None)
    graph = Mock()
    graph.query.side_effect = [
        ready(),
        result([{"id": ["RANGE"]}, "OPERATIONAL"]),
        result([{"id": ["RANGE"]}, "OPERATIONAL"]),
        result([[18]]),
        result([18, "old"]),
        result([0]),
        result([[18]]),
        result([18, "new"]),
        result([1]),
        result([[]]),
        result(),
    ]
    assert ix.backfill(graph) == 1
    stmt, args = graph.query.call_args_list[8].args
    assert "m.metadata = row.source" in stmt and "m.metadata_grams_v1 IS NULL" in stmt
    assert args["rows"] == [{"id": 18, "source": "new", "grams": "znew"}]


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AUTOMEM_TEST_FALKORDB_PORT"), reason="requires isolated FalkorDB"
)
def test_real_index_parity_visibility_and_resume(monkeypatch):
    if not hasattr(sys.modules.get("falkordb"), "__path__"):
        monkeypatch.delitem(sys.modules, "falkordb", raising=False)
    from falkordb import FalkorDB

    from automem.stores import graph_store

    monkeypatch.setattr(helpers, "_prepare_tag_filters", lambda x: x)
    monkeypatch.setattr(
        helpers, "_build_graph_tag_predicate", graph_store._build_graph_tag_predicate
    )
    monkeypatch.setattr(helpers, "_logger", logging.getLogger(__name__))
    g = FalkorDB(host="127.0.0.1", port=int(os.environ["AUTOMEM_TEST_FALKORDB_PORT"])).select_graph(
        "metadata_" + uuid.uuid4().hex
    )
    try:
        g.query(
            """UNWIND range(1,270) AS i CREATE (:Memory {id:toString(i),timestamp:'2024',tags:['blue'],
          importance:i, metadata:CASE WHEN i%2=0 THEN 'beaconlighthouse9' ELSE 'skyhook' END})"""
        )
        g.query("CREATE FULLTEXT INDEX FOR (m:Memory) ON (m.content)")
        monkeypatch.setattr(ix, "MODE", "on")
        assert ix.backfill(g) == 270
        assert ix.backfill(g) == 0
        for _ in range(100):
            if ix._status(g) == "OPERATIONAL":
                break
            time.sleep(0.05)
        assert ix._status(g) == "OPERATIONAL"

        def ids(pre, term):
            rows = helpers._metadata_rows(
                g, term, 5, tag_filters=["blue"], tag_match="exact", prefetch=pre
            )
            return ix._signature(rows, pre)

        for pre in (True, False):
            monkeypatch.setattr(ix, "MODE", "off")
            expected = ids(pre, "lighthouse skyhook")
            assert len(expected) == 200
            monkeypatch.setattr(ix, "MODE", "on")
            with monkeypatch.context() as ctx:
                original = g.query

                def no_scan(stmt, *args, **kwargs):
                    assert "MATCH (m:Memory)" not in stmt or "metadata_text" not in stmt
                    return original(stmt, *args, **kwargs)

                ctx.setattr(g, "query", no_scan)
                assert ids(pre, "lighthouse skyhook") == expected
                assert len(ids(pre, "lighthouse")) == 135
        g.query(
            "MATCH (m:Memory {id:'1'}) SET m.metadata='changed',m.metadata_grams_v1=$grams",
            {"grams": ix.projection("changed")},
        )
        assert ids(True, "changed") == [("1", 1)]
        with monkeypatch.context() as ctx:

            def invalidate_before_lookup(stmt, *args, **kwargs):
                if "db.idx.fulltext.queryNodes" in stmt:
                    original(
                        "MATCH (m:Memory {id:'1'}) SET m.metadata='missing',m.metadata_grams_v1=null"
                    )
                return original(stmt, *args, **kwargs)

            ctx.setattr(g, "query", invalidate_before_lookup)
            assert ids(True, "missing") == [("1", 1)]
        assert ("1", 1) in ids(False, "missing skyhook")
        assert ix.backfill(g) == 1
        assert ids(True, "changed") == []
        # An older writer can leave the projection intact but omit its index label.
        g.query("MATCH (m:Memory {id:'1'}) REMOVE m:MemoryMetadata")
        assert ids(True, "missing") == [("1", 1)]
        assert ids(False, "missing") == [("1", 1)]
        assert ix.backfill(g) == 1
        g.query("MATCH (m:Memory {id:'1'}) SET m.archived=true")
        assert ids(True, "missing") == []
    finally:
        g.delete()


def test_backfill_in_progress_uses_scan_and_releases_gate_on_failure(monkeypatch):
    monkeypatch.setattr(ix, "MODE", "on")
    monkeypatch.setattr(ix, "_building", ix.threading.Lock())
    pending = []

    def launch(*, target, **kwargs):
        return SimpleNamespace(start=lambda: pending.append(target))

    monkeypatch.setattr(ix.threading, "Thread", launch)
    monkeypatch.setattr(ix, "backfill", Mock(side_effect=RuntimeError("unavailable")))
    graph = Mock()
    ix.start(graph)
    ix.start(graph)
    assert len(pending) == 1
    assert ix.search(graph, lambda: ["scan"], "query", {}, ["abc"], False) == ["scan"]
    graph.query.assert_not_called()
    pending.pop()()
    assert not ix._building.locked()


def test_shadow_executor_refusal_cannot_change_results(monkeypatch):
    monkeypatch.setattr(ix, "MODE", "shadow")
    monkeypatch.setattr(ix.random, "random", lambda: 0)
    monkeypatch.setattr(ix._pool, "submit", Mock(side_effect=RuntimeError("closed")))
    assert ix.search(Mock(), lambda: ["scan"], "query", {}, ["abc"], False) == ["scan"]
    assert ix._slot.acquire(blocking=False)
    ix._slot.release()
