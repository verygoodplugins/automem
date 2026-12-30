import json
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


def test_only_searchable_values_are_indexed(monkeypatch):
    monkeypatch.setattr(ix, "MODE", "on")
    raw = json.dumps(
        {
            "project": "Foobar-FOO Café",
            "source_agents": ["Foobar", "Team", 987],
            "entities": {"people": ["hidden"], "projects": ["Launchpad"], "deep": {"x": "inner"}},
            "semantic_neighbors": ["secret"],
            "enrichment": {"tool": "private"},
            "original_content": "hidden",
            "unknown": "ignored",
            "tool": ["ignored"] * 13,
            "repo": "long" * 100,
            "surface": True,
        }
    )
    assert ix.projection(raw) == "v9870 vcafe0 vfoo0 vfoobar0 vlaunchpad0 vteam0"
    assert ix.needle(["aaa", "novel"]) == "vaaa0 | vnovel0 | zoverflow"
    assert ix.needle(["abc"] * 65) is None
    assert ix.projection("x" * 33000) == "zoverflow"
    assert ix.projection('{"ignored":' + "9" * 5000 + "}") == "zempty"
    assert ix.projection("[" * 4000 + "]" * 4000) == "zempty"
    assert ix.projection("{}") == ix.projection("invalid") == "zempty"
    assert _serialize_node({"id": "a", ix.FIELD: "new", "metadata_grams_v1": "old"}) == {"id": "a"}
    monkeypatch.setattr(ix, "MODE", "off")
    assert ix.projection(raw) is None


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
    assert graph.query.call_args.args[1] == {"limit": 2, "needle": "vabc0 | zoverflow"}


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
        rows = ix.search(graph, lambda: baseline, "private-query", {"limit": 5}, ["private"], True)

        def rank(raw):
            return [{"id": x[1], "match_score": 0.8} for x in raw]

        ix.compare_ranked(rows, rank(rows), rank)
        return rows

    with caplog.at_level(logging.INFO, logger=ix.__name__):
        assert search() == baseline
        assert search() == baseline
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
        result([18, '{"tool":"new"}']),
        result([1]),
        result([[]]),
        result(),
    ]
    assert ix.backfill(graph) == 1
    stmt, args = graph.query.call_args_list[8].args
    assert "m.metadata = row.source" in stmt and "m.metadata_values_v2 IS NULL" in stmt
    assert args["rows"] == [{"id": 18, "source": '{"tool":"new"}', "tokens": "vnew0"}]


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
          importance:i, metadata_grams_v1:'legacy', metadata:CASE WHEN i%2=0 THEN '{"project":"lighthouse"}' ELSE '{"tool":"skyhook"}' END})"""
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
            return [(r[1] if pre else r[0].properties["id"], r[-1]) for r in rows]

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
        assert g.query(
            "MATCH (m:Memory) WHERE m.metadata_grams_v1 = $marker RETURN count(m)",
            {"marker": ix.LEGACY_MARKER},
        ).result_set == [[270]]
        raw = json.dumps({"tool": "changed", "detail": "randomalpha"})
        g.query(
            "MATCH (m:Memory {id:'1'}) SET m.metadata=$raw,m.metadata_values_v2=$tokens",
            {"tokens": ix.projection(raw), "raw": raw},
        )
        assert [key for key, _ in ids(True, "changed")] == ["1"]
        # A legacy edit replaces the compatibility marker even in off mode.
        for marker in (None, "zold", "zoverflow"):
            edited = json.dumps({"tool": "cerulean"})
            g.query(
                "MATCH (m:Memory {id:'1'}) SET m.metadata=$raw,m.metadata_grams_v1=$marker",
                {"raw": edited, "marker": marker},
            )
            assert [key for key, _ in ids(True, "cerulean")] == ["1"]
            assert ix.backfill(g) == 1
            g.query(
                "MATCH (m:Memory {id:'1'}) SET m.metadata=$raw,m.metadata_values_v2=$tokens"
                + ix.label_clause("m"),
                {"raw": raw, "tokens": ix.projection(raw)},
            )
            assert ix.backfill(g) == 0
        query = "randomalpha " + " ".join(f"extra{i}" for i in range(11)) + " changed"
        with monkeypatch.context() as ctx:
            ctx.setattr(g, "query", no_scan)
            assert [key for key, _ in ids(True, query)] == ["1"]
        with monkeypatch.context() as ctx:

            def invalidate_before_lookup(stmt, *args, **kwargs):
                if "db.idx.fulltext.queryNodes" in stmt:
                    original(
                        "MATCH (m:Memory {id:'1'}) SET m.metadata=$raw,m.metadata_values_v2=null",
                        {"raw": json.dumps({"project": "missing"})},
                    )
                return original(stmt, *args, **kwargs)

            ctx.setattr(g, "query", invalidate_before_lookup)
            assert [key for key, _ in ids(True, "missing")] == ["1"]
        assert "1" in dict(ids(False, "missing skyhook"))
        assert ix.backfill(g) == 1
        assert ids(True, "changed") == []
        # An older writer can leave the projection intact but omit its index label.
        g.query("MATCH (m:Memory {id:'1'}) REMOVE m:MemoryMetadataValuesV2")
        assert [key for key, _ in ids(True, "missing")] == ["1"]
        assert [key for key, _ in ids(False, "missing")] == ["1"]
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
    rows = ix.search(Mock(), lambda: ["scan"], "query", {}, ["abc"], False)
    assert rows == ["scan"]
    ix.compare_ranked(rows, [], list)
    assert ix._slot.acquire(blocking=False)
    ix._slot.release()


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("lost", [False, True])
def test_shadow_compares_ranked_matches_with_primary_ids(monkeypatch, caplog, prefetch, lost):
    monkeypatch.setattr(helpers, "_serialize_node", _serialize_node)
    fetch = Mock(return_value=[])
    monkeypatch.setattr(helpers, "_fetch_relations", fetch)
    monkeypatch.setattr(helpers, "_prepare_tag_filters", lambda tags: tags)
    monkeypatch.setattr(helpers, "_parse_iso_datetime", lambda date: date)
    queued = []
    monkeypatch.setattr(ix._pool, "submit", queued.append)
    docs = [
        {"id": "ignored", "metadata": '{"detail":"starfish"}'},
        {"id": "existing", "metadata": '{"tool":"starfish"}', "importance": 0.9},
        {"id": "target", "metadata": '{"tool":"starfish"}', "importance": 0.6},
    ]

    def row(i):
        d = docs[i]
        return [i, d["id"], None, d["metadata"], 1] if prefetch else [d, 1]

    def lookup():
        return "index", [row(1)] if lost else [row(1), row(2)]

    sample = ix.ShadowRows([row(i) for i in range(3)], lookup, 1.5, prefetch)
    monkeypatch.setattr(helpers, "_metadata_rows", lambda *a, **k: sample)
    graph = Mock()
    graph.query.return_value = result(*enumerate(docs))
    seen = {"existing"}
    hits = helpers._metadata_keyword_search(
        graph,
        "starfish",
        1,
        seen,
        include_seen_ids={"existing"},
        prefetched_rows=sample if prefetch else None,
    )
    assert [item["id"] for item in hits] == ["existing", "target"]
    # Later fusion can mutate the records before the shadow runs.
    hits[-1]["match_score"] = 0
    with caplog.at_level(logging.INFO, logger=ix.__name__):
        queued.pop()()
    assert ("path=different" if lost else "path=equal") in caplog.text
    assert f"added=0 lost={int(lost)}" in caplog.text
    assert "starfish" not in caplog.text and "target" not in caplog.text
    assert fetch.call_count == 2 and seen == {"existing", "target"}
