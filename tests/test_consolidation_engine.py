from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import consolidation as consolidation_module
from automem.consolidation.runtime_helpers import (
    build_consolidator_from_config,
    persist_consolidation_run,
)
from consolidation import MemoryConsolidator
from tests.support.fake_graph import FakeGraph  # noqa: F401 - used via dummy_graph fixture


class FakeVectorStore:
    def __init__(self) -> None:
        self.deletions: List[tuple[str, Dict[str, Any]]] = []

    def delete(self, collection_name: str, points_selector: Dict[str, Any]) -> None:
        self.deletions.append((collection_name, points_selector))


@pytest.fixture(autouse=True)
def freeze_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a fixed timestamp to keep decay calculations deterministic."""

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: timezone | None = None) -> datetime:
            base = datetime(2024, 1, 1, tzinfo=timezone.utc)
            return base if tz is None else base.astimezone(tz)

    monkeypatch.setattr(consolidation_module, "datetime", FixedDatetime)
    yield
    monkeypatch.setattr(consolidation_module, "datetime", datetime)


def iso_days_ago(days: int) -> str:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return (base - timedelta(days=days)).isoformat()


def test_calculate_relevance_score_accounts_for_relationships(dummy_graph) -> None:
    graph = dummy_graph
    graph.relationship_counts["m1"] = 0
    consolidator = MemoryConsolidator(graph)

    common_memory = {
        "id": "m1",
        "timestamp": iso_days_ago(1),
        "importance": 0.6,
        "confidence": 0.6,
    }

    baseline = consolidator.calculate_relevance_score(common_memory.copy())

    # Clear the LRU cache to ensure the updated relationship count is fetched
    consolidator._get_relationship_count_cached_impl.cache_clear()

    graph.relationship_counts["m1"] = 6
    boosted = consolidator.calculate_relevance_score(common_memory.copy())

    assert boosted > baseline
    assert 0 < boosted <= 1


@pytest.mark.parametrize("second", [[0, 1], [1, 0], [-1, 0], None])
def test_creative_skips_decision_pairs(dummy_graph, second) -> None:
    dummy_graph.sample_rows = [
        ["a", "Choose blue glaze for the mugs.", "Decision", [1, 0], iso_days_ago(3)],
        ["b", "Schedule choir rehearsal for Tuesday.", "Decision", second, iso_days_ago(4)],
    ]
    engine = MemoryConsolidator(dummy_graph)
    for dry_run in (True, False):
        result = engine.consolidate(mode="creative", dry_run=dry_run)
        assert result["success"]
        assert result["steps"]["creative"]["discovered"] == 0
    assert dummy_graph.relationships == []


@pytest.mark.parametrize("second", [None, [], [0, 0], [1], [float("nan"), 1], [float("inf"), 0]])
def test_creative_skips_unusable_vectors(dummy_graph, second) -> None:
    dummy_graph.sample_rows = [
        ["a", "Ceramics class", "Insight", [1, 0], iso_days_ago(1)],
        ["b", "Choir practice", "Pattern", second, iso_days_ago(2)],
    ]
    result = MemoryConsolidator(dummy_graph).consolidate(mode="creative", dry_run=False)
    assert result["success"]
    assert result["steps"]["creative"]["discovered"] == 0
    assert dummy_graph.relationships == []


def test_creative_missing_qdrant_vectors_do_not_create_links(dummy_graph) -> None:
    class Unavailable:
        def retrieve(self, **kwargs):
            raise ConnectionError("unavailable")

    dummy_graph.sample_rows = [
        ["a", "Choose blue glaze", "Decision", None, iso_days_ago(1)],
        ["b", "Schedule rehearsal", "Decision", None, iso_days_ago(2)],
        ["c", "Photo shoot", "Context", None, iso_days_ago(3)],
    ]
    result = MemoryConsolidator(dummy_graph, vector_store=Unavailable()).consolidate(
        mode="creative", dry_run=False
    )
    assert result["success"]
    assert result["steps"]["creative"]["created"] == 0
    assert dummy_graph.relationships == []


def test_creative_preserves_valid_mixed_pairs(dummy_graph) -> None:
    dummy_graph.sample_rows = [
        ["a", "Book a ceramics class", "Decision", [1, 0], iso_days_ago(1)],
        ["b", "Ceramics schedule", "Context", [1, 0], iso_days_ago(2)],
        ["c", "Choir rehearsal", "Decision", [0, 1], iso_days_ago(3)],
    ]
    result = MemoryConsolidator(dummy_graph).consolidate(mode="creative", dry_run=False)
    assert result["success"]
    assert {(r["id1"], r["id2"], r["type"], r["kind"]) for r in dummy_graph.relationships} == {
        ("a", "b", "DISCOVERED", "shares_theme"),
        ("b", "c", "DISCOVERED", "parallel_context"),
    }


@pytest.mark.parametrize("kind", ["CONTRASTS_WITH", "CONTRADICTS", "UNKNOWN"])
def test_creative_writer_rejects_non_discovery_edges(dummy_graph, monkeypatch, kind) -> None:
    engine = MemoryConsolidator(dummy_graph)
    monkeypatch.setattr(
        engine,
        "discover_creative_associations",
        lambda **kwargs: [{"memory1_id": "a", "memory2_id": "b", "type": kind}],
    )
    result = engine.consolidate(mode="creative", dry_run=False)
    assert result["success"]
    assert result["steps"]["creative"]["created"] == 0
    assert dummy_graph.relationships == []


def test_consolidate_creative_writes_discovered_edges(dummy_graph) -> None:
    graph = dummy_graph
    graph.sample_rows = [
        ["insight-a", "Insight about A", "Insight", [1.0, 0.0, 0.0], iso_days_ago(3)],
        ["pattern-b", "Pattern about A", "Pattern", [0.9, 0.1, 0.0], iso_days_ago(4)],
    ]

    consolidator = MemoryConsolidator(graph)
    results = consolidator.consolidate(mode="creative", dry_run=False)

    assert results["steps"]["creative"]["created"] == 1
    assert graph.relationships
    rel = graph.relationships[0]
    assert rel["type"] == "DISCOVERED"
    assert rel["kind"] == "explains"
    assert rel["origin"] == "consolidation"


def test_cluster_similar_memories_groups_items(dummy_graph) -> None:
    graph = dummy_graph
    graph.cluster_rows = [
        ["m1", "Alpha", [1.0, 0.0], "Insight"],
        ["m2", "Alpha follow-up", [0.95, 0.05], "Insight"],
        ["m3", "Alpha summary", [1.02, -0.02], "Pattern"],
    ]

    consolidator = MemoryConsolidator(graph)
    clusters = consolidator.cluster_similar_memories()

    assert clusters
    assert clusters[0]["size"] == 3
    assert clusters[0]["dominant_type"] in {"Insight", "Pattern"}


def test_build_consolidator_from_config_preserves_cluster_defaults(dummy_graph) -> None:
    consolidator = build_consolidator_from_config(
        dummy_graph,
        None,
        memory_consolidator_cls=MemoryConsolidator,
        delete_threshold=0.05,
        archive_threshold=0.2,
        grace_period_days=90,
        importance_protection_threshold=0.7,
        protected_types={"Decision", "Insight"},
    )

    assert consolidator.similarity_threshold == 0.75
    assert consolidator.min_cluster_size == 3


def test_build_consolidator_from_config_applies_cluster_overrides(dummy_graph) -> None:
    consolidator = build_consolidator_from_config(
        dummy_graph,
        None,
        memory_consolidator_cls=MemoryConsolidator,
        delete_threshold=0.05,
        archive_threshold=0.2,
        grace_period_days=90,
        importance_protection_threshold=0.7,
        protected_types={"Decision", "Insight"},
        cluster_similarity_threshold=0.65,
        min_cluster_size=2,
    )

    assert consolidator.similarity_threshold == 0.65
    assert consolidator.min_cluster_size == 2


def test_persist_full_consolidation_does_not_advance_skipped_identity() -> None:
    class RecordingGraph:
        def __init__(self) -> None:
            self.queries: List[tuple[str, Dict[str, Any]]] = []

        def query(self, query: str, params: Dict[str, Any] | None = None) -> Any:
            self.queries.append((query, params or {}))
            return SimpleNamespace(result_set=[])

    graph = RecordingGraph()
    task_fields = {
        "decay": "decay_last_run",
        "creative": "creative_last_run",
        "cluster": "cluster_last_run",
        "forget": "forget_last_run",
        "identity": "identity_last_run",
        "full": "full_last_run",
    }

    persist_consolidation_run(
        graph,
        {
            "mode": "full",
            "success": True,
            "dry_run": False,
            "started_at": "2026-01-01T00:00:00+00:00",
            "completed_at": "2026-01-01T00:00:01+00:00",
            "steps": {"identity": {"skipped": True, "reason": "disabled"}},
        },
        logger=SimpleNamespace(exception=lambda *args, **kwargs: None),
        run_label="ConsolidationRun",
        control_label="ConsolidationControl",
        control_node_id="singleton",
        task_fields=task_fields,
        history_limit=10,
        utc_now_fn=lambda: "2026-01-01T00:00:02+00:00",
    )

    control_updates = "\n".join(
        query for query, _params in graph.queries if "MERGE (c:ConsolidationControl" in query
    )
    assert "identity_last_run" not in control_updates
    assert "full_last_run" in control_updates


def test_get_openai_client_replaces_whitespace_base_url(
    monkeypatch: pytest.MonkeyPatch,
    dummy_graph,
) -> None:
    calls: List[Dict[str, Any]] = []

    class OpenAIModule:
        @staticmethod
        def OpenAI(**kwargs: Any) -> object:
            calls.append(kwargs)
            return object()

    monkeypatch.setitem(sys.modules, "openai", OpenAIModule)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "   ")

    client = MemoryConsolidator(dummy_graph)._get_openai_client()

    assert client is not None
    assert calls == [{"api_key": "test-key", "base_url": "https://api.openai.com/v1"}]


def build_forgetting_rows() -> List[List[Any]]:
    return [
        [
            "recent-keep",
            "Fresh important memory",
            0.8,
            iso_days_ago(2),
            "Insight",
            0.9,
            iso_days_ago(1),
        ],
        [
            "archive-candidate",
            "Memory to archive",
            0.1,
            iso_days_ago(15),
            "Memory",
            0.1,
            iso_days_ago(15),
        ],
        [
            "old-delete",
            "Superseded note",
            0.01,
            iso_days_ago(365),
            "Memory",
            0.1,
            iso_days_ago(365),
        ],
    ]


def test_apply_controlled_forgetting_dry_run(dummy_graph) -> None:
    graph = dummy_graph
    graph.relationship_counts["recent-keep"] = 5
    graph.forgetting_rows = build_forgetting_rows()

    consolidator = MemoryConsolidator(graph)
    stats = consolidator.apply_controlled_forgetting(dry_run=True)

    assert stats["examined"] == 3
    assert stats["preserved"] == 2
    assert len(stats["archived"]) == 0
    assert len(stats["deleted"]) == 1
    assert len(stats["protected"]) == 1
    assert graph.deleted == []


def test_apply_controlled_forgetting_updates_graph_and_vector_store(dummy_graph) -> None:
    graph = dummy_graph
    graph.relationship_counts["recent-keep"] = 5
    graph.forgetting_rows = build_forgetting_rows()

    vector_store = FakeVectorStore()
    consolidator = MemoryConsolidator(graph, vector_store=vector_store)

    stats = consolidator.apply_controlled_forgetting(dry_run=False)

    assert stats["preserved"] == 2
    assert graph.updated_scores  # recent memory updated in graph
    assert graph.archived == []
    assert graph.deleted == ["old-delete"]
    assert vector_store.deletions
    collection, selector = vector_store.deletions[0]
    assert collection == "memories"
    points = selector.get("point_ids") or selector.get("points")
    assert points == ["old-delete"]


def test_apply_decay_updates_scores(dummy_graph) -> None:
    graph = dummy_graph
    graph.relationship_counts = {"a": 0, "b": 2}
    graph.memories = {
        "a": {"timestamp": iso_days_ago(10), "importance": 0.5, "relevance_score": 0.5},
        "b": {"timestamp": iso_days_ago(1), "importance": 0.7, "relevance_score": 0.9},
    }

    consolidator = MemoryConsolidator(graph)
    stats = consolidator._apply_decay()

    assert stats["processed"] == 2
    assert len(graph.updated_scores) == 2
    assert stats["avg_relevance_after"] <= 1


class RecordingVectorStore(FakeVectorStore):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: List[tuple[str, List[str], Dict[str, Any]]] = []

    def set_payload(self, collection_name: str, points: List[str], payload: Dict[str, Any]) -> None:
        self.payloads.append((collection_name, points, payload))


@pytest.mark.parametrize("mode", ["decay", "full"])
def test_dry_run_reports_decay_without_writing_scores(dummy_graph, mode: str) -> None:
    graph = dummy_graph
    graph.memories["a"] = {"timestamp": iso_days_ago(10), "importance": 0.5, "relevance_score": 0.9}
    store = RecordingVectorStore()
    consolidator = MemoryConsolidator(graph, vector_store=store)

    preview = consolidator.consolidate(mode=mode, dry_run=True)

    assert preview["success"] is True
    assert graph.updated_scores == []
    assert store.payloads == []

    applied = consolidator.consolidate(mode="decay", dry_run=False)

    # The preview reports the same numbers the real run then writes.
    assert preview["steps"]["decay"] == applied["steps"]["decay"]
    assert [memory_id for memory_id, _ in graph.updated_scores] == ["a"]
    assert [points for _, points, _ in store.payloads] == [["a"]]


@pytest.mark.parametrize(
    "excluded,expected",
    [
        ({"MetaPattern"}, ["note", "legacy", "array", "custom"]),
        ({"Internal"}, ["summary", "note", "legacy", "array"]),
        (set(), ["summary", "note", "legacy", "array", "custom"]),
    ],
)
def test_decay_exclusions_only_affect_vector_writes(dummy_graph, monkeypatch, excluded, expected):
    monkeypatch.setattr(consolidation_module, "RECALL_EXCLUDED_TYPES", frozenset(excluded))
    dummy_graph.resultset_cap = 2
    dummy_graph.memories = {
        "summary": {"type": "MetaPattern"},
        "note": {"type": "Decision"},
        "legacy": {},
        "array": {"type": ["MetaPattern"]},  # Legacy PATCH accepted non-string types.
        "custom": {"type": "Internal"},
    }
    store = RecordingVectorStore()
    engine = MemoryConsolidator(dummy_graph, vector_store=store)
    preview = engine._apply_decay(dry_run=True)
    assert not dummy_graph.updated_scores and not store.payloads

    stats = engine._apply_decay()
    assert stats == preview
    assert stats["processed"] == len(dummy_graph.memories)
    assert stats["vector_sync_failures"] == 0
    assert [mid for mid, _ in dummy_graph.updated_scores] == list(dummy_graph.memories)
    assert [points[0] for _, points, _ in store.payloads] == expected


def test_decay_still_reports_vector_failures_for_included_types(dummy_graph, monkeypatch):
    monkeypatch.setattr(consolidation_module, "RECALL_EXCLUDED_TYPES", frozenset({"MetaPattern"}))
    dummy_graph.memories = {"summary": {"type": "MetaPattern"}, "note": {"type": "Insight"}}

    class FailingStore(RecordingVectorStore):
        def set_payload(self, **kwargs):
            super().set_payload(**kwargs)
            raise ConnectionError("unavailable")

    store = FailingStore()
    stats = MemoryConsolidator(dummy_graph, vector_store=store)._apply_decay()
    assert stats["vector_sync_failures"] == 1
    assert [points for _, points, _ in store.payloads] == [["note"]]
    assert len(dummy_graph.updated_scores) == 2


def test_decay_includes_node_zero_without_a_negative_id_bound(dummy_graph) -> None:
    # FalkorDB 4.14.12 returns no rows for an ID range starting at > -1.
    dummy_graph.memories["only"] = {"importance": 0.8}
    result = MemoryConsolidator(dummy_graph).consolidate(mode="decay", dry_run=False)
    assert result["success"]
    assert [mid for mid, _ in dummy_graph.updated_scores] == ["only"]
    pages = [(q, p) for q, p in dummy_graph.queries if "AS old_score" in q]
    assert len(pages) == 1
    query, params = pages[0]
    assert "id(m) >= $lo" in query and params["lo"] == 0


def test_decay_covers_more_than_ten_thousand_memories(dummy_graph) -> None:
    graph = dummy_graph
    graph.resultset_cap = 10_000
    graph.memories = {
        str(i): {"timestamp": iso_days_ago(i % 30), "importance": 0.8, "relevance_score": 0.9}
        for i in range(10_003)
    }
    store = RecordingVectorStore()
    engine = MemoryConsolidator(graph, vector_store=store)

    preview = engine.consolidate(mode="decay", dry_run=True)
    assert preview["steps"]["decay"]["processed"] == len(graph.memories)
    ranges = [(p["lo"], p["hi"]) for q, p in graph.queries if "AS old_score" in q]
    assert ranges == [(0, 5000), (5000, 10000), (10000, 10003)]
    assert not graph.updated_scores and not store.payloads

    applied = engine.consolidate(mode="decay", dry_run=False)
    stats = applied["steps"]["decay"]
    assert stats == preview["steps"]["decay"]
    assert sum(stats["distribution"].values()) == len(graph.memories)
    assert stats["avg_relevance_before"] == pytest.approx(0.9)
    assert [mid for mid, _ in graph.updated_scores] == list(graph.memories)
    assert [
        (points[0], payload["relevance_score"]) for _, points, payload in store.payloads
    ] == graph.updated_scores


@pytest.mark.parametrize(
    "threshold,expected",
    [
        (None, ["first", "low", "equal", "unset", "last"]),
        (0.3, ["first", "equal", "last"]),
        (1.0, []),
    ],
)
def test_decay_keeps_filters_across_short_pages(dummy_graph, threshold, expected) -> None:
    graph = dummy_graph
    graph.resultset_cap = 2
    graph.memories = {
        "first": {"importance": 0.8},
        "archived": {"importance": 1.0, "archived": True},
        "low": {"importance": 0.1},
        "equal": {"importance": 0.3, "archived": False},
        "unset": {},
        "last": {"importance": 0.9},
    }
    result = MemoryConsolidator(graph).consolidate(
        mode="decay", dry_run=False, decay_threshold=threshold
    )
    assert result["success"]
    assert result["steps"]["decay"]["processed"] == len(expected)
    assert [mid for mid, _ in graph.updated_scores] == expected


def test_decay_crosses_empty_ranges_and_an_unreported_cap(dummy_graph, monkeypatch) -> None:
    graph = dummy_graph
    graph.resultset_cap = 2
    graph.memories = {"a": {}, "b": {}, "c": {}}
    graph.memories.update({f"skip-{i}": {"archived": True} for i in range(5_001)})
    graph.memories["last"] = {}

    def denied(*args):
        raise PermissionError("GRAPH.CONFIG denied")

    monkeypatch.setattr(graph, "execute_command", denied)
    stats = MemoryConsolidator(graph)._apply_decay()
    assert stats["processed"] == 4
    assert [mid for mid, _ in graph.updated_scores] == ["a", "b", "c", "last"]


def test_decay_defers_new_appends_to_the_next_scan(dummy_graph, monkeypatch) -> None:
    graph = dummy_graph
    graph.resultset_cap = 1
    graph.memories = {"a": {}, "b": {}}
    query = graph.query

    def append_after_first_page(statement, params=None):
        result = query(statement, params)
        if params and params.get("lo") == 0:
            graph.memories["new"] = {}
        return result

    monkeypatch.setattr(graph, "query", append_after_first_page)
    engine = MemoryConsolidator(graph)
    assert engine._apply_decay()["processed"] == 2
    assert [mid for mid, _ in graph.updated_scores] == ["a", "b"]
    assert engine._apply_decay(dry_run=True)["processed"] == 3


@pytest.mark.parametrize("repeat,error", [(False, "expected 2"), (True, "out-of-order")])
def test_bad_decay_page_fails_before_writes(dummy_graph, monkeypatch, repeat, error) -> None:
    graph = dummy_graph
    graph.resultset_cap = 1
    graph.memories = {"a": {"importance": 0.4}, "b": {"importance": 0.6}}
    store = RecordingVectorStore()
    query = graph.query

    def corrupt_second_page(statement, params=None):
        result = query(statement, params)
        if params and params.get("lo") == 1:
            if repeat:
                return query(statement, {**params, "lo": 0, "hi": 1})
            result.result_set = []
        return result

    monkeypatch.setattr(graph, "query", corrupt_second_page)
    result = MemoryConsolidator(graph, vector_store=store).consolidate(mode="full", dry_run=False)
    assert not result["success"]
    assert error in result["error"]
    assert not graph.updated_scores and not store.payloads


def test_failed_consolidation_records_when_it_stopped(dummy_graph, monkeypatch) -> None:
    consolidator = MemoryConsolidator(dummy_graph)

    def fail(importance_threshold=None, dry_run=False):
        raise RuntimeError("graph went away")

    monkeypatch.setattr(consolidator, "_apply_decay", fail)

    result = consolidator.consolidate(mode="decay", dry_run=False)

    assert result["success"] is False
    assert result["error"] == "graph went away"
    started = datetime.fromisoformat(result["started_at"])
    assert datetime.fromisoformat(result["completed_at"]) >= started


def test_cluster_similar_memories_uses_deterministic_signature(dummy_graph) -> None:
    rows = [
        ["m1", "Alpha one", [1.0, 0.0], "Insight"],
        ["m2", "Alpha two", [0.99, 0.01], "Insight"],
        ["m3", "Alpha three", [0.98, 0.02], "Pattern"],
        ["m4", "Alpha four", [0.97, 0.03], "Insight"],
        ["m5", "Alpha five", [0.96, 0.04], "Pattern"],
    ]

    dummy_graph.cluster_rows = list(rows)
    first = MemoryConsolidator(dummy_graph).cluster_similar_memories()

    dummy_graph.cluster_rows = list(reversed(rows))
    second = MemoryConsolidator(dummy_graph).cluster_similar_memories()

    assert len(first) == 1
    assert len(second) == 1
    assert first[0]["cluster_id"] == second[0]["cluster_id"]
    assert first[0]["cluster_signature"] == second[0]["cluster_signature"]
    assert first[0]["memory_ids"] == ["m1", "m2", "m3", "m4", "m5"]
    assert second[0]["memory_ids"] == ["m1", "m2", "m3", "m4", "m5"]

    dummy_graph.cluster_rows = rows + [["m6", "Alpha six", [0.95, 0.05], "Insight"]]
    expanded = MemoryConsolidator(dummy_graph).cluster_similar_memories()
    assert expanded[0]["cluster_id"] != first[0]["cluster_id"]
    assert expanded[0]["cluster_signature"] != first[0]["cluster_signature"]


def test_consolidate_cluster_is_idempotent_across_reruns() -> None:
    """Re-running cluster consolidation on an unchanged graph must not duplicate MetaMemory nodes or SUMMARIZES edges."""

    class MetaTrackingGraph:
        def __init__(self, cluster_rows: List[List[Any]]) -> None:
            self.cluster_rows = cluster_rows
            self.meta_nodes: List[Dict[str, Any]] = []
            self.summarizes_edges: List[tuple[str, str]] = []

        def query(self, query: str, params: Dict[str, Any] | None = None) -> Any:
            params = params or {}
            if "WHERE m.embeddings IS NOT NULL" in query:
                return SimpleNamespace(result_set=self.cluster_rows)

            if "MetaMemory" in query and "SUMMARIZES" not in query:
                if "MERGE" in query:
                    existing = next(
                        (node for node in self.meta_nodes if node["id"] == params["id"]),
                        None,
                    )
                    if existing is None:
                        node = {
                            "id": params["id"],
                            "content": params["content"],
                            "cluster_size": params["size"],
                            "cluster_signature": params.get("signature"),
                            "timestamp": params["timestamp"],
                            "consolidation_count": 1,
                        }
                        self.meta_nodes.append(node)
                        return SimpleNamespace(result_set=[[True]])
                    existing["content"] = params["content"]
                    existing["cluster_size"] = params["size"]
                    existing["cluster_signature"] = params.get("signature")
                    existing["updated_at"] = params["timestamp"]
                    existing["consolidation_count"] += 1
                    return SimpleNamespace(result_set=[[False]])

                # Unconditional CREATE duplicates nodes on every call
                self.meta_nodes.append(
                    {
                        "id": params["id"],
                        "content": params["content"],
                        "cluster_size": params["size"],
                        "timestamp": params["timestamp"],
                    }
                )
                return SimpleNamespace(result_set=[])

            if "SUMMARIZES" in query:
                edge = (str(params["meta_id"]), str(params["mem_id"]))
                if "MERGE" in query:
                    if edge not in self.summarizes_edges:
                        self.summarizes_edges.append(edge)
                else:
                    self.summarizes_edges.append(edge)
                return SimpleNamespace(result_set=[])

            return SimpleNamespace(result_set=[])

    graph = MetaTrackingGraph(
        [
            ["m1", "Alpha one", [1.0, 0.0], "Insight"],
            ["m2", "Alpha two", [0.99, 0.01], "Insight"],
            ["m3", "Alpha three", [0.98, 0.02], "Pattern"],
            ["m4", "Alpha four", [0.97, 0.03], "Insight"],
            ["m5", "Alpha five", [0.96, 0.04], "Pattern"],
        ]
    )
    consolidator = MemoryConsolidator(graph)

    dry = consolidator.consolidate(mode="cluster", dry_run=True)
    assert dry["success"] is True
    assert graph.meta_nodes == []
    assert graph.summarizes_edges == []

    first = consolidator.consolidate(mode="cluster", dry_run=False)
    assert first["success"] is True
    assert first["steps"]["cluster"]["meta_memories_created"] == 1
    assert first["steps"]["cluster"]["meta_memories_updated"] == 0
    assert len(graph.meta_nodes) == 1
    assert len(graph.summarizes_edges) == 5

    second = consolidator.consolidate(mode="cluster", dry_run=False)
    assert second["success"] is True
    assert second["steps"]["cluster"]["meta_memories_created"] == 0
    assert second["steps"]["cluster"]["meta_memories_updated"] == 1
    assert len(graph.meta_nodes) == 1
    assert len(graph.summarizes_edges) == 5
    assert (
        first["steps"]["cluster"]["sample_clusters"][0]["cluster_id"]
        == second["steps"]["cluster"]["sample_clusters"][0]["cluster_id"]
    )
