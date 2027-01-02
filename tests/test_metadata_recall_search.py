import json
import os
import sys
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import app
import automem.api.recall as recall_api
from automem.api.recall import handle_recall
from automem.search.runtime_recall_helpers import (
    _metadata_keyword_search,
    _metadata_match_score,
    _metadata_rows,
    configure_recall_helpers,
)
from automem.utils.scoring import _compute_metadata_score
from automem.utils.text import _extract_keywords
from tests.support.fake_graph import FakeGraph


def _serialize_node(node):
    return dict(getattr(node, "properties", node))


@pytest.fixture(autouse=True)
def restore_helpers(monkeypatch):
    # These tests reconfigure process-wide callables, including the vector logger.
    # Preserve the app bindings for API tests running after this module.
    from inspect import signature

    from automem.search import runtime_recall_helpers as helpers

    for argument in signature(configure_recall_helpers).parameters:
        name = f"_{argument}"
        monkeypatch.setattr(helpers, name, getattr(helpers, name))


def _configure_metadata_helpers(fetch_relations=None) -> None:
    configure_recall_helpers(
        parse_iso_datetime=lambda value: (
            datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else None
        ),
        prepare_tag_filters=lambda tags: [
            str(tag).strip().lower() for tag in (tags or []) if isinstance(tag, str) and tag.strip()
        ],
        build_graph_tag_predicate=lambda _mode, _match: "true",
        build_qdrant_tag_filter=lambda *_args, **_kwargs: None,
        serialize_node=_serialize_node,
        fetch_relations=fetch_relations or (lambda *_args, **_kwargs: []),
        extract_keywords=_extract_keywords,
        coerce_embedding=lambda _value: None,
        generate_real_embedding=lambda _text: [0.1, 0.2, 0.3],
        logger=SimpleNamespace(exception=lambda *_args, **_kwargs: None),
        collection_name="memories",
    )


def test_handle_recall_runs_metadata_sidecar_for_strong_non_field_queries() -> None:
    calls = []

    def metadata_keyword_search(_graph, query_text, *_args, **_kwargs):
        calls.append(query_text)
        return [
            {
                "id": "meta-1",
                "score": 0.8,
                "match_score": 0.8,
                "match_type": "metadata",
                "source": "graph",
                "memory": {
                    "id": "meta-1",
                    "content": "Recall planning note.",
                    "tags": [],
                    "metadata": {"source_agent": "hub-developer"},
                },
                "relations": [],
            }
        ]

    with app.app.test_request_context("/recall?query=hub-developer%20run%20notes&limit=5"):
        response = handle_recall(
            get_memory_graph=lambda: FakeGraph(),
            get_qdrant_client=lambda: None,
            normalize_tag_list=lambda value: value if isinstance(value, list) else [],
            normalize_timestamp=lambda value: value,
            parse_time_expression=lambda _value: (None, None),
            extract_keywords=_extract_keywords,
            compute_metadata_score=lambda result, _query, _tokens, _context: (
                float(result["match_score"]),
                {"metadata": float(result["match_score"])},
            ),
            result_passes_filters=lambda *_args, **_kwargs: True,
            graph_keyword_search=lambda *_args, **_kwargs: [],
            vector_search=lambda *_args, **_kwargs: [],
            vector_filter_only_tag_search=lambda *_args, **_kwargs: [],
            metadata_keyword_search=metadata_keyword_search,
            recall_max_limit=50,
            logger=Mock(),
        )

    data = response.get_json()
    assert calls == ["hub-developer run notes"]
    assert data["results"][0]["id"] == "meta-1"
    assert data["results"][0]["match_type"] == "metadata"


def test_handle_recall_skips_metadata_sidecar_when_disabled() -> None:
    metadata_keyword_search = Mock(return_value=[])
    previous = recall_api.RECALL_METADATA_SEARCH_ENABLED
    recall_api.RECALL_METADATA_SEARCH_ENABLED = False

    try:
        with app.app.test_request_context("/recall?query=hub-developer%20run%20notes"):
            handle_recall(
                get_memory_graph=lambda: object(),
                get_qdrant_client=lambda: None,
                normalize_tag_list=lambda value: value if isinstance(value, list) else [],
                normalize_timestamp=lambda value: value,
                parse_time_expression=lambda _value: (None, None),
                extract_keywords=_extract_keywords,
                compute_metadata_score=lambda result, _query, _tokens, _context: (
                    float(result.get("match_score", 0.0)),
                    {},
                ),
                result_passes_filters=lambda *_args, **_kwargs: True,
                graph_keyword_search=lambda *_args, **_kwargs: [],
                vector_search=lambda *_args, **_kwargs: [],
                vector_filter_only_tag_search=lambda *_args, **_kwargs: [],
                metadata_keyword_search=metadata_keyword_search,
                recall_max_limit=50,
                logger=Mock(),
            )
    finally:
        recall_api.RECALL_METADATA_SEARCH_ENABLED = previous

    metadata_keyword_search.assert_not_called()


def test_metadata_match_type_uses_metadata_score_component() -> None:
    score, components = _compute_metadata_score(
        {
            "match_type": "metadata",
            "match_score": 0.8,
            "memory": {
                "content": "Recall planning note.",
                "metadata": {"source_agent": "hub-developer"},
            },
        },
        "memories with source agent hub-developer",
        ["memories", "source", "agent", "hub-developer"],
    )

    assert components["metadata"] == 0.8
    assert components["keyword"] == 0.0
    assert score > 0


def test_prefetched_metadata_validates_misses_and_only_loads_matches(monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    _configure_metadata_helpers()
    graph = FakeGraph()
    hit = json.dumps({"source_agent": "hub-developer"})
    miss = json.dumps({"original_content": "hub-developer"})
    graph.memories["a"] = {"id": "a", "metadata": miss}
    graph.memories["b"] = {"id": "b", "metadata": hit, "tags": ["current"]}
    graph.query = Mock(wraps=graph.query)
    rescan = Mock(return_value=[])
    monkeypatch.setattr(helpers, "_metadata_rows", rescan)
    rows = [(0, "a", None, miss, 1), (1, "b", None, hit, 1)]
    found = _metadata_keyword_search(
        graph, "hub developer", 5, set(), prefetched_rows=rows, tag_filters=["current"]
    )
    assert [row["id"] for row in found] == ["b"]
    assert found[0]["memory"]["metadata"] == {"source_agent": "hub-developer"}
    assert graph.memories["b"]["metadata"] == hit
    assert graph.query.call_args.args[1] == {"ids": [0, 1], "keep": [1]}
    graph.memories["b"]["tags"] = ["excluded"]
    assert not _metadata_keyword_search(
        graph, "hub developer", 5, set(), prefetched_rows=rows, exclude_tags=["excluded"]
    )
    rescan.assert_not_called()


@pytest.mark.parametrize("change", ["metadata", "updated_at", "archived", "reused", "deleted"])
def test_changed_prefetched_miss_rechecks_serial_search(monkeypatch, change):
    from automem.search import runtime_recall_helpers as helpers

    _configure_metadata_helpers()
    graph = FakeGraph()
    old = json.dumps({"original_content": "hub-developer"})
    hit = json.dumps({"source_agent": "hub-developer"})
    current = {"id": "a", "metadata": old}
    if change == "metadata":
        current["metadata"] = hit
    elif change == "reused":
        current["id"] = "b"
    elif change != "deleted":
        current[change] = True
    if change != "deleted":
        graph.memories[current["id"]] = current
    rescan = Mock(return_value=[(current, 1)] if change == "metadata" else [])
    monkeypatch.setattr(helpers, "_metadata_rows", rescan)
    found = _metadata_keyword_search(
        graph, "hub developer", 5, set(), prefetched_rows=[(0, "a", None, old, 1)]
    )
    rescan.assert_called_once()
    assert [row["id"] for row in found] == (["a"] if change == "metadata" else [])


def test_metadata_keyword_search_matches_whitelisted_hidden_metadata() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["meta-1"] = {
        "id": "meta-1",
        "content": "Recall planning note.",
        "tags": ["automem"],
        "metadata": json.dumps(
            {
                "source_agent": "hub-developer",
                "original_content": "source agent forbidden-noise",
                "entities": {"people": ["Hub Developer"], "organizations": ["AutoMem"]},
            }
        ),
        "importance": 0.4,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    graph.memories["people-only"] = {
        "id": "people-only",
        "content": "Unrelated note.",
        "tags": ["automem"],
        "metadata": {"entities": {"people": ["Hub Developer"]}},
        "importance": 0.9,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "memories with source agent hub-developer",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["meta-1"]
    assert results[0]["match_type"] == "metadata"
    assert results[0]["score_components"]["metadata"] > 0


def test_metadata_keyword_search_does_not_require_field_words() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["meta-1"] = {
        "id": "meta-1",
        "content": "Recall planning note.",
        "tags": ["automem"],
        "metadata": {"source_agent": "hub-developer"},
        "importance": 0.4,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "hub developer",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["meta-1"]


def test_metadata_keyword_search_fetches_relations_only_for_returned_results() -> None:
    relation_calls: list[str] = []

    def counting_fetch_relations(_graph, memory_id, *_args, **_kwargs):
        relation_calls.append(str(memory_id))
        return []

    _configure_metadata_helpers(fetch_relations=counting_fetch_relations)
    graph = FakeGraph()
    for index in range(8):
        graph.memories[f"meta-{index}"] = {
            "id": f"meta-{index}",
            "content": "Recall planning note.",
            "tags": ["automem"],
            "metadata": {"source_agent": "hub-developer"},
            "importance": 0.4,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    results = _metadata_keyword_search(
        graph,
        "hub developer",
        3,
        set(),
        tag_filters=["automem"],
    )

    assert len(results) == 3
    assert sorted(relation_calls) == sorted(result["id"] for result in results)


def test_metadata_keyword_search_uses_field_words_as_scoring_context() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["generic-entity"] = {
        "id": "generic-entity",
        "content": "General MCP note.",
        "tags": ["automem"],
        "metadata": {"entities": {"organizations": ["MCP"]}},
        "importance": 0.95,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    graph.memories["repo-target"] = {
        "id": "repo-target",
        "content": "Unrelated implementation note.",
        "tags": ["automem"],
        "metadata": {"repo": "verygoodplugins/streamdeck-mcp"},
        "importance": 0.2,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "repo verygoodplugins streamdeck mcp",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["repo-target"]


def test_metadata_keyword_search_rejects_partial_repo_field_matches() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["other-repo"] = {
        "id": "other-repo",
        "content": "WhatsApp implementation note.",
        "tags": ["automem"],
        "metadata": {"repo": "verygoodplugins/whatsapp-mcp"},
        "importance": 0.95,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    graph.memories["repo-target"] = {
        "id": "repo-target",
        "content": "Stream Deck implementation note.",
        "tags": ["automem"],
        "metadata": {"repo": "verygoodplugins/streamdeck-mcp"},
        "importance": 0.2,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "repo verygoodplugins streamdeck mcp",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["repo-target"]


def test_metadata_keyword_search_allows_short_values_when_field_is_explicit() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["repo-target"] = {
        "id": "repo-target",
        "content": "Unrelated implementation note.",
        "tags": ["automem"],
        "metadata": {"repo": "mcp"},
        "importance": 0.2,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    graph.memories["generic-entity"] = {
        "id": "generic-entity",
        "content": "General MCP note.",
        "tags": ["automem"],
        "metadata": {"entities": {"organizations": ["MCP"]}},
        "importance": 0.95,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "repo mcp",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["repo-target"]


def test_metadata_keyword_search_skips_entities_without_entity_field_context() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["entity-only"] = {
        "id": "entity-only",
        "content": "Unrelated note.",
        "tags": ["automem"],
        "metadata": {"entities": {"organizations": ["Root Cause"]}},
        "importance": 0.95,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "root cause",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert results == []


def test_metadata_keyword_search_allows_entities_with_entity_field_context() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["entity-only"] = {
        "id": "entity-only",
        "content": "Unrelated note.",
        "tags": ["automem"],
        "metadata": {"entities": {"organizations": ["Root Cause"]}},
        "importance": 0.95,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "entities organizations root cause",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["entity-only"]


def test_metadata_keyword_search_rejects_weak_single_token_noise() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    graph.memories["weak"] = {
        "id": "weak",
        "content": "Unrelated operational note.",
        "tags": ["automem"],
        "metadata": {"source": "blog"},
        "importance": 0.9,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results = _metadata_keyword_search(
        graph,
        "Which blog posts were recently published?",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert results == []


def test_metadata_keyword_search_respects_tag_filters() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    for memory_id, tags in (("allowed", ["automem"]), ("blocked", ["other"])):
        graph.memories[memory_id] = {
            "id": memory_id,
            "content": "Recall planning note.",
            "tags": tags,
            "metadata": {"repo": "verygoodplugins/automem"},
            "importance": 0.5,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    results = _metadata_keyword_search(
        graph,
        "memories from repo verygoodplugins automem",
        10,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["allowed"]


def test_metadata_scan_scores_distinct_parameterized_terms_once() -> None:
    _configure_metadata_helpers()
    graph = Mock()
    graph.query.return_value.result_set = []
    _metadata_rows(graph, "Café CAFÉ stream stream", 5, prefetch=True)
    statement, params = graph.query.call_args.args
    assert "UNWIND" not in statement
    assert statement.index("SUM(hits)") < statement.index("WHERE score > 0")
    assert statement.count("metadata_text CONTAINS") == 2
    assert "CONTAINS $term0 " in statement and "CONTAINS $term1 " in statement
    assert (params["term0"], params["term1"]) == ("cafe", "stream")
    assert "cafe" not in statement and "stream" not in statement
    assert "RETURN id(m), m.id, m.updated_at, m.metadata, score" in statement


def test_metadata_scan_bounds_terms_and_skips_empty_queries() -> None:
    _configure_metadata_helpers()
    graph = Mock()
    graph.query.return_value.result_set = []
    assert _metadata_rows(graph, "!", 5) == []
    graph.query.assert_not_called()
    _metadata_rows(graph, " ".join(f"item{i}" for i in range(20)), 5)
    statement, params = graph.query.call_args.args
    assert statement.count("metadata_text CONTAINS") == 12
    assert params["term11"] == "item11" and "term12" not in params
    assert "RETURN m, score" in statement


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AUTOMEM_TEST_FALKORDB_PORT"),
    reason="set AUTOMEM_TEST_FALKORDB_PORT to a local test instance",
)
def test_prefetched_refresh_returns_only_full_matches_on_falkordb(monkeypatch):
    from automem.search import runtime_recall_helpers as helpers

    if not hasattr(sys.modules.get("falkordb"), "__path__"):
        monkeypatch.delitem(sys.modules, "falkordb", raising=False)
    from falkordb import FalkorDB

    _configure_metadata_helpers()
    graph = FalkorDB(
        host="127.0.0.1", port=int(os.environ["AUTOMEM_TEST_FALKORDB_PORT"])
    ).select_graph("metadata_refresh_" + uuid.uuid4().hex)
    try:
        hit = json.dumps({"source_agent": "hub-developer"})
        miss = json.dumps({"original_content": "hub-developer"})
        graph.query(
            """CREATE (:Memory {id:'a', content:'first', metadata:$hit}),
                      (:Memory {id:'b', content:'second', metadata:$miss})""",
            {"hit": hit, "miss": miss},
        )
        rows = _metadata_rows(graph, "hub developer", 5, prefetch=True)
        assert len(rows) == 2
        scan = Mock(wraps=_metadata_rows)
        monkeypatch.setattr(helpers, "_metadata_rows", scan)
        found = _metadata_keyword_search(graph, "hub developer", 5, set(), prefetched_rows=rows)
        assert [x["memory"]["content"] for x in found] == ["first"]
        scan.assert_not_called()
        graph.query("MATCH (m:Memory {id:'b'}) SET m.metadata=$hit", {"hit": hit})
        found = _metadata_keyword_search(graph, "hub developer", 5, set(), prefetched_rows=rows)
        assert {x["id"] for x in found} == {"a", "b"}
        scan.assert_called_once()
    finally:
        graph.delete()


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AUTOMEM_TEST_FALKORDB_PORT"),
    reason="set AUTOMEM_TEST_FALKORDB_PORT to a local test instance",
)
def test_metadata_scan_preserves_tied_cutoff_on_falkordb(monkeypatch) -> None:
    # The unit harness may have installed a stub in place of the real client.
    if not hasattr(sys.modules.get("falkordb"), "__path__"):
        monkeypatch.delitem(sys.modules, "falkordb", raising=False)
    from falkordb import FalkorDB

    _configure_metadata_helpers()
    graph = FalkorDB(
        host="127.0.0.1", port=int(os.environ["AUTOMEM_TEST_FALKORDB_PORT"])
    ).select_graph("metadata_ties_" + uuid.uuid4().hex)
    try:
        graph.query("""UNWIND range(1,3700) AS i
            CREATE (:Memory {id: toString(i), timestamp: '2026-01-01', importance: 1.0,
                    metadata: CASE WHEN i % 4 = 0 THEN 'none'
                                   WHEN i % 3 = 0 THEN 'alpha beta'
                                   WHEN i % 2 = 0 THEN 'alpha' ELSE 'beta' END})""")
        # Match the old projection in each mode. Even a different RETURN clause
        # can change which tied rows reach the cutoff on FalkorDB 6.
        for prefetch in (False, True):
            expected = graph.query(
                f"""MATCH (m:Memory)
                WHERE m.metadata IS NOT NULL AND coalesce(m.archived, false) = false
                    AND NOT coalesce(m.type, '') IN $excluded_types
                WITH m, toLower(m.metadata) AS metadata_text
                UNWIND $keywords AS kw
                WITH m, metadata_text, kw,
                    CASE WHEN metadata_text CONTAINS kw THEN 1 ELSE 0 END AS kw_score
                WITH m, SUM(kw_score) AS score
                WHERE score > 0
                RETURN {"id(m), m.id, m.updated_at, m.metadata" if prefetch else "m"}, score
                ORDER BY score DESC, m.importance DESC, m.timestamp DESC
                LIMIT $limit""",
                {"keywords": ["alpha", "beta"], "excluded_types": ["MetaPattern"], "limit": 200},
            ).result_set
            assert len(expected) == 200
            rows = _metadata_rows(graph, "alpha beta", 5, prefetch=prefetch)

            def candidates(results):
                return sorted(
                    (row[1] if prefetch else row[0].properties["id"], row[-1]) for row in results
                )

            assert candidates(rows) == candidates(expected)
    finally:
        graph.delete()


def test_metadata_recall_rewards_cross_field_coverage_over_single_field_importance() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    graph.memories["combined-target"] = {
        "id": "combined-target",
        "content": "Unrelated body text.",
        "tags": ["automem"],
        "metadata": {"project": "falcon", "tool": "harbor"},
        "importance": 0.28,
        "timestamp": ts,
    }
    for i in range(30):
        graph.memories[f"proj-{i}"] = {
            "id": f"proj-{i}",
            "content": f"Unrelated project note {i}.",
            "tags": ["automem"],
            "metadata": {"project": "falcon"},
            "importance": 0.85,
            "timestamp": ts,
        }
    for i in range(25):
        graph.memories[f"src-{i}"] = {
            "id": f"src-{i}",
            "content": f"Unrelated source note {i}.",
            "tags": ["automem"],
            "metadata": {"source": "harbor"},
            "importance": 0.85,
            "timestamp": ts,
        }

    results = _metadata_keyword_search(
        graph,
        "falcon harbor",
        5,
        set(),
        tag_filters=["automem"],
    )

    assert len(results) == 5
    assert results[0]["id"] == "combined-target"


def test_metadata_recall_cross_field_does_not_promote_unrequested_or_skipped_fields() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    graph.memories["requested-only"] = {
        "id": "requested-only",
        "content": "Body A.",
        "tags": ["automem"],
        "metadata": {"project": "falcon"},
        "importance": 0.8,
        "timestamp": ts,
    }
    graph.memories["with-unrequested-and-skipped"] = {
        "id": "with-unrequested-and-skipped",
        "content": "Body B.",
        "tags": ["automem"],
        "metadata": {
            "project": "falcon",
            "tool": "harbor",
            "original_content": "harbor",
            "entities": {"organizations": ["harbor"]},
        },
        "importance": 0.2,
        "timestamp": ts,
    }

    results = _metadata_keyword_search(
        graph,
        "project falcon harbor",
        5,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == [
        "requested-only",
        "with-unrequested-and-skipped",
    ]


def test_metadata_recall_accepts_complete_token_in_multiword_value_and_rejects_fragments() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    graph.memories["multiword-target"] = {
        "id": "multiword-target",
        "content": "Unrelated body A.",
        "tags": ["automem"],
        "metadata": {"project": "sailor beacon"},
        "importance": 0.5,
        "timestamp": ts,
    }
    graph.memories["fragment-distractor"] = {
        "id": "fragment-distractor",
        "content": "Unrelated body B.",
        "tags": ["automem"],
        "metadata": {"project": "sai ail ilo lor"},
        "importance": 0.95,
        "timestamp": ts,
    }
    graph.memories["entity-distractor"] = {
        "id": "entity-distractor",
        "content": "Unrelated body C.",
        "tags": ["automem"],
        "metadata": {"entities": {"organizations": ["sailor beacon"]}},
        "importance": 0.95,
        "timestamp": ts,
    }

    results = _metadata_keyword_search(
        graph,
        "sailor",
        5,
        set(),
        tag_filters=["automem"],
    )

    assert [result["id"] for result in results] == ["multiword-target"]


def test_metadata_recall_still_rejects_short_unqualified_tokens_in_multiword_values() -> None:
    _configure_metadata_helpers()
    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    graph.memories["short-token"] = {
        "id": "short-token",
        "content": "Unrelated body.",
        "tags": ["automem"],
        "metadata": {"project": "blog engine"},
        "importance": 0.9,
        "timestamp": ts,
    }

    results = _metadata_keyword_search(
        graph,
        "blog",
        5,
        set(),
        tag_filters=["automem"],
    )

    assert results == []


def test_repeated_field_evidence_does_not_inflate_coverage() -> None:
    query = "falcon harbor"
    single, _ = _metadata_match_score(query, {"project": "falcon"})
    duplicate, _ = _metadata_match_score(query, {"project": "falcon", "tool": "falcon"})
    combined, _ = _metadata_match_score(query, {"project": "falcon", "tool": "harbor"})
    assert 0 < single == duplicate < combined <= 1


def test_single_token_evidence_is_bounded_to_short_values() -> None:
    assert _metadata_match_score("sailor", {"project": "sailor green blue red"})[0] > 0
    assert _metadata_match_score("sailor", {"project": "sailor green blue red amber"})[0] == 0


def test_array_values_count_together_for_field_coverage() -> None:
    query = "falcon harbor"
    metadata = {"applies_to": ["falcon", "harbor"]}
    single, _ = _metadata_match_score(query, metadata)
    repeated, _ = _metadata_match_score(query, {**metadata, "tool": "falcon"})
    assert 0 < single == repeated


def test_explicit_fields_leave_room_for_complementary_evidence() -> None:
    query = "project falcon tool harbor"
    partial, _ = _metadata_match_score(query, {"project": "falcon"})
    combined, _ = _metadata_match_score(query, {"project": "falcon", "tool": "harbor"})
    assert 0 < partial < combined <= 1


def test_more_matching_values_cannot_remove_a_coverage_bonus() -> None:
    query = "project falcon tool harbor"
    initial = {"project": "falcon-red", "tool": "harbor-blue"}
    extra = {**initial, "project": ["falcon-red", "harbor-blue"]}
    score, _ = _metadata_match_score(query, initial)
    assert _metadata_match_score(query, extra)[0] == score > 0


@pytest.mark.parametrize("query", ["falcon harbor", "source agent falcon harbor"])
def test_source_agent_aliases_are_one_logical_field(query) -> None:
    grouped = {"source_agents": ["falcon", "harbor"]}
    split = {"source_agent": "falcon", "source_agents": ["harbor"]}
    assert _metadata_match_score(query, grouped)[0] == _metadata_match_score(query, split)[0]


def test_metadata_match_score_ranks_multiword_query_coverage_above_single_word_hit() -> None:
    query = "voice endpoint detection"
    single_word, _ = _metadata_match_score(query, {"model": "voice"})
    partial_phrase, _ = _metadata_match_score(query, {"project": "voice endpoint"})
    full_query_long, _ = _metadata_match_score(
        query, {"project": "acme nextgen semantic voice endpoint detection"}
    )
    full_query_superset, _ = _metadata_match_score(
        query, {"project": "semantic voice endpoint detection"}
    )
    exact_project, _ = _metadata_match_score(query, {"project": "voice endpoint detection"})

    assert (
        0
        < single_word
        < partial_phrase
        < full_query_long
        < full_query_superset
        < exact_project
        <= 1.0
    )


def test_metadata_recall_ranks_multiword_project_ahead_of_five_single_word_hits_in_top_five() -> (
    None
):
    _configure_metadata_helpers()
    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    for i in range(6):
        graph.memories[f"model-voice-{i}"] = {
            "id": f"model-voice-{i}",
            "content": f"Audio pipeline observation {i}.",
            "tags": ["automem"],
            "metadata": {"model": "voice"},
            "importance": 0.6,
            "confidence": 0.8,
            "timestamp": ts,
        }
    graph.memories["project-target"] = {
        "id": "project-target",
        "content": "Audio pipeline observation target.",
        "tags": ["automem"],
        "metadata": {"project": "semantic voice endpoint detection"},
        "importance": 0.6,
        "confidence": 0.8,
        "timestamp": ts,
    }

    sidecar_results = _metadata_keyword_search(
        graph,
        "voice endpoint detection",
        5,
        set(),
        tag_filters=["automem"],
    )
    assert len(sidecar_results) == 5
    assert sidecar_results[0]["id"] == "project-target"

    with app.app.test_request_context(
        "/recall?query=voice%20endpoint%20detection&tags=automem&limit=5&current_only=false"
    ):
        response = handle_recall(
            get_memory_graph=lambda: graph,
            get_qdrant_client=lambda: None,
            normalize_tag_list=lambda value: value if isinstance(value, list) else [],
            normalize_timestamp=lambda value: value,
            parse_time_expression=lambda _value: (None, None),
            extract_keywords=_extract_keywords,
            compute_metadata_score=_compute_metadata_score,
            result_passes_filters=lambda *_args, **_kwargs: True,
            graph_keyword_search=lambda *_args, **_kwargs: [],
            vector_search=lambda *_args, **_kwargs: [],
            vector_filter_only_tag_search=lambda *_args, **_kwargs: [],
            metadata_keyword_search=_metadata_keyword_search,
            recall_max_limit=50,
            logger=Mock(),
        )

    recall_ids = [result["id"] for result in response.get_json()["results"]]
    assert len(recall_ids) == 5
    assert recall_ids[0] == "project-target"


def test_metadata_recall_ranks_multiword_project_first_on_indexed_and_prefetched_paths(
    monkeypatch,
) -> None:
    from automem.stores import metadata_index

    _configure_metadata_helpers()
    ts = datetime.now(timezone.utc).isoformat()
    docs = [
        {
            "id": f"model-voice-{i}",
            "content": f"Audio note {i}.",
            "tags": ["automem"],
            "metadata": json.dumps({"model": "voice"}),
            "importance": 0.6,
            "timestamp": ts,
        }
        for i in range(6)
    ] + [
        {
            "id": "project-target",
            "content": "Project architecture note.",
            "tags": ["automem"],
            "metadata": json.dumps({"project": "semantic voice endpoint detection"}),
            "importance": 0.6,
            "timestamp": ts,
        }
    ]
    for doc in docs:
        tokens = metadata_index._values(doc["metadata"]).split()
        assert "vvoice0" in tokens
    assert "vendpoint0" in metadata_index._values(docs[-1]["metadata"]).split()
    assert "vdetection0" in metadata_index._values(docs[-1]["metadata"]).split()

    # Prefetched rows path (used during parallel recall / shadow evaluation)
    graph = FakeGraph()
    for doc in docs:
        graph.memories[doc["id"]] = dict(doc)
    prefetched = [(idx, doc["id"], None, doc["metadata"], 1) for idx, doc in enumerate(docs)]
    prefetch_results = _metadata_keyword_search(
        graph,
        "voice endpoint detection",
        5,
        set(),
        tag_filters=["automem"],
        prefetched_rows=prefetched,
    )
    assert len(prefetch_results) == 5
    assert prefetch_results[0]["id"] == "project-target"

    # Indexed lookup path (RECALL_METADATA_INDEX=on)
    monkeypatch.setattr(metadata_index, "MODE", "on")
    indexed_rows = [[SimpleNamespace(properties=docs[-1]), 3, 0.6, ts]] + [
        [SimpleNamespace(properties=doc), 1, 0.6 + idx * 0.01, ts]
        for idx, doc in reversed(list(enumerate(docs[:-1])))
    ]
    indexed_graph = Mock()
    indexed_graph.query.side_effect = [
        SimpleNamespace(
            result_set=[
                [[metadata_index.FIELD], {metadata_index.FIELD: ["FULLTEXT"]}, "OPERATIONAL"]
            ]
        ),
        SimpleNamespace(result_set=indexed_rows),
    ]
    indexed_results = _metadata_keyword_search(
        indexed_graph,
        "voice endpoint detection",
        5,
        set(),
        tag_filters=["automem"],
    )
    assert len(indexed_results) == 5
    assert indexed_results[0]["id"] == "project-target"


def test_metadata_recall_preserves_explicit_field_single_term_and_cross_field_ranking() -> None:
    _configure_metadata_helpers()

    # Explicit field request ("model voice") boosts matching requested field and rejects noise
    model_exact, _ = _metadata_match_score("model voice", {"model": "voice"})
    model_partial, _ = _metadata_match_score("model voice", {"model": "voice v2"})
    unrequested_project, _ = _metadata_match_score("model voice", {"project": "voice"})
    assert model_exact > model_partial > 0
    assert unrequested_project == 0.0

    graph = FakeGraph()
    ts = datetime.now(timezone.utc).isoformat()
    graph.memories["project-voice"] = {
        "id": "project-voice",
        "content": "Unrelated A.",
        "tags": ["automem"],
        "metadata": {"project": "voice"},
        "importance": 0.9,
        "timestamp": ts,
    }
    graph.memories["model-voice"] = {
        "id": "model-voice",
        "content": "Unrelated B.",
        "tags": ["automem"],
        "metadata": {"model": "voice"},
        "importance": 0.2,
        "timestamp": ts,
    }
    explicit_results = _metadata_keyword_search(
        graph,
        "model voice",
        5,
        set(),
        tag_filters=["automem"],
    )
    assert [result["id"] for result in explicit_results] == ["model-voice"]

    # Single-term lookups still prefer exact 1-word values over longer multi-word values
    single_exact, _ = _metadata_match_score("voice", {"model": "voice"})
    single_multiword, _ = _metadata_match_score(
        "voice", {"project": "semantic voice endpoint detection"}
    )
    assert single_exact > single_multiword > 0

    # Cross-field matches from #369/#375 still outrank single-field hits
    cross_field, _ = _metadata_match_score("falcon harbor", {"project": "falcon", "tool": "harbor"})
    single_field, _ = _metadata_match_score("falcon harbor", {"project": "falcon"})
    exact_single_field, _ = _metadata_match_score("falcon harbor", {"project": "falcon harbor"})
    assert 0 < single_field < cross_field <= exact_single_field <= 1.0
