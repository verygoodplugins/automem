"""/recall reports the weights that turn score_components into final_score."""

from copy import deepcopy
from unittest.mock import Mock

import pytest

import app
import automem.api.recall as recall
import automem.utils.scoring as scoring
from tests.support.fake_graph import FakeGraph

UNWEIGHTED = ("context", "entity_expansion")

WEIGHTS = {
    "vector": 0.31,
    "keyword": 0.29,
    "metadata": 0.23,
    "relation": 0.19,
    "tag": 0.17,
    "importance": 0.13,
    "confidence": 0.11,
    "recency": 0.07,
    "exact": 0.05,
    "relevance": 0.03,
    "temporal": 0.37,
}


def record(memory_id, score, *, kind="vector", timestamp="2022-01-01T00:00:00Z", **memory):
    return {
        "id": memory_id,
        "memory": {
            "id": memory_id,
            "content": f"needle {memory_id}",
            "timestamp": timestamp,
            "importance": 0.6,
            "confidence": 0.8,
            "relevance_score": 0.5,
            **memory,
        },
        "source": "graph",
        "match_type": kind,
        "match_score": score,
        "score": score,
        "relations": [],
    }


@pytest.fixture
def run_recall(monkeypatch):
    for name, value in WEIGHTS.items():
        constant = f"SEARCH_WEIGHT_{name.upper()}"
        monkeypatch.setattr(recall if name == "temporal" else scoring, constant, value)
    monkeypatch.setattr(recall, "_hydrate_vector_relations", lambda *_args: None)
    monkeypatch.setattr(recall, "_hydrate_missing_summaries_from_graph", lambda *_args: None)
    monkeypatch.setattr(recall, "_filter_inline_relation_state", lambda *_args, **_kwargs: None)

    def run(query, seeds, relation=(), entity=()):
        if relation:
            monkeypatch.setattr(
                recall,
                "_expand_related_memories",
                _scored_expansion(relation),
            )
        with app.app.test_request_context(query):
            response = recall.handle_recall(
                get_memory_graph=lambda: FakeGraph(),
                get_qdrant_client=lambda: object(),
                normalize_tag_list=lambda value: value if isinstance(value, list) else [],
                normalize_timestamp=lambda value: value,
                parse_time_expression=lambda _value: (None, None),
                extract_keywords=lambda _query: ["needle"],
                compute_metadata_score=scoring._compute_metadata_score,
                result_passes_filters=lambda *_args: True,
                graph_keyword_search=lambda *_args, **_kwargs: [],
                vector_search=lambda *_args, **_kwargs: deepcopy(list(seeds)),
                vector_filter_only_tag_search=lambda *_args, **_kwargs: deepcopy(list(entity)),
                recall_max_limit=50,
                logger=Mock(),
            )
        return response.get_json()

    return run


def _scored_expansion(relation):
    def expand(**kwargs):
        results = deepcopy(list(relation))
        for result in results:
            score, components = kwargs["compute_metadata_score"](
                result,
                kwargs["query_text"],
                kwargs["query_tokens"],
                kwargs["context_profile"],
            )
            result["score_components"] = components
            result["final_score"] = result["score"] = score
        return results

    return expand


def weighted_sum(result, weights):
    components = result["score_components"]
    total = sum(weight * components.get(name, 0.0) for name, weight in weights.items())
    return total + sum(components.get(name, 0.0) for name in UNWEIGHTED)


def test_recall_returns_the_active_weights_once(run_recall):
    body = run_recall("/recall?query=needle", [record("seed", 0.9)])

    assert body["score_weights"] == WEIGHTS
    assert "score_weights" not in body["results"][0]


def test_weights_reproduce_final_score_with_recency_bias_and_expansion(run_recall):
    body = run_recall(
        "/recall?query=needle&recency_bias=on&expand_relations=true&expand_entities=true"
        "&adaptive_floor=false&context_tags=pinned",
        [
            record("old", 0.9, tags=["pinned", "entity:people:amanda"]),
            record("new", 0.4, timestamp="2024-01-01T00:00:00Z"),
        ],
        relation=[{**record("related", 0.7, kind="relation"), "relation_score": 0.7}],
        entity=[record("amanda-job", 0.0, kind="tag")],
    )

    ids = {result["id"] for result in body["results"]}
    assert ids == {"old", "new", "related", "amanda-job"}
    assert any(result["score_components"].get("entity_expansion") for result in body["results"])
    assert any(result["score_components"].get("temporal") for result in body["results"])
    assert any(result["score_components"]["context"] for result in body["results"])
    for result in body["results"]:
        assert weighted_sum(result, body["score_weights"]) == pytest.approx(result["final_score"])


def test_weights_reproduce_final_score_for_state_replacements(run_recall, monkeypatch):
    def replace_seed(*, results, **_kwargs):
        replaced = [
            {
                **result,
                "id": "replacement",
                "match_type": "state_replacement",
                "state_replaces": result["id"],
                "score_components": dict(result.get("score_components") or {}),
            }
            for result in results
        ]
        return replaced, {"suppressed": [], "replacements": []}

    monkeypatch.setattr(recall, "_apply_current_state_filter", replace_seed)

    body = run_recall("/recall?query=needle&recency_bias=off", [record("stale", 0.9)])

    [result] = body["results"]
    assert result["id"] == "replacement"
    assert weighted_sum(result, body["score_weights"]) == pytest.approx(result["final_score"])
