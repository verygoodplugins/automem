"""/recall reports the weights that turn score_components into final_score."""

from copy import deepcopy
from unittest.mock import Mock
from urllib.parse import urlencode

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


@pytest.mark.parametrize(
    "query",
    [
        "Where should I go for the meeting?",
        "Does the bicycle have rust on it?",
        "Where is the Java itinerary?",
        "What are my tea preferences?",
        "What style of house did we choose?",
        "¿Qué estilo de Java vimos en el viaje?",
        "Quel est le style du bâtiment ?",
        "会議の後に go と言ったのは誰？",
        "Which Go style guidelines govern logging?",
    ],
)
def test_query_words_do_not_infer_a_coding_profile(run_recall, query):
    body = run_recall(
        "/recall?" + urlencode({"query": query, "limit": 1}),
        [record("relevant", 0.9, type="Context"), record("unrelated", 0.7, type="Preference")],
    )
    assert body["results"][0]["id"] == "relevant"
    assert not body.get("context_priority")


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        ("language=go", "go"),
        ("lang=golang", "go"),
        ("active_path=src/main.go", "go"),
        ("context=go", "go"),
        ("language=python&active_path=src/main.go", "python"),
        ("context_types=Style", None),
        ("context=style", None),
    ],
)
def test_caller_hints_still_prioritize_coding_style(run_recall, hints, expected):
    body = run_recall(
        f"/recall?query=Which+guidelines+go+here&limit=1&{hints}",
        [record("other", 0.9, type="Context"), record("rule", 0.7, type="Style")],
    )
    assert body["results"][0]["id"] == "rule"
    assert body["context_priority"]["language"] == expected
    assert "Style" in body["context_priority"]["priority_types"]


def test_query_list_preserves_only_requested_priorities(run_recall):
    body = run_recall(
        "/recall?queries=rust+on+the+bike&queries=where+to+go&context_types=Decision&limit=1",
        [record("decision", 0.85, type="Decision"), record("unrelated", 0.9, type="Style")],
    )
    assert body["results"][0]["id"] == "decision"
    assert body["context_priority"]["priority_types"] == ["Decision"]
    assert body["context_priority"]["language"] is None
