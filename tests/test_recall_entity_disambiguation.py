"""Regression tests for issue #71: full-name entity disambiguation in recall."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import app
from automem.api.recall import (
    _expand_entity_memories,
    _extract_entities_from_results,
    handle_recall,
)
from automem.utils.entity_extraction import extract_entities


def _make_memory_result(
    mem_id: str,
    content: str,
    tags: List[str],
    score: float = 0.8,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "id": mem_id,
        "score": score,
        "match_score": score,
        "match_type": "vector",
        "source": "qdrant",
        "memory": {
            "id": mem_id,
            "type": "Context",
            "content": content,
            "tags": tags,
            "metadata": metadata or {},
            "importance": 0.8,
            "confidence": 0.8,
            "timestamp": "2026-06-11T00:00:00+00:00",
            "enriched": True,
        },
        "relations": [],
    }


def _tag_matches(mem_tags: List[str], filter_tags: List[str], mode: str, match: str) -> bool:
    if not filter_tags:
        return True
    lowered_mem = [t.lower() for t in mem_tags]

    def _one(ft: str) -> bool:
        ft_l = ft.lower()
        if match == "exact":
            return ft_l in lowered_mem
        return any(t == ft_l or t.startswith(ft_l) for t in lowered_mem)

    if mode == "all":
        return all(_one(ft) for ft in filter_tags)
    return any(_one(ft) for ft in filter_tags)


def _dummy_logger() -> Any:
    return SimpleNamespace(
        exception=lambda *_a, **_k: None,
        debug=lambda *_a, **_k: None,
        info=lambda *_a, **_k: None,
        warning=lambda *_a, **_k: None,
    )


def test_extract_entities_suppresses_bare_first_name_when_full_name_present() -> None:
    text = "Met with Alex Panagis about ScaleMath. Talked to Alex about the Q3 plan."
    entities = extract_entities(text)

    assert "Alex Panagis" in entities["people"]
    assert "Alex" not in entities["people"]


def test_extract_entities_keeps_single_name_when_no_full_name_present() -> None:
    text = "Met with Alex about the Q3 plan."
    entities = extract_entities(text)

    assert "Alex" in entities["people"]


def test_extract_entities_from_results_drops_subsumed_first_name() -> None:
    results = [
        _make_memory_result(
            "m1",
            "Alex Panagis founded ScaleMath.",
            tags=["entity:people:alex-panagis", "entity:people:alex"],
            metadata={"entities": {"people": ["Alex Panagis", "Alex"]}},
        )
    ]

    entities = _extract_entities_from_results(results)

    assert "alex panagis" in entities
    assert "alex" not in entities


def test_expand_entity_memories_blocks_partial_first_name_bridge_on_full_name_query() -> None:
    seed = _make_memory_result(
        "seed-1",
        "Met with Alex Panagis about ScaleMath.",
        tags=["entity:people:alex-panagis", "entity:people:alex"],
    )
    corpus = [
        _make_memory_result(
            "panagis-2",
            "Alex Panagis shared ScaleMath SEO insights.",
            tags=["entity:people:alex-panagis"],
        ),
        _make_memory_result(
            "beck-1",
            "Alex Beck launched EchoDash.",
            tags=["entity:people:alex-beck"],
        ),
        _make_memory_result(
            "bare-alex-1",
            "Alex mentioned a podcast.",
            tags=["entity:people:alex"],
        ),
    ]

    searched_calls: List[tuple[List[str], str, str]] = []

    def fake_tag_search(_client, tags, tag_mode, tag_match, limit, seen_ids):
        searched_calls.append((list(tags), tag_mode, tag_match))
        matched = [
            dict(item)
            for item in corpus
            if item["id"] not in seen_ids
            and _tag_matches(item["memory"]["tags"], tags, tag_mode, tag_match)
        ]
        return matched[:limit]

    expanded = _expand_entity_memories(
        seed_results=[seed],
        seen_ids={"seed-1"},
        vector_filter_only_tag_search=fake_tag_search,
        qdrant_client=object(),
        compute_metadata_score=lambda r, _q, _t, _c: (float(r.get("score", 0.5)), {}),
        query_text="Alex Panagis",
        query_tokens=["alex", "panagis"],
        context_profile=None,
        limit_per_entity=5,
        total_limit=10,
        logger=_dummy_logger(),
    )

    expanded_ids = [r["id"] for r in expanded]
    assert "panagis-2" in expanded_ids
    assert "beck-1" not in expanded_ids
    assert "bare-alex-1" not in expanded_ids
    # Must never query bare entity:people:alex
    assert all("entity:people:alex" not in tags for tags, _, _ in searched_calls)
    # Multi-token entity expansion gets stronger boost than single-token default (0.15)
    panagis_result = next(r for r in expanded if r["id"] == "panagis-2")
    assert panagis_result["score_components"]["entity_expansion"] > 0.15


def test_expand_entity_memories_single_token_uses_exact_tag_match() -> None:
    seed = _make_memory_result(
        "seed-1",
        "Rachel is Amanda's sister.",
        tags=["entity:people:rachel"],
    )
    corpus = [
        _make_memory_result(
            "rachel-1",
            "Rachel works as a counselor.",
            tags=["entity:people:rachel"],
        ),
        _make_memory_result(
            "rachel-smith-1",
            "Rachel Smith is an engineer in Berlin.",
            tags=["entity:people:rachel-smith"],
        ),
    ]
    recorded_match_modes: List[str] = []

    def fake_tag_search(_client, tags, tag_mode, tag_match, limit, seen_ids):
        recorded_match_modes.append(tag_match)
        return [
            dict(item)
            for item in corpus
            if item["id"] not in seen_ids
            and _tag_matches(item["memory"]["tags"], tags, tag_mode, tag_match)
        ][:limit]

    expanded = _expand_entity_memories(
        seed_results=[seed],
        seen_ids={"seed-1"},
        vector_filter_only_tag_search=fake_tag_search,
        qdrant_client=object(),
        compute_metadata_score=lambda r, _q, _t, _c: (float(r.get("score", 0.5)), {}),
        query_text="Amanda sister",
        query_tokens=["amanda", "sister"],
        context_profile=None,
        limit_per_entity=5,
        total_limit=10,
        logger=_dummy_logger(),
    )

    assert recorded_match_modes == ["exact"]
    expanded_ids = [r["id"] for r in expanded]
    assert "rachel-1" in expanded_ids
    assert "rachel-smith-1" not in expanded_ids


def test_recall_full_name_query_ranks_exact_person_above_same_first_name() -> None:
    panagis = _make_memory_result(
        "panagis-1",
        "Alex Panagis runs ScaleMath.",
        tags=["entity:people:alex-panagis"],
        score=0.80,
    )
    beck = _make_memory_result(
        "beck-1",
        "Alex Beck built EchoDash.",
        tags=["entity:people:alex-beck"],
        score=0.90,
    )
    bare_alex = _make_memory_result(
        "bare-1",
        "Alex sent a quick note.",
        tags=["entity:people:alex"],
        score=0.85,
    )

    with app.app.test_request_context(
        "/recall?query=Alex%20Panagis&expand_entities=false&current_only=false&adaptive_floor=false&limit=10"
    ):
        response = handle_recall(
            get_memory_graph=lambda: None,
            get_qdrant_client=lambda: object(),
            normalize_tag_list=lambda v: v if isinstance(v, list) else [],
            normalize_timestamp=lambda v: v,
            parse_time_expression=lambda _v: (None, None),
            extract_keywords=lambda text: text.lower().split(),
            compute_metadata_score=lambda r, _q, _t, _c: (float(r.get("score", 0.0)), {}),
            result_passes_filters=lambda r, _s, _e, tags, mode, match, _ex: _tag_matches(
                r["memory"]["tags"], tags or [], mode, match
            ),
            graph_keyword_search=lambda *_a, **_k: [],
            vector_search=lambda *_a, **_k: [dict(beck), dict(bare_alex), dict(panagis)],
            vector_filter_only_tag_search=lambda *_a, **_k: [],
            recall_max_limit=50,
            logger=_dummy_logger(),
        )

    payload = response.get_json()
    ids = [r["id"] for r in payload["results"]]
    assert ids[0] == "panagis-1"
    scores = {r["id"]: r["final_score"] for r in payload["results"]}
    assert scores["panagis-1"] > scores["bare-1"]
    assert scores["panagis-1"] > scores["beck-1"]


def test_recall_entity_filter_constrains_results_and_expansion() -> None:
    panagis_seed = _make_memory_result(
        "panagis-1",
        "Alex Panagis runs ScaleMath.",
        tags=["entity:people:alex-panagis"],
        score=0.85,
    )
    beck_seed = _make_memory_result(
        "beck-1",
        "Alex Beck built EchoDash.",
        tags=["entity:people:alex-beck"],
        score=0.90,
    )
    panagis_expanded = _make_memory_result(
        "panagis-2",
        "Alex Panagis wrote about SaaS growth.",
        tags=["entity:people:alex-panagis"],
        score=0.75,
    )
    beck_expanded = _make_memory_result(
        "beck-2",
        "Alex Beck discussed WordPress plugins.",
        tags=["entity:people:alex-beck"],
        score=0.80,
    )

    def fake_tag_search(_client, tags, tag_mode, tag_match, limit, seen_ids):
        pool = [panagis_expanded, beck_expanded]
        return [
            dict(item)
            for item in pool
            if item["id"] not in seen_ids
            and _tag_matches(item["memory"]["tags"], tags, tag_mode, tag_match)
        ][:limit]

    with app.app.test_request_context(
        "/recall?query=Alex&entity_filter=Alex%20Panagis&expand_entities=true&current_only=false&adaptive_floor=false&limit=10"
    ):
        response = handle_recall(
            get_memory_graph=lambda: None,
            get_qdrant_client=lambda: object(),
            normalize_tag_list=lambda v: (
                [str(x).strip().lower() for x in v] if isinstance(v, list) else []
            ),
            normalize_timestamp=lambda v: v,
            parse_time_expression=lambda _v: (None, None),
            extract_keywords=lambda text: text.lower().split(),
            compute_metadata_score=lambda r, _q, _t, _c: (float(r.get("score", 0.0)), {}),
            result_passes_filters=lambda r, _s, _e, tags, mode, match, _ex: _tag_matches(
                r["memory"]["tags"], tags or [], mode, match
            ),
            graph_keyword_search=lambda *_a, **_k: [],
            vector_search=lambda *_a, **_k: [dict(beck_seed), dict(panagis_seed)],
            vector_filter_only_tag_search=fake_tag_search,
            recall_max_limit=50,
            logger=_dummy_logger(),
        )

    payload = response.get_json()
    ids = [r["id"] for r in payload["results"]]
    assert set(ids) == {"panagis-1", "panagis-2"}
    assert "beck-1" not in ids
    assert "beck-2" not in ids
