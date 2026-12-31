"""Behaviour of the graph visualization endpoints the Memory Viewer reads."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock

import pytest
from flask import Flask

from automem.api.graph import create_graph_blueprint
from automem.utils.graph import _serialize_node

CENTER = "center"
Edge = Tuple[str, str, str, Dict[str, Any]]


def _node(node_id: str, **props: Any) -> SimpleNamespace:
    properties = {
        "id": node_id,
        "content": f"content of {node_id}",
        "type": "Decision",
        "importance": 0.7,
        "confidence": 0.9,
        "tags": ["viewer"],
        "timestamp": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-02T00:00:00+00:00",
        "metadata": '{"source": "test"}',
    }
    properties.update(props)
    return SimpleNamespace(properties={k: v for k, v in properties.items() if v is not None})


class FakeGraph:
    """Answers the handful of queries the graph endpoints send."""

    def __init__(self, nodes: List[SimpleNamespace], edges: List[Edge]) -> None:
        self.nodes = {node.properties["id"]: node for node in nodes}
        self.edges = edges
        self.queries: List[Tuple[str, Dict[str, Any]]] = []

    def query(self, text: str, params: Dict[str, Any] | None = None) -> SimpleNamespace:
        params = params or {}
        self.queries.append((text, dict(params)))
        if "relationships(path)" in text:
            rows = []
            for source, target, rel_type, props in self.edges:
                if params["id"] not in (source, target):
                    continue
                other = target if source == params["id"] else source
                rel = SimpleNamespace(properties=dict(props))
                rows.append([self.nodes[other], rel_type, rel, source, target])
            if "count(*)" in text:
                return SimpleNamespace(result_set=[[len(rows)]])
            limit = params.get("limit")
            if limit is not None:
                rows = rows[:limit]
            return SimpleNamespace(result_set=rows)
        if "count(" in text:
            return SimpleNamespace(result_set=[[len(self.nodes)]])
        if "{id: $id}" in text:
            node = self.nodes.get(params["id"])
            return SimpleNamespace(result_set=[[node]] if node else [])
        if "-[r]->" in text:
            rows = [
                [source, target, rel_type, SimpleNamespace(properties=dict(props))]
                for source, target, rel_type, props in self.edges
            ]
            return SimpleNamespace(result_set=rows)
        return SimpleNamespace(result_set=[[node] for node in self.nodes.values()])


class FakeQdrant:
    def __init__(self, hits: List[SimpleNamespace]) -> None:
        self.hits = hits
        self.search_limits: List[int] = []

    def retrieve(self, **_kwargs: Any) -> List[SimpleNamespace]:
        return [SimpleNamespace(vector=[0.1, 0.2])]

    def search(self, **kwargs: Any) -> List[SimpleNamespace]:
        self.search_limits.append(kwargs["limit"])
        return self.hits


def _client(graph: FakeGraph, qdrant: FakeQdrant | None = None):
    app = Flask(__name__)
    app.register_blueprint(
        create_graph_blueprint(lambda: graph, lambda: qdrant, _serialize_node, "memories", Mock())
    )
    return app.test_client()


def _one_edge_graph(rel_type: str, props: Dict[str, Any]) -> FakeGraph:
    return FakeGraph([_node(CENTER), _node("other")], [(CENTER, "other", rel_type, props)])


@pytest.mark.parametrize(
    ("rel_type", "props", "expected"),
    [
        ("RELATES_TO", {"strength": 0.9}, 0.9),
        ("RELATES_TO", {"strength": 0.0}, 0.0),
        ("SIMILAR_TO", {"score": 0.93}, 0.93),
        ("SIMILAR_TO", {"score": 0.8}, 0.8),
        ("DISCOVERED", {"confidence": 0.7, "similarity": 0.6}, 0.7),
        ("DISCOVERED", {"similarity": 0.6}, 0.6),
        ("PRECEDED_BY", {"count": 1}, 0.5),
        ("PRECEDED_BY", {"count": 3}, 0.75),
        ("SIMILAR_TO", {"score": 1.7}, 1.0),
        ("SIMILAR_TO", {"score": -0.2}, 0.0),
        ("RELATES_TO", {"strength": "unknown", "score": 0.8}, 0.8),
        ("RELATES_TO", {}, 0.5),
    ],
)
def test_edge_strength_comes_from_whichever_weight_the_edge_carries(rel_type, props, expected):
    client = _client(_one_edge_graph(rel_type, props))

    snapshot_edge = client.get("/graph/snapshot").get_json()["edges"][0]
    neighbor_edge = client.get(f"/graph/neighbors/{CENTER}").get_json()["edges"][0]

    assert snapshot_edge["strength"] == pytest.approx(expected)
    assert neighbor_edge["strength"] == pytest.approx(expected)


def test_neighbors_return_the_same_node_and_edge_shape_as_the_snapshot():
    client = _client(_one_edge_graph("SIMILAR_TO", {"score": 0.91, "updated_at": "2026-12-03"}))

    snapshot = client.get("/graph/snapshot").get_json()
    neighbors = client.get(f"/graph/neighbors/{CENTER}").get_json()

    snapshot_node = next(node for node in snapshot["nodes"] if node["id"] == "other")
    assert neighbors["graph_neighbors"] == [snapshot_node]
    assert snapshot_node["timestamp"] == "2026-12-01T00:00:00+00:00"
    assert snapshot_node["metadata"] == {"source": "test"}
    assert neighbors["edges"] == snapshot["edges"]
    assert neighbors["edges"][0]["properties"]["score"] == 0.91


def test_center_node_gets_the_snapshot_shape_and_keeps_its_raw_properties():
    graph = FakeGraph(
        [_node(CENTER, type=None, importance=None, confidence=None, t_valid="2026-12-01")], []
    )

    center = _client(graph).get(f"/graph/neighbors/{CENTER}").get_json()["center"]

    assert center["type"] == "Memory"
    assert center["importance"] == 0.5
    assert center["confidence"] == 0.8
    assert center["radius"] == pytest.approx(1.25)
    assert center["opacity"] == pytest.approx(0.88)
    assert center["timestamp"] == "2026-12-01T00:00:00+00:00"
    assert center["t_valid"] == "2026-12-01"


def test_semantic_neighbors_carry_time_and_metadata():
    hit = SimpleNamespace(
        id="semantic",
        score=0.87654,
        payload={
            "content": "nearby",
            "type": "Insight",
            "importance": 0.6,
            "confidence": 0.7,
            "tags": ["viewer"],
            "timestamp": "2026-11-30T00:00:00+00:00",
            "updated_at": "2026-12-04T00:00:00+00:00",
            "metadata": {"source": "qdrant"},
        },
    )
    client = _client(FakeGraph([_node(CENTER)], []), FakeQdrant([hit]))

    semantic = client.get(f"/graph/neighbors/{CENTER}").get_json()["semantic_neighbors"]

    assert len(semantic) == 1
    assert semantic[0]["id"] == "semantic"
    assert semantic[0]["similarity"] == 0.8765
    assert semantic[0]["timestamp"] == "2026-11-30T00:00:00+00:00"
    assert semantic[0]["updated_at"] == "2026-12-04T00:00:00+00:00"
    assert semantic[0]["metadata"] == {"source": "qdrant"}
    assert semantic[0]["radius"] == pytest.approx(1.4)


@pytest.mark.parametrize(
    "query",
    [
        "depth=abc",
        "depth=0",
        "depth=-2",
        "depth=1.5",
        "semantic_limit=abc",
        "semantic_limit=-1",
        "limit=abc",
        "limit=0",
        "limit=-5",
    ],
)
def test_neighbors_reject_bad_numbers_with_400(query):
    client = _client(_one_edge_graph("RELATES_TO", {"strength": 0.9}))

    assert client.get(f"/graph/neighbors/{CENTER}?{query}").status_code == 400


def test_neighbors_order_and_report_truncation():
    nodes = [_node(CENTER)] + [_node(f"n{i}") for i in range(5)]
    edges = [(CENTER, f"n{i}", "RELATES_TO", {"strength": 0.9 - i * 0.1}) for i in range(5)]
    graph = FakeGraph(nodes, edges)
    client = _client(graph)

    truncated_resp = client.get(f"/graph/neighbors/{CENTER}?limit=2").get_json()
    assert len(truncated_resp["graph_neighbors"]) == 2
    assert len(truncated_resp["edges"]) == 2
    assert truncated_resp["meta"]["limit"] == 2
    assert truncated_resp["meta"]["truncated"] is True
    assert truncated_resp["meta"]["total"] == 5

    neighbor_queries = [q for q, _ in graph.queries if "relationships(path)" in q and "LIMIT" in q]
    assert neighbor_queries
    assert "ORDER BY" in neighbor_queries[0]

    full_resp = client.get(f"/graph/neighbors/{CENTER}?limit=10").get_json()
    assert len(full_resp["graph_neighbors"]) == 5
    assert full_resp["meta"]["limit"] == 10
    assert full_resp["meta"]["truncated"] is False
    assert full_resp["meta"]["total"] == 5

    capped_resp = client.get(f"/graph/neighbors/{CENTER}?limit=5000").get_json()
    assert capped_resp["meta"]["limit"] == 1000


def test_neighbors_still_cap_depth_and_semantic_limit():
    qdrant = FakeQdrant([])
    client = _client(_one_edge_graph("RELATES_TO", {"strength": 0.9}), qdrant)

    response = client.get(f"/graph/neighbors/{CENTER}?depth=9&semantic_limit=500")

    assert response.status_code == 200
    assert response.get_json()["meta"]["depth"] == 3
    # 20 neighbours plus one slot for the center node itself.
    assert qdrant.search_limits == [21]


def _strict_json(response) -> Any:
    """Parse the way a browser does: NaN and Infinity are not JSON."""

    def reject(token: str) -> None:
        raise AssertionError(f"response contains {token}")

    return json.loads(response.data, parse_constant=reject)


def test_non_finite_numbers_in_metadata_and_edge_properties_stay_valid_json():
    metadata = {"metric": float("inf"), "nested": {"ratio": float("nan")}, "runs": [1.5, -1e400]}
    graph = FakeGraph(
        [_node(CENTER, metadata=metadata, drift=float("inf")), _node("other", metadata=metadata)],
        [(CENTER, "other", "SIMILAR_TO", {"score": 0.9, "weight": float("inf")})],
    )
    client = _client(graph)
    cleaned = {"metric": None, "nested": {"ratio": None}, "runs": [1.5, None]}

    snapshot = _strict_json(client.get("/graph/snapshot"))
    neighbors = _strict_json(client.get(f"/graph/neighbors/{CENTER}"))

    assert neighbors["graph_neighbors"][0]["metadata"] == cleaned
    assert neighbors["center"]["metadata"] == cleaned
    assert neighbors["center"]["drift"] is None
    assert neighbors["edges"][0]["properties"] == {"score": 0.9, "weight": None}
    assert {node["id"]: node["metadata"] for node in snapshot["nodes"]}["other"] == cleaned
    assert snapshot["edges"][0]["properties"] == {"score": 0.9, "weight": None}


@pytest.mark.parametrize("value", ["abc", "nan"])
def test_snapshot_rejects_a_bad_min_importance_with_400(value):
    client = _client(_one_edge_graph("RELATES_TO", {"strength": 0.9}))

    assert client.get(f"/graph/snapshot?min_importance={value}").status_code == 400


@pytest.mark.parametrize(
    ("importance", "confidence", "radius", "opacity"),
    [(1.5e308, 1.5e308, 2.0, 1.0), (-4.0, -4.0, 0.5, 0.4)],
)
def test_out_of_range_scores_do_not_stretch_the_visuals(importance, confidence, radius, opacity):
    graph = FakeGraph([_node(CENTER, importance=importance, confidence=confidence)], [])

    center = _strict_json(_client(graph).get(f"/graph/neighbors/{CENTER}"))["center"]

    assert center["radius"] == pytest.approx(radius)
    assert center["opacity"] == pytest.approx(opacity)
    assert center["importance"] == importance
