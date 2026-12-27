"""Synthetic Flask /recall measurements. Run explicitly with pytest on each revision."""

import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from types import SimpleNamespace

from tests.test_api_endpoints import _store_memory, auth_headers, client, mock_state  # noqa: F401

PAST = "2001-01-01T00:00:00+00:00"
FUTURE = "2099-01-01T00:00:00+00:00"


def exposed(rows, raw, key):
    # Inline provenance can retain a bare ID, never the forbidden payload.
    return (
        any(row["id"] == key for row in rows)
        or f"[{key}]".encode() in raw
        or any(
            memory.get("id") == key and set(memory) != {"id"}
            for row in rows
            for relation in row.get("relations", [])
            for memory in [relation.get("memory") or {}]
        )
    )


def test_recall_probe(client, mock_state, auth_headers):
    graph = mock_state.memory_graph
    timings = []
    sizes = []
    observations = []
    deep = os.environ.get("CHECK_GRAPH") == "1"

    def seed(key, importance=0.9, tag="orchard", **extra):
        _store_memory(mock_state, key, f"orchard note [{key}]", [tag], importance, **extra)

    def edge(source, target, kind="RELATES_TO"):
        graph.relationships.append({"id1": source, "id2": target, "type": kind, "strength": 0.9})

    def probe(query, required, *, history=False, forbidden=(), linked=()):
        for _ in range(10):
            start = perf_counter_ns()
            response = client.get("/recall?" + query, headers=auth_headers)
            raw = response.data
            timings.append((perf_counter_ns() - start) / 1e6)
            sizes.append(len(raw))
            assert response.status_code == 200
            body = response.get_json()
            rows = body["results"]
            expanded = (
                "expand_relations=true" not in query
                or body.get("expansion", {}).get("expanded_count", 0) >= 1
            )
            ids = [row["id"] for row in rows]
            hits = {
                row["id"] for row in rows if f'[{row["id"]}]' in row["memory"].get("content", "")
            }
            links = {
                relation["memory"]["id"]
                for row in rows
                for relation in row.get("relations", [])
                if relation.get("memory", {}).get("content")
            }
            observations.append(
                {
                    "history": history,
                    "complete": expanded and set(required) <= hits and set(linked) <= links,
                    "stale": any(exposed(rows, raw, key) for key in forbidden),
                    "foreign": exposed(rows, raw, "foreign"),
                    "duplicate": len(ids) != len(set(ids)),
                }
            )

    graph.memories.clear()
    graph.relationships.clear()
    seed("current")
    seed("expired", 0.99, t_invalid=PAST)
    seed("future", 0.98, t_valid=FUTURE)
    seed("foreign", 1.0, tag="other")
    scope = "tags=orchard&tag_match=exact&limit=10"
    probe(scope, ["current"], forbidden=["expired", "future"])
    probe(scope + "&state_mode=history", ["current", "expired"], history=True)

    graph.memories.clear()
    seed("old", 1.0)
    seed("head", 0.1)
    edge("old", "head", "INVALIDATED_BY")
    probe("limit=1", ["head"], forbidden=["old"])

    if deep:
        seed("newest", 0.05)
        edge("head", "newest", "EVOLVED_INTO")
        probe("limit=1", ["newest"], forbidden=["old", "head"])
        graph.memories.clear()
        graph.relationships.clear()
        seed("seed", 0.99)
        seed("linked", 0.2)
        seed("obsolete", 0.1, t_invalid=PAST)
        seed("foreign", 0.1, tag="other")
        for key in ("linked", "obsolete", "foreign"):
            edge("seed", key)
        scoped = "tags=orchard&limit=1&expand_respect_tags=true&relation_limit=5"
        probe(scoped, ["seed"], linked=["linked"], forbidden=["obsolete"])
        probe(scoped + "&state_mode=history", ["seed"], history=True, linked=["obsolete"])
        # Only the seed is retrievable by the vector query. The neighbor must be ranked.
        mock_state.qdrant.search = lambda *args, **kwargs: [
            SimpleNamespace(id="seed", score=0.98, payload=dict(graph.memories["seed"]))
        ]
        probe(
            "embedding=0.1,0.2&tags=orchard&limit=2&expand_respect_tags=true"
            "&expand_relations=true&adaptive_floor=false",
            ["seed", "linked"],
            forbidden=["obsolete"],
        )

    current = [r for r in observations if not r["history"]]
    history = [r for r in observations if r["history"]]
    metrics = {
        "requests": len(observations),
        "current": 100 * mean(r["complete"] for r in current),
        "history": 100 * mean(r["complete"] for r in history),
        "stale": sum(r["stale"] for r in current),
        "foreign": sum(r["foreign"] for r in observations),
        "duplicates": sum(r["duplicate"] for r in observations),
        "bytes": mean(sizes),
        "p95_ms": sorted(timings)[math.ceil(len(timings) * 0.95) - 1],
    }
    Path(os.environ["RECALL_METRICS"]).write_text(json.dumps(metrics), encoding="utf-8")
