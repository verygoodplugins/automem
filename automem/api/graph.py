"""Graph visualization API for AutoMem Memory Viewer.

Exposes memory graph structure in a format optimized for 3D visualization.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set

from flask import Blueprint, abort, jsonify, request

from automem.config import (
    CONSOLIDATION_ARCHIVE_THRESHOLD,
    MEMORY_TYPES,
    PUBLIC_RELATIONS,
    RELATION_COLORS,
    normalize_relation_type,
)
from automem.utils.graph import _serialize_node

logger = logging.getLogger("automem.api.graph")

# Color palette for memory types (vibrant, distinguishable in 3D)
TYPE_COLORS: Dict[str, str] = {
    "Decision": "#3B82F6",  # Blue
    "Pattern": "#10B981",  # Emerald
    "Preference": "#8B5CF6",  # Purple
    "Style": "#EC4899",  # Pink
    "Habit": "#F59E0B",  # Amber
    "Insight": "#F97316",  # Orange
    "Context": "#6B7280",  # Gray
    "Memory": "#94A3B8",  # Slate (default)
}


def _number(value: Any, default: float) -> float:
    """Read a stored or requested value as a finite float, or fall back."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _cypher_weight(prop: str) -> str:
    """``r.<prop>`` read the way ``_edge_strength`` reads it: null when it isn't a finite number."""
    value = f"toFloatOrNull(r.{prop})"
    return (
        f"CASE WHEN {value} > 1.7e308 OR {value} < -1.7e308 THEN null "
        f"WHEN {value} > 1 THEN 1.0 WHEN {value} >= 0 THEN {value} "
        f"WHEN {value} < 0 THEN 0.0 ELSE null END"
    )


# Sorts edges the way ``_edge_strength`` weighs them, so LIMIT keeps the ones shown as strongest.
_EDGE_STRENGTH_CYPHER = (
    "coalesce("
    + ", ".join(_cypher_weight(prop) for prop in ("strength", "score", "confidence", "similarity"))
    + ", CASE WHEN toFloatOrNull(r.count) > 0"
    " THEN toFloatOrNull(r.count) / (toFloatOrNull(r.count) + 1) ELSE null END, 0.5)"
)


def _json_safe(value: Any) -> Any:
    """Replace NaN and infinities with None: browsers reject them in JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _edge_strength(rel_props: Dict[str, Any]) -> float:
    """Edge weight in [0, 1], read from whichever property its writer set.

    Only /associate writes ``strength``. Enrichment writes ``score`` on SIMILAR_TO
    and ``count`` on PRECEDED_BY; consolidation writes ``confidence`` and
    ``similarity``. The order matches the coalesce() in the recall query.
    """
    for key in ("strength", "score", "confidence", "similarity"):
        number = _number(rel_props.get(key), math.nan)
        if not math.isnan(number):
            return min(max(number, 0.0), 1.0)
    count = _number(rel_props.get("count"), math.nan)
    if count > 0:
        # A count starts at 1 and only grows, so squash it: one sighting is 0.5.
        return count / (count + 1.0)
    return 0.5


def _node_view(node_data: Dict[str, Any], node_id: Any = None) -> Dict[str, Any]:
    """The node shape every graph endpoint returns, with its 3D visual properties."""
    importance = _number(node_data.get("importance"), 0.5)
    confidence = _number(node_data.get("confidence"), 0.8)
    mem_type = node_data.get("type") or "Memory"
    metadata = node_data.get("metadata")
    return {
        "id": node_data.get("id") if node_id is None else node_id,
        "content": node_data.get("content", ""),
        "type": mem_type,
        "importance": importance,
        "confidence": confidence,
        "tags": node_data.get("tags", []),
        "timestamp": node_data.get("timestamp"),
        "updated_at": node_data.get("updated_at"),
        "metadata": {} if metadata is None else _json_safe(metadata),
        "color": TYPE_COLORS.get(mem_type, TYPE_COLORS["Memory"]),
        # Stored scores are not range-checked, so bound them for the visuals.
        "radius": 0.5 + (min(max(importance, 0.0), 1.0) * 1.5),  # 0.5 to 2.0
        "opacity": 0.4 + (min(max(confidence, 0.0), 1.0) * 0.6),  # 0.4 to 1.0
    }


def _edge_view(
    source: Any, target: Any, rel_type: str, rel_props: Dict[str, Any]
) -> Dict[str, Any]:
    """The edge shape every graph endpoint returns."""
    return {
        "id": f"{source}-{rel_type}-{target}",
        "source": source,
        "target": target,
        "type": rel_type,
        "strength": _edge_strength(rel_props),
        "color": RELATION_COLORS.get(rel_type, "#94A3B8"),
        "properties": _json_safe(rel_props),
    }


def _int_arg(name: str, default: int, *, minimum: int, maximum: int) -> int:
    """Read an integer query parameter, capped at ``maximum``; 400 when it is unusable."""
    raw = request.args.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        abort(400, description=f"{name} must be an integer")
    if value < minimum:
        abort(400, description=f"{name} must be >= {minimum}")
    return min(value, maximum)


def create_graph_blueprint(
    get_memory_graph: Callable[[], Any],
    get_qdrant_client: Callable[[], Any],
    serialize_node: Callable[[Any], Dict[str, Any]],
    collection_name: str,
    logger: Any,
) -> Blueprint:
    """Create the graph visualization blueprint."""
    bp = Blueprint("graph", __name__, url_prefix="/graph")

    @bp.route("/snapshot", methods=["GET"])
    def snapshot() -> Any:
        """Return full graph structure for visualization.

        Query params:
            limit: Max nodes to return (default 500)
            min_importance: Filter by minimum importance (0.0-1.0)
            types: Comma-separated list of memory types to include
            since: ISO timestamp - only include memories after this time
            include_positions: If true, include pre-computed layout positions
        """
        query_start = time.perf_counter()

        try:
            limit_raw = int(request.args.get("limit", 500))
        except (TypeError, ValueError):
            limit_raw = 500
        if limit_raw < 0:
            abort(400, description="limit must be >= 0")
        limit = 0 if limit_raw == 0 else min(limit_raw, 50000)
        min_importance = _number(request.args.get("min_importance", 0.0), math.nan)
        if math.isnan(min_importance):
            abort(400, description="min_importance must be a number")
        types_filter = (
            request.args.get("types", "").split(",") if request.args.get("types") else None
        )
        since = request.args.get("since")

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="Graph database unavailable")

        # Build Cypher query for nodes
        where_clauses = ["m.importance >= $min_importance"]
        params: Dict[str, Any] = {"min_importance": min_importance}

        if types_filter and types_filter[0]:
            where_clauses.append("m.type IN $types")
            params["types"] = [t.strip() for t in types_filter if t.strip()]

        if since:
            where_clauses.append("m.timestamp >= $since")
            params["since"] = since

        where_clause = " AND ".join(where_clauses)

        # Fetch nodes (limit=0 means return all)
        limit_clause = ""
        if limit > 0:
            limit_clause = "LIMIT $limit"
            params["limit"] = limit

        node_query = f"""
            MATCH (m:Memory)
            WHERE {where_clause}
            RETURN m
            ORDER BY m.importance DESC, m.timestamp DESC
            {limit_clause}
        """

        try:
            node_result = graph.query(node_query, params)
            node_ids: Set[str] = set()
            nodes: List[Dict[str, Any]] = []

            for row in node_result.result_set:
                node_data = serialize_node(row[0])
                node_id = node_data.get("id")
                if node_id:
                    node_ids.add(node_id)
                    nodes.append(_node_view(node_data))

            # Fetch edges between visible nodes
            edges: List[Dict[str, Any]] = []
            if node_ids:
                edge_query = """
                    MATCH (m1:Memory)-[r]->(m2:Memory)
                    WHERE m1.id IN $node_ids AND m2.id IN $node_ids
                    RETURN m1.id as source, m2.id as target, type(r) as rel_type, r as rel
                """
                edge_result = graph.query(edge_query, {"node_ids": list(node_ids)})

                for row in edge_result.result_set:
                    source, target, rel_type, rel = row
                    rel_props = dict(rel.properties) if hasattr(rel, "properties") else {}
                    rel_type, rel_props = normalize_relation_type(rel_type, rel_props)
                    edges.append(_edge_view(source, target, rel_type, rel_props))

            # Compute statistics
            total_query = "MATCH (m:Memory) RETURN count(m) as total"
            total_result = graph.query(total_query)
            total_nodes = total_result.result_set[0][0] if total_result.result_set else 0

            total_edges_query = "MATCH ()-[r]->() RETURN count(r) as total"
            total_edges_result = graph.query(total_edges_query)
            total_edges = (
                total_edges_result.result_set[0][0] if total_edges_result.result_set else 0
            )

            elapsed = time.perf_counter() - query_start
            logger.info(f"graph/snapshot: {len(nodes)} nodes, {len(edges)} edges in {elapsed:.3f}s")

            return jsonify(
                {
                    "nodes": nodes,
                    "edges": edges,
                    "stats": {
                        "total_nodes": total_nodes,
                        "total_edges": total_edges,
                        "returned_nodes": len(nodes),
                        "returned_edges": len(edges),
                        "sampled": len(nodes) < total_nodes,
                        "sample_ratio": len(nodes) / max(total_nodes, 1),
                    },
                    "meta": {
                        "type_colors": TYPE_COLORS,
                        "relation_colors": RELATION_COLORS,
                        "query_time_ms": round(elapsed * 1000, 2),
                        "archive_threshold": CONSOLIDATION_ARCHIVE_THRESHOLD,
                    },
                }
            )

        except Exception as e:
            logger.error(f"graph/snapshot failed: {e}")
            abort(500, description=str(e))

    @bp.route("/neighbors/<memory_id>", methods=["GET"])
    def neighbors(memory_id: str) -> Any:
        """Get neighbors of a specific memory node.

        Returns both graph neighbors (via relationships) and semantic neighbors (via Qdrant).

        Query params:
            depth: How many hops to traverse (1-3, default 1)
            include_semantic: Include embedding-based neighbors (default true)
            semantic_limit: Max semantic neighbors (default 5)
            limit: Max relationships read from the graph (default 100, max 500).
                Nearest hops come first, so every edge kept still connects to the
                center, then the strongest edges, then the newest memories.

        ``meta.total`` counts all relationships in reach and ``meta.truncated``
        says whether ``limit`` left some out.
        """
        query_start = time.perf_counter()

        depth = _int_arg("depth", 1, minimum=1, maximum=3)
        include_semantic = request.args.get("include_semantic", "true").lower() == "true"
        semantic_limit = _int_arg("semantic_limit", 5, minimum=0, maximum=20)
        limit = _int_arg("limit", 100, minimum=1, maximum=500)

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="Graph database unavailable")

        # Get the center node
        center_query = "MATCH (m:Memory {id: $id}) RETURN m"
        center_result = graph.query(center_query, {"id": memory_id})

        if not center_result.result_set:
            abort(404, description=f"Memory {memory_id} not found")

        center_node = serialize_node(center_result.result_set[0][0])

        # Get the relationships up to depth, each once: the edge into a hub is part of
        # every path through it, and those copies would use up the limit.
        neighbor_match = f"""
            MATCH path = (m:Memory {{id: $id}})-[*1..{depth}]-(n:Memory)
            WHERE n.id <> $id
            UNWIND range(0, length(path) - 1) as i
        """
        neighbor_query = f"""
            {neighbor_match}
            WITH relationships(path)[i] as r, i, nodes(path)[i + 1] as reached
            WITH r, min(i) as hop, max(reached.timestamp) as newest
            RETURN startNode(r), endNode(r), type(r), r
            ORDER BY hop, {_EDGE_STRENGTH_CYPHER} DESC, newest DESC,
                startNode(r).id, endNode(r).id, type(r)
            LIMIT $limit
        """

        # One row over the limit is enough to know that some were left out.
        neighbor_result = graph.query(neighbor_query, {"id": memory_id, "limit": limit + 1})
        rows = neighbor_result.result_set
        truncated = len(rows) > limit
        total = len(rows)
        if truncated:
            count_query = f"""
                {neighbor_match}
                RETURN count(DISTINCT relationships(path)[i]) as total
            """
            total = graph.query(count_query, {"id": memory_id}).result_set[0][0]

        graph_neighbors: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        seen_nodes: Set[str] = {memory_id}
        seen_edges: Set[str] = set()

        for row in rows[:limit]:
            source, target, rel_type, rel = row
            source_data, target_data = serialize_node(source), serialize_node(target)
            source_id, target_id = source_data.get("id"), target_data.get("id")
            rel_props = dict(rel.properties) if hasattr(rel, "properties") else {}
            rel_type, rel_props = normalize_relation_type(rel_type, rel_props)

            for node, node_data in ((source, source_data), (target, target_data)):
                # A path can pass through a node of another kind, which isn't a neighbor.
                if "Memory" not in (getattr(node, "labels", None) or ["Memory"]):
                    continue
                node_id = node_data.get("id")
                if node_id and node_id not in seen_nodes:
                    seen_nodes.add(node_id)
                    graph_neighbors.append(_node_view(node_data))

            edge_id = f"{source_id}-{rel_type}-{target_id}"
            if edge_id not in seen_edges:
                seen_edges.add(edge_id)
                edges.append(_edge_view(source_id, target_id, rel_type, rel_props))

        # Get semantic neighbors from Qdrant
        semantic_neighbors: List[Dict[str, Any]] = []
        if include_semantic:
            qdrant = get_qdrant_client()
            if qdrant:
                try:
                    # Get the embedding for the center node
                    points = qdrant.retrieve(
                        collection_name=collection_name,
                        ids=[memory_id],
                        with_vectors=True,
                    )

                    if points and points[0].vector:
                        # Search for similar vectors
                        search_result = qdrant.search(
                            collection_name=collection_name,
                            query_vector=points[0].vector,
                            limit=semantic_limit + 1,  # +1 to exclude self
                            with_payload=True,
                        )

                        for hit in search_result:
                            if hit.id != memory_id and hit.id not in seen_nodes:
                                semantic_neighbors.append(
                                    {
                                        **_node_view(hit.payload or {}, node_id=hit.id),
                                        "similarity": round(hit.score, 4),
                                    }
                                )
                except Exception as e:
                    logger.warning(f"Semantic neighbor search failed: {e}")

        elapsed = time.perf_counter() - query_start

        return jsonify(
            {
                # Raw properties stay for existing clients; the shared shape wins on overlap.
                "center": {**_json_safe(center_node), **_node_view(center_node)},
                "graph_neighbors": graph_neighbors,
                "semantic_neighbors": semantic_neighbors,
                "edges": edges,
                "meta": {
                    "depth": depth,
                    "limit": limit,
                    "total": total,
                    "truncated": truncated,
                    "query_time_ms": round(elapsed * 1000, 2),
                },
            }
        )

    @bp.route("/stats", methods=["GET"])
    def stats() -> Any:
        """Return graph statistics for dashboard display."""
        query_start = time.perf_counter()

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="Graph database unavailable")

        try:
            # Count by type
            type_query = """
                MATCH (m:Memory)
                RETURN m.type as type, count(*) as count
                ORDER BY count DESC
            """
            type_result = graph.query(type_query)
            type_counts = {row[0]: row[1] for row in type_result.result_set if row[0]}

            # Count relationships by type
            rel_query = """
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(*) as count
                ORDER BY count DESC
            """
            rel_result = graph.query(rel_query)
            rel_counts = {row[0]: row[1] for row in rel_result.result_set if row[0]}

            # Importance distribution
            importance_query = """
                MATCH (m:Memory)
                RETURN
                    sum(CASE WHEN m.importance >= 0.8 THEN 1 ELSE 0 END) as high,
                    sum(CASE WHEN m.importance >= 0.5 AND m.importance < 0.8 THEN 1 ELSE 0 END) as medium,
                    sum(CASE WHEN m.importance < 0.5 THEN 1 ELSE 0 END) as low
            """
            importance_result = graph.query(importance_query)
            importance_dist = {}
            if importance_result.result_set:
                row = importance_result.result_set[0]
                importance_dist = {"high": row[0], "medium": row[1], "low": row[2]}

            # Recent activity (last 7 days)
            activity_query = """
                MATCH (m:Memory)
                WHERE m.timestamp >= datetime() - duration('P7D')
                RETURN date(datetime(m.timestamp)) as day, count(*) as count
                ORDER BY day DESC
            """
            try:
                activity_result = graph.query(activity_query)
                recent_activity = [
                    {"date": str(row[0]), "count": row[1]} for row in activity_result.result_set
                ]
            except Exception:
                recent_activity = []

            # Total counts
            totals_query = """
                MATCH (m:Memory)
                RETURN count(m) as nodes
            """
            totals_result = graph.query(totals_query)
            total_nodes = totals_result.result_set[0][0] if totals_result.result_set else 0

            edges_query = "MATCH ()-[r]->() RETURN count(r)"
            edges_result = graph.query(edges_query)
            total_edges = edges_result.result_set[0][0] if edges_result.result_set else 0

            elapsed = time.perf_counter() - query_start

            return jsonify(
                {
                    "totals": {
                        "nodes": total_nodes,
                        "edges": total_edges,
                    },
                    "by_type": type_counts,
                    "by_relationship": rel_counts,
                    "importance_distribution": importance_dist,
                    "recent_activity": recent_activity,
                    "meta": {
                        "type_colors": TYPE_COLORS,
                        "relation_colors": RELATION_COLORS,
                        "query_time_ms": round(elapsed * 1000, 2),
                        "archive_threshold": CONSOLIDATION_ARCHIVE_THRESHOLD,
                    },
                }
            )

        except Exception as e:
            logger.error(f"graph/stats failed: {e}")
            abort(500, description=str(e))

    @bp.route("/types", methods=["GET"])
    def types() -> Any:
        """Return available memory types and their colors."""
        return jsonify(
            {
                "types": list(MEMORY_TYPES),
                "colors": TYPE_COLORS,
            }
        )

    @bp.route("/relations", methods=["GET"])
    def relations() -> Any:
        """Return available relationship types and their colors."""
        return jsonify(
            {
                "relations": sorted(PUBLIC_RELATIONS),
                "colors": RELATION_COLORS,
            }
        )

    return bp
