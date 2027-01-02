#!/usr/bin/env python3
"""
Memory Consolidation Engine - Dream-inspired memory processing

Implements biological memory consolidation patterns:
- Exponential decay for aging memories
- Creative association discovery during "REM-like" processing
- Semantic clustering for memory compression
- Controlled forgetting with archival
"""

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set
from uuid import NAMESPACE_URL, uuid5

try:  # pragma: no cover - optional dependency in tests
    from qdrant_client.http import models as qdrant_models
except ImportError:  # pragma: no cover - degraded mode when qdrant is absent
    qdrant_models = None

from automem.backup import _resultset_cap
from automem.config import (
    IDENTITY_SYNTHESIS_ENABLED,
    RECALL_EXCLUDED_TYPES,
    normalize_relation_type,
)
from automem.utils.openai_endpoint import resolve_openai_base_url
from automem.utils.time import _parse_iso_datetime

logger = logging.getLogger(__name__)


class GraphLike(Protocol):
    """Protocol describing the single method we rely on from FalkorDB graphs."""

    def query(self, query: str, params: Optional[Dict[str, Any]] = None) -> Any: ...


class VectorStoreProtocol(Protocol):
    """Minimal protocol for the vector store client used by the consolidator."""

    def delete(
        self, collection_name: str, points_selector: Any
    ) -> Any:  # pragma: no cover - protocol definition
        ...

    def scroll(
        self,
        collection_name: str,
        limit: int = 10,
        offset: Any = None,
        with_vectors: bool = False,
        with_payload: bool = True,
    ) -> Any:  # pragma: no cover - protocol definition
        ...

    def retrieve(
        self,
        collection_name: str,
        ids: Any,
        with_vectors: bool = False,
        with_payload: bool = True,
    ) -> Any:  # pragma: no cover - protocol definition
        ...


@dataclass
class MemoryRow:
    """Normalized representation of a memory row returned by the graph."""

    id: str
    content: str
    timestamp: Optional[str] = None
    importance: Optional[float] = None
    type: Optional[str] = None
    embeddings: Optional[Any] = None
    confidence: Optional[float] = None
    last_accessed: Optional[str] = None


def _load_embedding(raw: Any) -> Optional[List[float]]:
    """Convert stored embedding payloads into a list of floats."""

    if raw is None:
        return None

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            logger.debug("Invalid embedding JSON payload")
            return None

    if isinstance(raw, (list, tuple)):
        try:
            return [float(v) for v in raw]
        except (TypeError, ValueError):
            return None

    return None


def _cluster_identity(memory_ids: Sequence[str]) -> tuple[str, str]:
    """Derive a deterministic (cluster_id, cluster_signature) from member IDs."""

    canonical = "\x00".join(sorted({str(mid) for mid in memory_ids}))
    signature = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    cluster_id = str(uuid5(NAMESPACE_URL, f"automem:cluster:{signature}"))
    return cluster_id, signature


def _cosine_similarity(vec1: Sequence[float], vec2: Sequence[float]) -> Optional[float]:
    """Return None when cosine is undefined. Orthogonal vectors have a valid score of zero."""
    if len(vec1) != len(vec2):
        return None

    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    denominator = norm_a * norm_b
    if not denominator or not math.isfinite(denominator):
        return None

    similarity = dot_product / denominator
    if not math.isfinite(similarity):
        return None
    return max(-1.0, min(1.0, similarity))


class MemoryConsolidator:
    """
    Consolidates memories through dream-inspired processes.

    Biological inspiration:
    - Sleep consolidates memories by strengthening important connections
    - Dreams create novel associations between disparate memories
    - Forgetting is controlled and serves learning
    """

    PROTECTED_TYPES = frozenset({"Decision", "Insight"})

    def __init__(
        self,
        graph: GraphLike,
        vector_store: Optional[VectorStoreProtocol] = None,
        *,
        collection_name: str = "memories",
        delete_threshold: float = 0.05,
        archive_threshold: float = 0.2,
        grace_period_days: int = 90,
        importance_protection_threshold: float = 0.7,
        protected_types: Optional[Set[str]] = None,
        base_decay_rate: float = 0.01,
        importance_floor_factor: float = 0.3,
    ):
        self.graph = graph
        self.vector_store = vector_store
        self.collection_name = collection_name
        self._graph_id = id(graph)  # Unique ID for cache invalidation

        # Decay parameters (tunable)
        self.base_decay_rate = base_decay_rate
        self.importance_floor_factor = importance_floor_factor
        self.reinforcement_bonus = 0.2  # Strength added when accessed
        self.relationship_preservation = 0.3  # Extra weight for connected memories

        # Clustering parameters
        self.min_cluster_size = 3
        self.similarity_threshold = 0.75

        # Forgetting thresholds
        self.archive_threshold = float(archive_threshold)  # Archive below this relevance
        self.delete_threshold = float(delete_threshold)  # Delete below this (very old, unused)

        # Memory protection parameters (prevent accidental data loss)
        self.grace_period_days = int(grace_period_days)
        self.importance_protection_threshold = float(importance_protection_threshold)
        self.protected_types = (
            frozenset(protected_types) if protected_types is not None else self.PROTECTED_TYPES
        )

    def _get_openai_client(self) -> Optional[Any]:
        """Obtain an OpenAI-compatible client for LLM calls."""
        try:
            import openai

            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                logger.warning("OPENAI_API_KEY not set; identity synthesis unavailable")
                return None
            return openai.OpenAI(
                api_key=api_key,
                base_url=resolve_openai_base_url(os.environ.get("OPENAI_BASE_URL")),
            )
        except Exception:
            logger.exception("Failed to create OpenAI client")
            return None

    def _query_graph(
        self, query: str, params: Optional[Dict[str, Any]] = None
    ) -> List[Sequence[Any]]:
        """Execute graph query and return the raw result set from FalkorDB."""

        params = params or {}
        try:
            result = self.graph.query(query, params)
        except Exception as exc:  # pragma: no cover - surface errors to caller
            logger.exception("Graph query failed: %s", exc)
            raise

        rows = getattr(result, "result_set", result)
        return list(rows or [])

    @lru_cache(maxsize=10000)
    def _get_relationship_count_cached_impl(self, memory_id: str, hour_key: int) -> int:
        """
        Implementation of relationship count query with caching.

        The hour_key parameter causes cache invalidation every hour,
        balancing freshness with performance (~80% query reduction).
        """
        relationship_query = """
            MATCH (m:Memory {id: $id})-[r]-(other:Memory)
            RETURN COUNT(DISTINCT r) as rel_count
        """
        rel_result = self._query_graph(relationship_query, {"id": memory_id})
        if rel_result and len(rel_result[0]) > 0 and rel_result[0][0] is not None:
            return int(rel_result[0][0])
        return 0

    def _get_relationship_count(self, memory_id: str) -> int:
        """Get relationship count for a memory with hourly cache invalidation."""
        hour_key = int(time.time() / 3600)  # Changes every hour
        try:
            return self._get_relationship_count_cached_impl(memory_id, hour_key)
        except Exception:
            logger.exception("Failed to get relationship count for %s", memory_id)
            return 0

    def calculate_relevance_score(
        self, memory: Dict[str, Any], current_time: datetime = None
    ) -> float:
        """
        Calculate relevance score using exponential decay.

        Factors:
        - Time decay (exponential)
        - Access frequency (reinforcement)
        - Relationship density (connections preserve memories)
        - Importance (explicit user signal)
        """
        if current_time is None:
            current_time = datetime.now(timezone.utc)

        # Parse timestamps
        created_at = _parse_iso_datetime(memory.get("timestamp")) or current_time
        last_accessed = (
            _parse_iso_datetime(memory.get("last_accessed"))
            or _parse_iso_datetime(memory.get("timestamp"))
            or current_time
        )

        # Calculate age-based decay (hours-scale resolution keeps frequent runs meaningful)
        age_days = max(0.0, (current_time - created_at).total_seconds() / 86400)
        decay_factor = math.exp(-self.base_decay_rate * age_days)

        # Calculate access-based reinforcement using the same finer-grained clock
        access_recency_days = max(0.0, (current_time - last_accessed).total_seconds() / 86400)
        access_factor = 1.0 if access_recency_days < 1 else math.exp(-0.05 * access_recency_days)

        # Get relationship count for this memory (with caching for performance)
        rel_count = float(self._get_relationship_count(memory["id"]))
        relationship_factor = 1.0 + (self.relationship_preservation * math.log1p(max(rel_count, 0)))

        # Importance factor (user-defined priority)
        importance = float(memory.get("importance", 0.5) or 0.0)

        # Confidence factor (well-classified memories are preserved)
        confidence = float(memory.get("confidence", 0.5) or 0.0)

        # Combined relevance score
        relevance = (
            decay_factor
            * (0.3 + 0.3 * access_factor)  # Access contributes 30%
            * relationship_factor
            * (0.5 + importance)  # Importance scales from 0.5 to 1.5
            * (0.7 + 0.3 * confidence)  # Confidence adds up to 30%
        )

        # Importance-based floor: high-importance memories never decay below
        # importance * floor_factor (e.g. importance 0.8 * 0.3 = floor 0.24)
        floor = importance * self.importance_floor_factor
        relevance = max(relevance, floor)

        return min(1.0, relevance)  # Cap at 1.0

    def _should_protect_memory(
        self,
        memory: Dict[str, Any],
        current_time: datetime,
    ) -> tuple[bool, str]:
        """Return whether a memory should be protected from archiving/deletion."""
        protected_flag = memory.get("protected")
        if isinstance(protected_flag, str):
            protected_flag = protected_flag.strip().lower() not in {
                "",
                "0",
                "false",
                "no",
            }
        if protected_flag:
            reason = memory.get("protected_reason") or "explicitly protected"
            return True, str(reason)

        importance_raw = memory.get("importance")
        if importance_raw is None:
            importance = 0.5
        else:
            try:
                importance = float(importance_raw)
            except (TypeError, ValueError):
                importance = 0.5

        if importance >= self.importance_protection_threshold:
            return (
                True,
                f"high importance ({importance:.2f} >= {self.importance_protection_threshold})",
            )

        timestamp_str = memory.get("timestamp")
        if timestamp_str:
            created_at = _parse_iso_datetime(timestamp_str)
            if created_at:
                age_days = (current_time - created_at).days
                if age_days < self.grace_period_days:
                    return (
                        True,
                        f"within grace period ({age_days} < {self.grace_period_days} days)",
                    )

        memory_type = memory.get("type")
        if memory_type and str(memory_type) in self.protected_types:
            return True, f"protected type: {memory_type}"

        return False, ""

    def discover_creative_associations(self, sample_size: int = 20) -> List[Dict[str, Any]]:
        """
        Discover non-obvious connections between memories.

        Like REM sleep, randomly activates disparate memories
        and looks for hidden patterns or connections.
        """
        associations: List[Dict[str, Any]] = []

        sample_query = """
            MATCH (m:Memory)
            WHERE m.relevance_score > 0.3
            RETURN m.id as id, m.content as content, m.type as type,
                   m.embeddings as embeddings, m.timestamp as timestamp
            ORDER BY rand()
            LIMIT $limit
        """

        sample_rows = self._query_graph(sample_query, {"limit": sample_size})
        if len(sample_rows) < 2:
            return associations

        memories: List[MemoryRow] = []
        for row in sample_rows:
            timestamp = row[4] if len(row) > 4 else None
            memories.append(
                MemoryRow(
                    id=str(row[0]),
                    content=row[1] or "",
                    type=row[2] or "Memory",
                    embeddings=_load_embedding(row[3]),
                    timestamp=timestamp,
                )
            )

        # Prefer Qdrant embeddings over graph-stored ones (standard pipeline
        # stores vectors exclusively in Qdrant, not on graph nodes)
        if self.vector_store is not None:
            mem_ids = [m.id for m in memories]
            try:
                points = self.vector_store.retrieve(
                    collection_name=self.collection_name,
                    ids=mem_ids,
                    with_vectors=True,
                    with_payload=False,
                )
                vec_by_id = {str(p.id): p.vector for p in points if p.vector}
                for m in memories:
                    if m.id in vec_by_id:
                        m.embeddings = vec_by_id[m.id]
            except Exception:
                logger.debug("Failed to fetch embeddings from Qdrant for creative associations")

        for idx, mem1 in enumerate(memories):
            for mem2 in memories[idx + 1 :]:
                # Dissimilar decisions can both be true. Never turn this pair into
                # a contradiction or let it fall through to a temporal discovery.
                if mem1.type == mem2.type == "Decision":
                    continue
                if not mem1.embeddings or not mem2.embeddings:
                    continue

                existing_check = """
                    MATCH (m1:Memory {id: $id1})-[r]-(m2:Memory {id: $id2})
                    RETURN COUNT(r) as count
                """
                existing_rows = self._query_graph(
                    existing_check,
                    {"id1": mem1.id, "id2": mem2.id},
                )
                if existing_rows and existing_rows[0] and existing_rows[0][0]:
                    continue

                try:
                    similarity = _cosine_similarity(mem1.embeddings, mem2.embeddings)
                except (ArithmeticError, TypeError, ValueError):
                    logger.debug("Unable to compare embeddings for %s and %s", mem1.id, mem2.id)
                    continue
                if similarity is None:
                    continue

                connection_kind: Optional[str] = None
                if {mem1.type, mem2.type} == {
                    "Insight",
                    "Pattern",
                } and similarity > 0.5:
                    connection_kind = "explains"
                    confidence = 0.7
                elif similarity > 0.7 and (mem1.type or "") != (mem2.type or ""):
                    connection_kind = "shares_theme"
                    confidence = min(1.0, similarity)
                else:
                    t1 = _parse_iso_datetime(mem1.timestamp)
                    t2 = _parse_iso_datetime(mem2.timestamp)
                    if t1 and t2:
                        if abs((t1 - t2).days) < 7 and similarity < 0.4:
                            connection_kind = "parallel_context"
                            confidence = 0.5

                if connection_kind:
                    associations.append(
                        {
                            "memory1_id": mem1.id,
                            "memory2_id": mem2.id,
                            "type": "DISCOVERED",
                            "kind": connection_kind,
                            "confidence": confidence,
                            "similarity": similarity,
                            "discovered_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )

        return associations

    def cluster_similar_memories(self) -> List[Dict[str, Any]]:
        """
        Cluster highly similar memories for potential compression.

        Uses connected-component clustering on embeddings to find groups of
        semantically similar memories that could be consolidated.

        Embeddings are fetched from Qdrant (the vector store) rather than
        from graph node properties, since the standard AutoMem pipeline
        stores vectors exclusively in Qdrant.
        """
        clusters = []

        memories: List[MemoryRow] = []
        embeddings: List[List[float]] = []

        if self.vector_store is not None:
            # Primary path: fetch metadata from graph, embeddings from Qdrant
            metadata_query = """
                MATCH (m:Memory)
                WHERE m.relevance_score > 0.3
                RETURN m.id as id, m.content as content, m.type as type
            """

            result = self._query_graph(metadata_query, {})
            if len(result) < self.min_cluster_size:
                return clusters

            meta_by_id: Dict[str, Dict[str, Any]] = {}
            for row in result:
                mid = str(row[0]) if row[0] else None
                if mid:
                    meta_by_id[mid] = {
                        "content": row[1] or "",
                        "type": row[2] if len(row) > 2 else "Memory",
                    }

            try:
                offset = None
                while True:
                    scroll_kwargs: Dict[str, Any] = {
                        "collection_name": self.collection_name,
                        "limit": 500,
                        "with_vectors": True,
                        "with_payload": False,
                    }
                    if offset is not None:
                        scroll_kwargs["offset"] = offset

                    points, next_offset = self.vector_store.scroll(**scroll_kwargs)
                    for point in points:
                        pid = str(point.id)
                        vec = point.vector
                        if pid in meta_by_id and vec:
                            meta = meta_by_id[pid]
                            memories.append(
                                MemoryRow(
                                    id=pid,
                                    content=meta["content"],
                                    embeddings=vec,
                                    type=meta["type"],
                                )
                            )
                            embeddings.append(vec)

                    if next_offset is None:
                        break
                    offset = next_offset
            except Exception:
                logger.exception("Failed to fetch embeddings from vector store for clustering")
                return clusters
        else:
            # Fallback: graph-stored embeddings (legacy/test path)
            embedding_query = """
                MATCH (m:Memory)
                WHERE m.embeddings IS NOT NULL
                    AND m.relevance_score > 0.3
                RETURN m.id as id, m.content as content,
                       m.embeddings as embeddings, m.type as type
            """

            result = self._query_graph(embedding_query, {})
            if len(result) < self.min_cluster_size:
                return clusters

            for row in result:
                embedding = _load_embedding(row[2] if len(row) > 2 else None)
                if embedding is None:
                    continue
                memories.append(
                    MemoryRow(
                        id=str(row[0]),
                        content=row[1] or "",
                        embeddings=embedding,
                        type=row[3] if len(row) > 3 else "Memory",
                    )
                )
                embeddings.append(embedding)

        if len(embeddings) < self.min_cluster_size:
            return clusters

        adjacency: Dict[int, Set[int]] = {idx: set() for idx in range(len(memories))}
        for i in range(len(memories)):
            for j in range(i + 1, len(memories)):
                similarity = _cosine_similarity(embeddings[i], embeddings[j])
                if similarity is not None and similarity >= self.similarity_threshold:
                    adjacency[i].add(j)
                    adjacency[j].add(i)

        components: List[List[MemoryRow]] = []
        visited: Set[int] = set()

        for idx in range(len(memories)):
            if idx in visited:
                continue

            stack = [idx]
            component: List[int] = []

            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                component.append(current)
                stack.extend(adjacency[current] - visited)

            if len(component) >= self.min_cluster_size:
                components.append([memories[i] for i in sorted(component)])

        for cluster_mems in components:
            ordered_mems = sorted(cluster_mems, key=lambda m: m.id)

            # Calculate cluster theme
            types = [m.type or "Memory" for m in ordered_mems]
            dominant_type = max(sorted(set(types)), key=types.count)

            # Find temporal range
            timestamps = []
            for m in ordered_mems:
                parsed = _parse_iso_datetime(m.timestamp)
                if parsed:
                    timestamps.append(parsed)

            if timestamps:
                time_span_days = (max(timestamps) - min(timestamps)).days
            else:
                time_span_days = 0

            memory_ids = [m.id for m in ordered_mems]
            cluster_id, cluster_signature = _cluster_identity(memory_ids)

            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_signature": cluster_signature,
                    "memory_ids": memory_ids,
                    "size": len(ordered_mems),
                    "dominant_type": dominant_type,
                    "time_span_days": time_span_days,
                    "sample_content": ordered_mems[0].content[:100],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        return clusters

    def apply_controlled_forgetting(self, dry_run: bool = True) -> Dict[str, Any]:
        """
        Archive or delete low-relevance memories.

        Returns statistics about what was archived/deleted.
        """
        stats = {
            "examined": 0,
            "archived": [],
            "deleted": [],
            "preserved": 0,
            "protected": [],
        }

        # Get all memories with scores
        all_memories_query = """
            MATCH (m:Memory)
            RETURN m.id as id, m.content as content,
                   m.relevance_score as score, m.timestamp as timestamp,
                   m.type as type, m.importance as importance,
                   m.last_accessed as last_accessed,
                   m.protected as protected, m.protected_reason as protected_reason
        """

        result = self._query_graph(all_memories_query, {})
        current_time = datetime.now(timezone.utc)

        for row in result:
            stats["examined"] += 1

            # Result row order: id, content, score, timestamp, type, importance, last_accessed,
            #                   protected, protected_reason
            memory = {
                "id": row[0],
                "content": row[1],
                "relevance_score": row[2],
                "timestamp": row[3],
                "type": row[4],
                "importance": row[5],
                "last_accessed": row[6] if len(row) > 6 else None,
                "protected": row[7] if len(row) > 7 else None,
                "protected_reason": row[8] if len(row) > 8 else None,
            }

            # Calculate current relevance
            relevance = self.calculate_relevance_score(memory, current_time)
            should_protect, protection_reason = self._should_protect_memory(memory, current_time)

            # Determine fate
            if relevance < self.delete_threshold:
                if should_protect:
                    stats["protected"].append(
                        {
                            "id": memory["id"],
                            "content_preview": (memory["content"] or "")[:50],
                            "relevance": relevance,
                            "type": memory.get("type", "Memory"),
                            "protection_reason": protection_reason,
                            "action": "delete",
                        }
                    )
                    stats["preserved"] += 1
                    if not dry_run:
                        update_query = """
                            MATCH (m:Memory {id: $id})
                            SET m.relevance_score = $score
                        """
                        self._query_graph(update_query, {"id": memory["id"], "score": relevance})
                    continue

                stats["deleted"].append(
                    {
                        "id": memory["id"],
                        "content_preview": memory["content"][:50],
                        "relevance": relevance,
                        "type": memory.get("type", "Memory"),
                    }
                )

                if not dry_run:
                    # Delete from graph
                    delete_query = """
                        MATCH (m:Memory {id: $id})
                        DETACH DELETE m
                    """
                    self._query_graph(delete_query, {"id": memory["id"]})

                    # Delete from vector store if present
                    if self.vector_store:
                        try:
                            if qdrant_models is not None:
                                selector = qdrant_models.PointIdsList(points=[memory["id"]])
                            else:  # Fallback for dummy clients during tests
                                selector = {"points": [memory["id"]]}

                            self.vector_store.delete(
                                collection_name=self.collection_name,
                                points_selector=selector,
                            )
                        except Exception:
                            logger.warning(
                                "Vector store deletion failed for %s", memory["id"], exc_info=True
                            )

            elif relevance < self.archive_threshold:
                if should_protect:
                    stats["protected"].append(
                        {
                            "id": memory["id"],
                            "content_preview": (memory["content"] or "")[:50],
                            "relevance": relevance,
                            "type": memory.get("type", "Memory"),
                            "protection_reason": protection_reason,
                            "action": "archive",
                        }
                    )
                    stats["preserved"] += 1
                    if not dry_run:
                        update_query = """
                            MATCH (m:Memory {id: $id})
                            SET m.relevance_score = $score
                        """
                        self._query_graph(update_query, {"id": memory["id"], "score": relevance})
                        if self.vector_store:
                            try:
                                self.vector_store.set_payload(
                                    collection_name=self.collection_name,
                                    points=[memory["id"]],
                                    payload={"relevance_score": relevance},
                                )
                            except Exception:
                                logger.warning(
                                    "Vector store relevance sync failed for %s",
                                    memory["id"],
                                    exc_info=True,
                                )
                    continue

                stats["archived"].append(
                    {
                        "id": memory["id"],
                        "content_preview": memory["content"][:50],
                        "relevance": relevance,
                        "type": memory.get("type", "Memory"),
                    }
                )

                if not dry_run:
                    # Mark as archived (keep in graph but flag it)
                    archive_query = """
                        MATCH (m:Memory {id: $id})
                        SET m.archived = true,
                            m.archived_at = $archived_at,
                            m.relevance_score = $score
                    """
                    self._query_graph(
                        archive_query,
                        {
                            "id": memory["id"],
                            "archived_at": current_time.isoformat(),
                            "score": relevance,
                        },
                    )
                    if self.vector_store:
                        try:
                            self.vector_store.set_payload(
                                collection_name=self.collection_name,
                                points=[memory["id"]],
                                payload={
                                    "relevance_score": relevance,
                                    "archived": True,
                                },
                            )
                        except Exception:
                            logger.warning(
                                "Vector store archive sync failed for %s",
                                memory["id"],
                                exc_info=True,
                            )
            else:
                stats["preserved"] += 1

                if not dry_run:
                    # Update relevance score
                    update_query = """
                        MATCH (m:Memory {id: $id})
                        SET m.relevance_score = $score
                    """
                    self._query_graph(update_query, {"id": memory["id"], "score": relevance})
                    if self.vector_store:
                        try:
                            self.vector_store.set_payload(
                                collection_name=self.collection_name,
                                points=[memory["id"]],
                                payload={"relevance_score": relevance},
                            )
                        except Exception:
                            logger.warning(
                                "Vector store relevance sync failed for %s",
                                memory["id"],
                                exc_info=True,
                            )

        if stats["protected"]:
            logger.info(
                "Memory protection activated: %d memories saved (examined=%d, deleted=%d, archived=%d, preserved=%d)",
                len(stats["protected"]),
                stats["examined"],
                len(stats["deleted"]),
                len(stats["archived"]),
                stats["preserved"],
            )

        return stats

    def consolidate(
        self,
        mode: str = "full",
        dry_run: bool = True,
        decay_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run full consolidation cycle.

        Modes:
        - 'full': All consolidation steps
        - 'decay': Just update relevance scores
        - 'creative': Just discover associations
        - 'cluster': Just find clusters
        - 'forget': Just archive/delete
        """
        results = {
            "mode": mode,
            "dry_run": dry_run,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "steps": {},
        }

        try:
            # Step 1: Update relevance scores (decay)
            if mode in ["full", "decay"]:
                logger.info("Applying exponential decay to memories...")
                threshold = decay_threshold if mode == "decay" else None
                decay_stats = self._apply_decay(importance_threshold=threshold, dry_run=dry_run)
                results["steps"]["decay"] = decay_stats

            # Step 2: Discover creative associations
            if mode in ["full", "creative"]:
                logger.info("Discovering creative associations...")
                associations = self.discover_creative_associations(sample_size=30)

                # Create the discovered relationships
                created = 0
                for assoc in associations:
                    if not dry_run:
                        # Only inferred discoveries belong to this writer. Explicit
                        # assertions such as CONTRADICTS go through the association API.
                        rel_type, rel_props = normalize_relation_type(
                            str(assoc.get("type") or ""),
                            {"kind": assoc.get("kind")} if assoc.get("kind") else {},
                        )
                        if rel_type != "DISCOVERED":
                            continue

                        # Build a typed MERGE with standard properties
                        set_clauses = [
                            "r.updated_at = $updated_at",
                        ]
                        params = {
                            "id1": assoc["memory1_id"],
                            "id2": assoc["memory2_id"],
                            "updated_at": assoc.get("discovered_at"),
                        }
                        kind = rel_props.get("kind")
                        set_clauses.append("r.origin = $origin")
                        params["origin"] = "consolidation"
                        if kind:
                            set_clauses.append("r.kind = $kind")
                            params["kind"] = kind
                        # Attach confidence/similarity when applicable
                        if assoc.get("confidence") is not None:
                            set_clauses.append("r.confidence = $confidence")
                            params["confidence"] = float(assoc.get("confidence") or 0.0)
                        if assoc.get("similarity") is not None:
                            set_clauses.append("r.similarity = $similarity")
                            params["similarity"] = float(assoc.get("similarity") or 0.0)

                        query = f"""
                            MATCH (m1:Memory {{id: $id1}})
                            MATCH (m2:Memory {{id: $id2}})
                            MERGE (m1)-[r:DISCOVERED]->(m2)
                            SET {', '.join(set_clauses)}
                        """
                        try:
                            self.graph.query(query, params)
                            created += 1
                        except Exception:
                            # Log at debug level; non-fatal for consolidation run
                            logger.debug(
                                "Failed to create %s edge between %s and %s",
                                rel_type,
                                params.get("id1"),
                                params.get("id2"),
                            )

                results["steps"]["creative"] = {
                    "discovered": len(associations),
                    "created": created,
                    "sample_associations": associations[:3] if associations else [],
                }

            # Step 3: Cluster similar memories
            if mode in ["full", "cluster"]:
                logger.info("Clustering similar memories...")
                clusters = self.cluster_similar_memories()

                # Upsert cluster meta-memories if significant so reruns are idempotent
                meta_created = 0
                meta_updated = 0
                for cluster in clusters:
                    if cluster["size"] >= 5 and not dry_run:
                        # Create or update a meta-memory representing the cluster
                        meta_content = f"Meta-pattern: {cluster['dominant_type']} cluster with {cluster['size']} memories over {cluster['time_span_days']} days. Theme: {cluster['sample_content']}"

                        meta_query = """
                            MERGE (m:Memory {id: $id})
                            ON CREATE SET
                                m.content = $content,
                                m.type = 'MetaPattern',
                                m.confidence = 0.8,
                                m.cluster_size = $size,
                                m.cluster_signature = $signature,
                                m.timestamp = $timestamp,
                                m.updated_at = $timestamp,
                                m.relevance_score = 0.9,
                                m.consolidation_count = 1
                            ON MATCH SET
                                m.content = $content,
                                m.cluster_size = $size,
                                m.cluster_signature = $signature,
                                m.updated_at = $timestamp,
                                m.relevance_score = 0.9,
                                m.consolidation_count = coalesce(m.consolidation_count, 1) + 1
                            SET m:MetaMemory
                            RETURN m.consolidation_count = 1 AS created
                        """

                        meta_result = self.graph.query(
                            meta_query,
                            {
                                "id": cluster["cluster_id"],
                                "signature": cluster.get("cluster_signature"),
                                "content": meta_content,
                                "size": cluster["size"],
                                "timestamp": cluster["created_at"],
                            },
                        )
                        rows = getattr(meta_result, "result_set", meta_result) or []
                        was_created = bool(rows[0][0]) if rows and rows[0] else True

                        # Link meta-memory to cluster members idempotently
                        for mem_id in cluster["memory_ids"]:
                            link_query = """
                                MATCH (meta:MetaMemory {id: $meta_id})
                                MATCH (m:Memory {id: $mem_id})
                                MERGE (meta)-[:SUMMARIZES]->(m)
                            """
                            try:
                                self.graph.query(
                                    link_query,
                                    {
                                        "meta_id": cluster["cluster_id"],
                                        "mem_id": mem_id,
                                    },
                                )
                            except Exception:
                                pass

                        if was_created:
                            meta_created += 1
                        else:
                            meta_updated += 1

                results["steps"]["cluster"] = {
                    "clusters_found": len(clusters),
                    "meta_memories_created": meta_created,
                    "meta_memories_updated": meta_updated,
                    "sample_clusters": clusters[:2] if clusters else [],
                }

            # Step 4: Identity consolidation (entity dedup + identity synthesis)
            if mode == "identity" or (mode == "full" and IDENTITY_SYNTHESIS_ENABLED):
                logger.info("Running identity consolidation...")
                try:
                    from automem.consolidation.identity_synthesis import run_identity_consolidation

                    # Get OpenAI client from environment
                    openai_client = self._get_openai_client()
                    if openai_client is not None:
                        identity_result = run_identity_consolidation(
                            self.graph,
                            openai_client,
                            dry_run=dry_run,
                        )
                        results["steps"]["identity"] = identity_result
                    else:
                        results["steps"]["identity"] = {
                            "skipped": True,
                            "reason": "No OpenAI client available",
                        }
                except Exception as exc:
                    logger.exception("Identity consolidation failed")
                    results["steps"]["identity"] = {"error": str(exc)}
            elif mode == "full":
                results["steps"]["identity"] = {
                    "skipped": True,
                    "reason": "Identity synthesis is disabled",
                }

            # Step 5: Controlled forgetting
            if mode in ["full", "forget"]:
                logger.info("Applying controlled forgetting...")
                forget_stats = self.apply_controlled_forgetting(dry_run=dry_run)
                results["steps"]["forget"] = forget_stats

            results["completed_at"] = datetime.now(timezone.utc).isoformat()
            results["success"] = True

        except Exception as e:
            logger.error(f"Consolidation error: {e}")
            results["error"] = str(e)
            results["success"] = False
            # A failed run still ended at a known time; its duration is read from this.
            results["completed_at"] = datetime.now(timezone.utc).isoformat()

        return results

    def _read_decay_rows(self, importance_threshold: Optional[float]) -> List[Sequence[Any]]:
        """Check the complete candidate set before writing any scores."""
        filters = ["(m.archived IS NULL OR m.archived = false)"]
        params: Dict[str, Any] = {}

        if importance_threshold is not None:
            filters.append("m.importance IS NOT NULL AND m.importance >= $importance_threshold")
            params["importance_threshold"] = float(importance_threshold)

        where_clause = " AND ".join(filters)
        bounds = self._query_graph(
            f"""
            MATCH (m:Memory)
            WHERE {where_clause}
            RETURN count(m) AS decay_count, max(id(m)) AS last_id
            """,
            params,
        )
        expected, last = bounds[0]
        if expected == 0:
            return []

        # LIMIT alone still scans and sorts the entire remaining collection.
        # Use nonnegative [lo, hi) ranges. FalkorDB 4.14.12 returns an empty
        # first page for id(m) > -1, even when node zero exists.
        page_size = _resultset_cap(self.graph, 5000)
        page_query = f"""
            MATCH (m:Memory)
            WHERE {where_clause} AND id(m) >= $lo AND id(m) < $hi
            RETURN id(m) AS node_id, m.id AS id, m.timestamp AS timestamp,
                   m.importance AS importance, m.last_accessed AS last_accessed,
                   m.relevance_score AS old_score, m.type AS memory_type
            ORDER BY node_id
        """
        rows: List[Sequence[Any]] = []
        lo = 0
        while lo <= last:
            hi = min(lo + page_size, last + 1)
            page = self._query_graph(page_query, {**params, "lo": lo, "hi": hi})
            if not page:
                # Archived, filtered or deleted nodes can leave a whole range empty.
                lo = hi
                continue
            # The configured result cap may be unreadable. Even on a short page
            # only advance past the rows we received.
            for row in page:
                if not lo <= row[0] < hi:
                    raise RuntimeError("Decay scan returned out-of-order node IDs")
                lo = row[0] + 1
                rows.append(row)

        if len(rows) != expected:
            raise RuntimeError(
                f"Incomplete decay scan: expected {expected} memories, read {len(rows)}"
            )
        return rows

    def _apply_decay(
        self, importance_threshold: Optional[float] = None, dry_run: bool = False
    ) -> Dict[str, Any]:
        """Apply decay to all memories and return statistics.

        With ``dry_run`` the statistics are computed but no score is written.
        """
        stats = {
            "processed": 0,
            "vector_sync_failures": 0,
            "avg_relevance_before": 0,
            "avg_relevance_after": 0,
            "distribution": {
                "high": 0,  # > 0.7
                "medium": 0,  # 0.3 - 0.7
                "low": 0,  # 0.1 - 0.3
                "archive": 0,  # < 0.1
            },
        }

        memories = self._read_decay_rows(importance_threshold)
        if not memories:
            return stats

        total_before = 0
        total_after = 0

        for _, memory_id, timestamp, importance, last_accessed, old_score, memory_type in memories:
            stats["processed"] += 1
            memory = {
                "id": memory_id,
                "timestamp": timestamp,
                "importance": importance,
                "last_accessed": last_accessed,
            }
            total_before += float(old_score) if old_score else 0.5

            # Calculate new score
            new_score = self.calculate_relevance_score(memory)
            total_after += new_score

            # Categorize
            if new_score > 0.7:
                stats["distribution"]["high"] += 1
            elif new_score > 0.3:
                stats["distribution"]["medium"] += 1
            elif new_score > 0.1:
                stats["distribution"]["low"] += 1
            else:
                stats["distribution"]["archive"] += 1

            if dry_run:
                continue

            # Update in graph
            update_query = """
                MATCH (m:Memory {id: $id})
                SET m.relevance_score = $score
            """
            self._query_graph(update_query, {"id": memory["id"], "score": new_score})

            # Match vector sync accounting. Internal summaries still need graph scores.
            if isinstance(memory_type, str) and memory_type in RECALL_EXCLUDED_TYPES:
                continue
            if self.vector_store:
                try:
                    self.vector_store.set_payload(
                        collection_name=self.collection_name,
                        points=[memory["id"]],
                        payload={"relevance_score": new_score},
                    )
                except Exception:
                    stats["vector_sync_failures"] += 1
                    logger.warning(
                        "Vector store relevance sync failed for %s", memory["id"], exc_info=True
                    )

        if stats["processed"] > 0:
            stats["avg_relevance_before"] = total_before / stats["processed"]
            stats["avg_relevance_after"] = total_after / stats["processed"]

        return stats


class ConsolidationScheduler:
    """
    Schedules and manages periodic consolidation runs.

    Different consolidation frequencies for different operations:
    - Decay: Daily (quick, just updates scores)
    - Creative: Weekly (finds new associations)
    - Clustering: Monthly (reorganizes knowledge)
    - Forgetting: Quarterly (permanent changes)
    """

    def __init__(self, consolidator: MemoryConsolidator):
        self.consolidator = consolidator
        self.schedules = {
            "decay": {"interval": timedelta(days=1), "last_run": None},
            "creative": {"interval": timedelta(days=7), "last_run": None},
            "cluster": {"interval": timedelta(days=30), "last_run": None},
            "forget": {"interval": timedelta(days=90), "last_run": None},
            "identity": {"interval": timedelta(days=7), "last_run": None},
        }
        self.history = []

    def should_run(self, task_type: str) -> bool:
        """Check if a task should run based on schedule."""
        if task_type not in self.schedules:
            return False

        schedule = self.schedules[task_type]
        if schedule["interval"] <= timedelta(0):
            return False
        if schedule["last_run"] is None:
            return True

        time_since = datetime.now(timezone.utc) - schedule["last_run"]
        return time_since >= schedule["interval"]

    def run_scheduled_tasks(
        self, force: Optional[str] = None, decay_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Run scheduled consolidation tasks.

        Args:
            force: Force run a specific task type regardless of schedule
            decay_threshold: Optional importance filter for decay runs
        """
        results = []

        tasks_to_run = []
        if force and force in self.schedules:
            tasks_to_run = [force]
        else:
            tasks_to_run = [t for t in self.schedules if self.should_run(t)]

        for task_type in tasks_to_run:
            logger.info(f"Running scheduled {task_type} consolidation...")

            # Run with appropriate mode
            if task_type == "decay":
                result = self.consolidator.consolidate(
                    mode=task_type,
                    dry_run=False,
                    decay_threshold=decay_threshold,
                )
            else:
                result = self.consolidator.consolidate(mode=task_type, dry_run=False)

            # Don't advance schedule if the identity task was skipped or failed
            identity_not_completed = (
                task_type == "identity"
                and isinstance(result, dict)
                and (
                    result.get("steps", {}).get("identity", {}).get("skipped")
                    or result.get("steps", {}).get("identity", {}).get("error")
                )
            )
            if not identity_not_completed:
                self.schedules[task_type]["last_run"] = datetime.now(timezone.utc)

            # Record in history
            self.history.append(
                {
                    "task": task_type,
                    "run_at": datetime.now(timezone.utc).isoformat(),
                    "result": result,
                }
            )

            results.append(result)

        return results

    def get_next_runs(self) -> Dict[str, str]:
        """Get when each task will next run."""
        next_runs = {}

        for task_type, schedule in self.schedules.items():
            if schedule["interval"] <= timedelta(0):
                next_runs[task_type] = "Disabled"
                continue
            if schedule["last_run"] is None:
                next_runs[task_type] = "Due now"
            else:
                next_run = schedule["last_run"] + schedule["interval"]
                if next_run <= datetime.now(timezone.utc):
                    next_runs[task_type] = "Due now"
                else:
                    time_until = next_run - datetime.now(timezone.utc)
                    days = time_until.days
                    hours = time_until.seconds // 3600

                    if days > 0:
                        next_runs[task_type] = f"In {days} day(s)"
                    else:
                        next_runs[task_type] = f"In {hours} hour(s)"

        return next_runs
