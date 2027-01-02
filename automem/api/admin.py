from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Optional

from flask import Blueprint, abort, jsonify, request

from automem.config import RECALL_EXCLUDED_TYPES
from automem.stores.memory_reader import fetch_memory_rows, find_memory_ids
from automem.stores.vector_payload import build_qdrant_payload
from automem.sync.accounting import find_vector_drift


def _parse_metadata(raw: Any) -> Dict[str, Any]:
    """Parse metadata from FalkorDB which may be a string or dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass
    return {}


def _parse_tags(raw: Any) -> List[str]:
    """Parse tags which may be a list or JSON string."""
    if isinstance(raw, list):
        return [str(t) for t in raw if t]
    if isinstance(raw, str) and raw:
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, list):
                return [str(t) for t in decoded if t]
        except json.JSONDecodeError:
            pass
    return []


def _fetch_memories_with_text(graph: Any, memory_ids: Iterable[Any]) -> List[Dict[str, Any]]:
    """Read what a point needs of each given memory. Leaves out those without a text."""
    return [
        {
            "id": row[0],
            "content": row[1],
            "tags": _parse_tags(row[2]),
            "importance": row[3] if row[3] is not None else 0.5,
            "timestamp": row[4],
            "type": row[5] or "Context",
            "confidence": row[6] if row[6] is not None else 0.6,
            "metadata": _parse_metadata(row[7]),
            "updated_at": row[8],
            "last_accessed": row[9],
            "t_valid": row[10] if len(row) > 10 else row[4],
            "t_invalid": row[11] if len(row) > 11 else None,
            "archived": row[12] if len(row) > 12 else False,
            "relevance_score": row[13] if len(row) > 13 else None,
        }
        for row in fetch_memory_rows(graph, memory_ids)
        if row[1]
    ]


def create_admin_blueprint_full(
    require_admin_token: Callable[[], None],
    get_qdrant_client: Callable[[], Any],
    get_memory_graph: Callable[[], Any],
    point_struct: Any,
    collection_name: str,
    generate_real_embeddings_batch: Optional[Callable[..., List[List[float]]]],
    utc_now: Callable[[], str],
    logger: Any,
    state: Any,
    enqueue_embedding: Callable[[str, str], None],
) -> Blueprint:
    bp = Blueprint("admin", __name__)

    @bp.route("/admin/reembed", methods=["POST"])
    def reembed() -> Any:
        """Embed memories again and replace their points, the newest ones first.

        Request body (JSON, optional):
            batch_size: int (default: 32, max: 100)
            limit: int - only this many of the newest memories (default: all)
            force: bool (default: False) - count memories without content towards `limit`.
                Both modes embed every memory that has content, also when its point is right.
        """
        require_admin_token()

        if generate_real_embeddings_batch is None:
            abort(503, description="Embedding provider is not configured")

        qdrant_client = get_qdrant_client()
        if qdrant_client is None:
            abort(503, description="Qdrant is not available - cannot store embeddings")

        payload = request.get_json(silent=True) or {}
        try:
            batch_size = min(int(payload.get("batch_size", 32)), 100)
        except (TypeError, ValueError):
            batch_size = 32
        try:
            limit = int(payload["limit"]) if payload.get("limit") else None
        except (TypeError, ValueError):
            limit = None
        if limit is not None and limit < 0:
            abort(400, description="'limit' must not be negative")
        force_reembed = bool(payload.get("force", False))

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        memory_ids = find_memory_ids(
            graph, newest_first=True, limit=limit, with_content=not force_reembed
        )
        processed = 0
        failed = 0
        failed_ids: List[str] = []

        for i in range(0, len(memory_ids), batch_size):
            batch_ids = memory_ids[i : i + batch_size]

            try:
                # Not earlier: the whole run can take long, and the text from its start must
                # not replace that of a later edit, nor bring a deleted memory back
                batch = _fetch_memories_with_text(graph, batch_ids)
                if not batch:
                    continue
                batch_ids = [mem["id"] for mem in batch]
                texts = [mem["content"] for mem in batch]
                embeddings = generate_real_embeddings_batch(texts, allow_placeholder_fallback=False)
                if len(embeddings) != len(batch):
                    raise ValueError(
                        f"Embedding provider returned {len(embeddings)} vectors for "
                        f"{len(batch)} memories"
                    )

                points = []
                for mem, embedding in zip(batch, embeddings):
                    # Preserve full payload from FalkorDB
                    payload_data = build_qdrant_payload(mem)
                    points.append(
                        point_struct(id=mem["id"], vector=embedding, payload=payload_data)
                    )

                qdrant_client.upsert(collection_name=collection_name, points=points)
                processed += len(points)
                logger.info(
                    f"Successfully reembedded batch of {len(points)} memories (preserving metadata)"
                )

            except Exception as e:
                logger.error(f"Failed to process batch starting at index {i}: {e}")
                failed += len(batch_ids)
                failed_ids.extend(batch_ids)

        total = processed + failed
        if not total:
            return jsonify(
                {
                    "status": "complete",
                    "message": "No memories found to reembed",
                    "processed": 0,
                    "total": 0,
                }
            )

        response = {
            "status": "complete",
            "processed": processed,
            "failed": failed,
            "total": total,
            "batch_size": batch_size,
            "metadata_preserved": True,
        }
        if failed_ids:
            response["failed_ids"] = failed_ids[:10]
            if len(failed_ids) > 10:
                response["failed_ids_truncated"] = True
        return jsonify(response)

    @bp.route("/admin/sync", methods=["POST"])
    def sync_missing() -> Any:
        """Embed memories that Qdrant misses, or holds with the vector of an older text.

        Missing points are added before the response. Outdated ones are queued for the
        embedding worker: this request embeds from one early snapshot, and saving that over
        an existing point could undo an edit that has finished meanwhile. Vectors of the
        present text are not modified.

        Request body (JSON, optional):
            batch_size: int (default: 32, max: 100)
            dry_run: bool (default: False) - if True, only report the counts

        Returns:
            JSON with sync results including counts and timing.
        """
        require_admin_token()

        qdrant_client = get_qdrant_client()
        if qdrant_client is None:
            abort(503, description="Qdrant is not available")

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        payload = request.get_json(silent=True) or {}
        try:
            batch_size = min(int(payload.get("batch_size", 32)), 100)
        except (TypeError, ValueError):
            batch_size = 32
        dry_run = bool(payload.get("dry_run", False))

        drift = find_vector_drift(
            graph, qdrant_client, collection_name, RECALL_EXCLUDED_TYPES, state
        )
        falkor_ids, qdrant_ids, missing_ids = drift.memory_ids, drift.point_ids, drift.missing
        orphaned_ids = qdrant_ids - falkor_ids  # In Qdrant but not FalkorDB

        if dry_run:
            return jsonify(
                {
                    "status": "dry_run",
                    "falkordb_count": len(falkor_ids),
                    "qdrant_count": len(qdrant_ids),
                    "missing_count": len(missing_ids),
                    "outdated_count": len(drift.outdated),
                    "orphaned_count": len(orphaned_ids),
                    "missing_sample": list(missing_ids)[:10],
                    "outdated_sample": list(drift.outdated)[:10],
                    "orphaned_sample": list(orphaned_ids)[:10],
                }
            )

        if not missing_ids and not drift.outdated:
            return jsonify(
                {
                    "status": "already_synced",
                    "falkordb_count": len(falkor_ids),
                    "qdrant_count": len(qdrant_ids),
                    "synced": 0,
                    "orphaned_count": len(orphaned_ids),
                }
            )

        if generate_real_embeddings_batch is None:
            abort(503, description="Embedding provider is not configured")

        for memory_id, content in drift.outdated.items():
            enqueue_embedding(memory_id, content)

        to_process = _fetch_memories_with_text(graph, missing_ids)

        # Generate embeddings and upsert to Qdrant
        synced = 0
        failed = 0
        failed_ids_list: List[str] = []

        for i in range(0, len(to_process), batch_size):
            batch = to_process[i : i + batch_size]
            texts = [mem["content"] for mem in batch]

            try:
                embeddings = generate_real_embeddings_batch(texts, allow_placeholder_fallback=False)
                if len(embeddings) != len(batch):
                    raise ValueError(
                        f"Embedding provider returned {len(embeddings)} vectors for "
                        f"{len(batch)} memories"
                    )

                points = []
                for mem, embedding in zip(batch, embeddings):
                    payload_data = build_qdrant_payload(mem)
                    points.append(
                        point_struct(id=mem["id"], vector=embedding, payload=payload_data)
                    )

                if points:
                    qdrant_client.upsert(collection_name=collection_name, points=points)
                    synced += len(points)
                    logger.info(f"Synced batch of {len(points)} missing memories to Qdrant")

            except Exception as e:
                logger.error(f"Failed to sync batch starting at index {i}: {e}")
                failed += len(batch)
                failed_ids_list.extend([mem["id"] for mem in batch])

        response = {
            "status": "complete",
            "falkordb_count": len(falkor_ids),
            "qdrant_count": len(qdrant_ids) + synced,
            "synced": synced,
            "failed": failed,
            "outdated_count": len(drift.outdated),
            "orphaned_count": len(orphaned_ids),
        }
        if failed_ids_list:
            response["failed_ids"] = failed_ids_list[:10]
            if len(failed_ids_list) > 10:
                response["failed_ids_truncated"] = True
        return jsonify(response)

    return bp
