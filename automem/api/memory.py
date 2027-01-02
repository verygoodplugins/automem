from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set

from flask import Blueprint, abort, g, jsonify, request
from flask.typing import ResponseReturnValue

from automem.api.inline_associations import plan_inline_store
from automem.api.stream import emit_event, preview_text
from automem.config import (
    CLASSIFICATION_MODEL,
    MEMORY_AUTO_SUMMARIZE,
    MEMORY_CONTENT_HARD_LIMIT,
    MEMORY_CONTENT_SOFT_LIMIT,
    MEMORY_SUMMARY_TARGET_LENGTH,
    normalize_memory_type,
)
from automem.embedding.provider_init import embedding_provider_is_outdated
from automem.embedding.runtime_pipeline import remove_outdated_point
from automem.stores.metadata_index import label_clause, projection
from automem.stores.vector_payload import (
    build_qdrant_payload,
    content_fingerprint,
    point_has_text,
    point_revision_filter,
)
from automem.utils.entity_extraction import _slugify
from automem.utils.text import should_summarize_content, summarize_content

# Fields copied from each validated batch item into the FalkorDB query parameters.
# FalkorDB serializes map parameters with unquoted keys, so caller-controlled maps
# (such as the raw metadata dict) must never reach the graph query; metadata is
# passed only as its JSON string.
_BATCH_GRAPH_FIELDS = (
    "id",
    "content",
    "original_search_text",
    "tags",
    "tag_prefixes",
    "importance",
    "timestamp",
    "type",
    "confidence",
    "updated_at",
    "last_accessed",
    "metadata",
    "metadata_values_v2",
    "t_valid",
    "t_invalid",
)


def _graph_param_value(value: Any) -> Any:
    """Return a caller-supplied value in a form safe for FalkorDB query parameters.

    FalkorDB stores only scalars and arrays of scalars as properties, and its client
    serializes map keys unquoted into the query header. Maps (and maps or arrays
    nested inside arrays) are therefore stored as JSON strings instead.

    Args:
        value: The caller-supplied property value.

    Returns:
        The value unchanged when it is a scalar, otherwise a JSON-encoded equivalent.
    """
    if isinstance(value, dict):
        return json.dumps(value, default=str)
    if isinstance(value, (list, tuple)):
        return [
            json.dumps(item, default=str) if isinstance(item, (dict, list, tuple)) else item
            for item in value
        ]
    return value


# Metadata blocks that enrichment derives from `content`. A content PATCH drops them
# and re-queues enrichment, which rebuilds them from the new text.
ENRICHMENT_DERIVED_METADATA_KEYS = ("entities", "enrichment")


def _enrichment_entity_tags(metadata: Any) -> Set[str]:
    """Return the `entity:<category>:<slug>` tags enrichment added for `metadata.entities`."""
    entities = metadata.get("entities") if isinstance(metadata, dict) else None
    if not isinstance(entities, dict):
        return set()
    tags: Set[str] = set()
    for category, values in entities.items():
        if not isinstance(values, list):
            continue
        for value in values:
            slug = _slugify(value) if isinstance(value, str) else ""
            if slug:
                tags.add(f"entity:{category}:{slug}")
    return tags


def _memory_properties(graph: Any, memory_id: str) -> Optional[Dict[str, Any]]:
    """Return the raw graph properties of a memory, or None when it no longer exists."""
    result = graph.query("MATCH (m:Memory {id: $id}) RETURN m", {"id": memory_id})
    rows = getattr(result, "result_set", None)
    if not rows:
        return None
    node = rows[0][0]
    properties = getattr(node, "properties", None)
    if not isinstance(properties, dict):
        properties = node if isinstance(node, dict) else {}
    return properties


def _graph_payload_for_content(
    *,
    graph: Any,
    memory_id: str,
    content: str,
    logger: Any,
    fallback: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build the Qdrant payload from what the graph holds now, if that is still `content`.

    A content PATCH embeds the new text between its graph write and its Qdrant upsert.
    That takes long enough for another PATCH or an enrichment run to finish, and each
    of those writes the graph first. Reading the graph again just before the upsert
    lets the new point carry what they wrote, not the snapshot taken before embedding.

    Returns None when the memory is gone or a later PATCH has replaced the text. Nothing
    may be saved then: that PATCH takes care of its own text, and its point can be there
    already. Returns `fallback` when the graph cannot be read.
    """
    try:
        properties = _memory_properties(graph, memory_id)
    except Exception:
        logger.exception("Failed to re-read memory %s before its Qdrant upsert", memory_id)
        return fallback
    if not properties or properties.get("content") != content:
        return None
    return build_qdrant_payload(properties)


def _update_payload_of_unread_point(
    *,
    graph: Any,
    qdrant_client: Any,
    collection_name: str,
    memory_id: str,
    content: str,
    logger: Any,
) -> None:
    """Write the graph's present fields to a point whose vector could not be read.

    The vector stays as it is, so a point that was written for another text is left alone.
    """
    payload = _graph_payload_for_content(
        graph=graph, memory_id=memory_id, content=content, logger=logger
    )
    if payload is None:
        return
    try:
        qdrant_client.set_payload(
            collection_name=collection_name,
            payload=payload,
            points=point_revision_filter(memory_id, payload["content_hash"]),
            wait=True,
        )
    except Exception:
        logger.exception("Failed to update the Qdrant payload of memory %s", memory_id)


def _text_that_replaced(*, graph: Any, memory_id: str, content: str, logger: Any) -> Optional[str]:
    """Return the text in the graph if it is no longer `content`, whose point was just saved.

    A later PATCH can write the graph after the last look at it and Qdrant before the
    upsert. Its point is gone then, and the saved one belongs to an older text. Returns an
    empty text when the memory was deleted, which can have removed its point too early.
    """
    try:
        properties = _memory_properties(graph, memory_id)
    except Exception:
        # The sync check compares the texts later
        logger.exception("Failed to re-read memory %s after its Qdrant upsert", memory_id)
        return None
    if properties is None:
        return ""
    present = properties.get("content")
    return present if isinstance(present, str) and present != content else None


def _derived_payload_fields(payload: Dict[str, Any]) -> Any:
    """The parts of a Qdrant payload that enrichment writes."""
    metadata = payload.get("metadata") or {}
    return payload.get("tags"), metadata.get("entities"), metadata.get("enrichment")


def _resync_payload_enriched_during_patch(
    *,
    graph: Any,
    qdrant_client: Any,
    collection_name: str,
    memory_id: str,
    content: str,
    upserted: Dict[str, Any],
    logger: Any,
) -> None:
    """Replay the Qdrant sync that enrichment skipped while a content PATCH was in flight.

    Enrichment can run after a content PATCH resets the graph and before the PATCH
    upserts the new point: a queued job, which sets `processed`, or the inline pass
    recall runs, which sets only `enriched`. Either enriches the new text in the
    graph, but its `content_hash`-guarded Qdrant sync finds only the old point and
    skips. `upserted` is the payload the PATCH just wrote. It was built from the graph
    moments before the upsert, so it usually carries what that run derived already.

    When the graph holds derived fields `upserted` lacks, the run finished in that last
    gap, and its sync is replayed here with the same guards. The derived tags replace
    the upserted tags only while the point still holds exactly those, and derived
    metadata is merged under its own keys. A tags or metadata PATCH that reaches Qdrant
    first therefore keeps what it wrote, and a content PATCH that replaced the point is
    left alone.
    """
    from automem.enrichment.runtime_orchestration import _sync_enrichment_payload

    try:
        properties = _memory_properties(graph, memory_id)
        if not properties or properties.get("content") != content:
            return
        if not (properties.get("processed") or properties.get("enriched")):
            return
        derived = build_qdrant_payload(properties)
    except Exception:
        logger.exception("Failed to read enriched fields to resync Qdrant for %s", memory_id)
        return
    if _derived_payload_fields(derived) == _derived_payload_fields(upserted):
        return

    entities = derived["metadata"].get("entities")
    enrichment = derived["metadata"].get("enrichment")
    _sync_enrichment_payload(
        client=qdrant_client,
        collection_name=collection_name,
        memory_id=memory_id,
        content=content,
        source_tags=upserted["tags"],
        updated={"tags": derived["tags"], "tag_prefixes": derived["tag_prefixes"]},
        entities=entities if isinstance(entities, dict) else {},
        enrichment_updates=enrichment if isinstance(enrichment, dict) else {},
        logger=logger,
    )


def _explicit_memory_type(raw_type: Any, logger: Any) -> str:
    """Canonicalize known aliases while retaining existing custom string types."""
    if not isinstance(raw_type, str) or not raw_type.strip():
        abort(400, description="'type' must be a non-empty string")

    normalized, _ = normalize_memory_type(raw_type.strip())
    if normalized:
        return normalized
    logger.warning("Preserving custom memory type", extra={"memory_type": raw_type})
    return raw_type


def _validate_memory_id(memory_id: str) -> None:
    """Abort with 400 if *memory_id* is not a valid UUID."""
    try:
        uuid.UUID(memory_id)
    except ValueError:
        abort(400, description="memory_id must be a valid UUID")


def _uuid_error(memory_id: str, field_name: str) -> Optional[str]:
    try:
        uuid.UUID(memory_id)
    except ValueError:
        return f"'{field_name}' must be a valid UUID"
    return None


def _association_summary(created_count: int, total_count: int) -> str:
    return f"{created_count}/{total_count} associations created successfully"


def _association_failure(index: int, reason: str) -> Dict[str, Any]:
    return {"index": index, "reason": reason}


def _association_success(
    *,
    index: int,
    memory1_id: str,
    memory2_id: str,
    relation_type: str,
    strength: float,
) -> Dict[str, Any]:
    return {
        "index": index,
        "memory1_id": memory1_id,
        "memory2_id": memory2_id,
        "relation_type": relation_type,
        "strength": strength,
    }


def _prepare_association_props(
    *,
    payload: Dict[str, Any],
    relation_type: str,
    strength: float,
    timestamp: str,
    relationship_types: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    relationship_props = {"strength": strength, "updated_at": timestamp}
    relation_config = relationship_types.get(relation_type, {})
    for prop in relation_config.get("properties", []):
        if prop in payload and prop not in relationship_props:
            relationship_props[prop] = _graph_param_value(payload[prop])
    return relationship_props


def _parse_association_item(
    *,
    item: Any,
    index: int,
    authorable_relations: Set[str],
    relationship_types: Dict[str, Dict[str, Any]],
    coerce_importance_fn: Callable[[Any], float],
    timestamp: str,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not isinstance(item, dict):
        return None, _association_failure(index, "Association item must be an object")

    memory1_id = str(item.get("memory1_id") or "").strip()
    memory2_id = str(item.get("memory2_id") or "").strip()
    relation_type = str(item.get("type") or "RELATES_TO").strip().upper()
    strength = coerce_importance_fn(item.get("strength", 0.5))

    if not memory1_id or not memory2_id:
        return None, _association_failure(index, "'memory1_id' and 'memory2_id' are required")

    for field_name, value in (("memory1_id", memory1_id), ("memory2_id", memory2_id)):
        error = _uuid_error(value, field_name)
        if error:
            return None, _association_failure(index, error)

    if memory1_id == memory2_id:
        return None, _association_failure(index, "Cannot associate a memory with itself")

    if relation_type not in authorable_relations:
        return None, _association_failure(
            index,
            f"Relation type must be one of {sorted(authorable_relations)}",
        )

    return (
        {
            "index": index,
            "memory1_id": memory1_id,
            "memory2_id": memory2_id,
            "type": relation_type,
            "strength": strength,
            "props": _prepare_association_props(
                payload=item,
                relation_type=relation_type,
                strength=strength,
                timestamp=timestamp,
                relationship_types=relationship_types,
            ),
        },
        None,
    )


def _batch_association_response(
    *,
    succeeded: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
    total_count: int,
    jsonify_fn: Callable[[Any], Any],
) -> Any:
    created_count = len(succeeded)
    failed_count = len(failed)
    status_code = 201 if failed_count == 0 else 207
    status = "success" if failed_count == 0 else "partial_success"
    return (
        jsonify_fn(
            {
                "status": status,
                "created_count": created_count,
                "failed_count": failed_count,
                "succeeded": sorted(succeeded, key=lambda item: item["index"]),
                "failed": sorted(failed, key=lambda item: item["index"]),
                "summary": _association_summary(created_count, total_count),
            }
        ),
        status_code,
    )


def _create_association_batch(
    *,
    payload: Dict[str, Any],
    coerce_importance_fn: Callable[[Any], float],
    get_memory_graph_fn: Callable[[], Any],
    authorable_relations: Set[str],
    relationship_types: Dict[str, Dict[str, Any]],
    utc_now_fn: Callable[[], str],
    abort_fn: Callable[..., Any],
    jsonify_fn: Callable[[Any], Any],
    logger: Any,
) -> Any:
    associations = payload.get("associations")
    if not isinstance(associations, list) or len(associations) == 0:
        abort_fn(400, description="'associations' must be a non-empty array")
    if len(associations) > 500:
        abort_fn(400, description="Batch size limit is 500 associations per request")

    timestamp = utc_now_fn()
    valid_rows: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    for index, item in enumerate(associations):
        row, failure = _parse_association_item(
            item=item,
            index=index,
            authorable_relations=authorable_relations,
            relationship_types=relationship_types,
            coerce_importance_fn=coerce_importance_fn,
            timestamp=timestamp,
        )
        if failure:
            failed.append(failure)
        elif row:
            valid_rows.append(row)

    succeeded: List[Dict[str, Any]] = []
    if valid_rows:
        graph = get_memory_graph_fn()
        if graph is None:
            abort_fn(503, description="FalkorDB is unavailable")

        rows_by_index = {row["index"]: row for row in valid_rows}
        rows_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for row in valid_rows:
            rows_by_type.setdefault(row["type"], []).append(row)

        for relation_type, rows in rows_by_type.items():
            try:
                result = graph.query(
                    f"""
                    UNWIND $rows AS row
                    MATCH (m1:Memory {{id: row.memory1_id}})
                    MATCH (m2:Memory {{id: row.memory2_id}})
                    MERGE (m1)-[r:{relation_type}]->(m2)
                    SET r += row.props
                    RETURN row.index, row.memory1_id, row.memory2_id
                    """,
                    {"rows": rows},
                )
            except Exception:
                logger.exception(
                    "Failed to create association batch for relation type %s",
                    relation_type,
                )
                for row in rows:
                    failed.append(
                        _association_failure(
                            row["index"],
                            f"Failed to create association batch for relation type {relation_type}",
                        )
                    )
                continue

            created_indexes = set()
            for result_row in list(getattr(result, "result_set", []) or []):
                index = int(result_row[0])
                created_indexes.add(index)
                source = rows_by_index[index]
                succeeded.append(
                    _association_success(
                        index=index,
                        memory1_id=source["memory1_id"],
                        memory2_id=source["memory2_id"],
                        relation_type=source["type"],
                        strength=source["strength"],
                    )
                )

            for row in rows:
                if row["index"] not in created_indexes:
                    failed.append(
                        _association_failure(row["index"], "One or both memories do not exist")
                    )

    emit_event(
        "memory.associate",
        {
            "count": len(succeeded),
            "failed_count": len(failed),
            "relation_types": sorted({item["relation_type"] for item in succeeded})[:5],
        },
        utc_now_fn,
    )
    return _batch_association_response(
        succeeded=succeeded,
        failed=failed,
        total_count=len(associations),
        jsonify_fn=jsonify_fn,
    )


def _parse_by_tag_request(
    *,
    request_args: Any,
    normalize_tag_list_fn: Callable[[Any], List[str]],
    abort_fn: Callable[..., Any],
) -> tuple[List[str], int, int]:
    raw_tags = request_args.getlist("tags") or request_args.get("tags")
    tags = normalize_tag_list_fn(raw_tags)
    if not tags:
        abort_fn(400, description="'tags' query parameter is required")

    try:
        limit = int(request_args.get("limit", 20))
    except (TypeError, ValueError):
        limit = 20
    limit = max(1, min(limit, 200))

    try:
        offset = int(request_args.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0
    offset = max(0, offset)

    return tags, limit, offset


def _load_memories_by_tag_page(
    *,
    graph: Any,
    tags: List[str],
    limit: int,
    offset: int,
    serialize_node_fn: Callable[[Any], Dict[str, Any]],
    parse_metadata_field_fn: Callable[[Any], Any],
    logger: Any,
    abort_fn: Callable[..., Any],
) -> tuple[List[Dict[str, Any]], bool]:
    params = {
        "tags": [tag.lower() for tag in tags],
        "offset": offset,
        "limit_plus_one": limit + 1,
    }
    query = """
        MATCH (m:Memory)
        WHERE ANY(tag IN coalesce(m.tags, []) WHERE toLower(tag) IN $tags)
        RETURN m
        ORDER BY m.importance DESC, m.timestamp DESC, m.id ASC
        SKIP $offset
        LIMIT $limit_plus_one
    """
    try:
        result = graph.query(query, params)
    except Exception:
        logger.exception("Tag search failed")
        abort_fn(500, description="Failed to search by tag")

    rows = list(getattr(result, "result_set", []) or [])
    has_more = len(rows) > limit
    memories: List[Dict[str, Any]] = []
    for row in rows[:limit]:
        data = serialize_node_fn(row[0])
        data["metadata"] = parse_metadata_field_fn(data.get("metadata"))
        memories.append(data)

    return memories, has_more


def _delete_qdrant_points(
    *,
    qdrant_client: Any,
    collection_name: str,
    memory_ids: List[str],
    logger: Any,
) -> None:
    if qdrant_client is None or not memory_ids:
        return

    selector: Any = {"points": memory_ids}
    try:
        from qdrant_client.http import models as http_models  # type: ignore

        selector = http_models.PointIdsList(points=memory_ids)
    except Exception:
        pass

    try:
        qdrant_client.delete(collection_name=collection_name, points_selector=selector)
    except Exception:
        logger.exception("Failed to delete vectors for %d memories", len(memory_ids))


def _delete_graph_memories(
    *,
    graph: Any,
    memory_ids: List[str],
    logger: Any,
    abort_fn: Any,
) -> None:
    if not memory_ids:
        return

    try:
        graph.query("MATCH (m:Memory) WHERE m.id IN $ids DETACH DELETE m", {"ids": memory_ids})
    except Exception:
        logger.exception("Bulk delete by tag failed for %d memories", len(memory_ids))
        abort_fn(500, description="Failed to delete memories by tag")


def _result_rows(result: Any) -> List[Any]:
    return list(getattr(result, "result_set", []) or [])


def _returned_memory_id(row: Any) -> Optional[str]:
    if not row:
        return None

    returned = row[0]
    if isinstance(returned, str):
        return returned

    properties = getattr(returned, "properties", None)
    if isinstance(properties, dict):
        value = properties.get("id")
        return str(value) if value is not None else None

    if isinstance(returned, dict):
        value = returned.get("id")
        return str(value) if value is not None else None

    return None


def _memory_write_confirmed(result: Any, expected_id: str) -> bool:
    rows = _result_rows(result)
    if not rows:
        return False

    returned_id = _returned_memory_id(rows[0])
    return returned_id == expected_id


def _batch_memory_write_confirmed(result: Any, expected_ids: List[str]) -> bool:
    rows = _result_rows(result)
    if len(rows) != len(expected_ids):
        return False

    returned_ids = {_returned_memory_id(row) for row in rows}
    return returned_ids == set(expected_ids)


def create_memory_blueprint(
    store_memory: Callable[[], Any],
    update_memory: Callable[[str], Any],
    delete_memory: Callable[[str], Any],
    by_tag: Callable[[], Any],
    associate: Callable[[], Any],
    delete_by_tag: Optional[Callable[[], Any]] = None,
) -> Blueprint:
    """Compatibility wrapper around the legacy handlers in app.py."""
    bp = Blueprint("memory", __name__)

    @bp.route("/memory", methods=["POST"])
    def _store() -> Any:
        return store_memory()

    @bp.route("/memory/<memory_id>", methods=["PATCH"])
    def _update(memory_id: str) -> Any:
        return update_memory(memory_id)

    @bp.route("/memory/<memory_id>", methods=["DELETE"])
    def _delete(memory_id: str) -> Any:
        return delete_memory(memory_id)

    @bp.route("/memory/by-tag", methods=["GET", "DELETE"])
    def _by_tag() -> Any:
        if request.method == "DELETE":
            if delete_by_tag is None:
                return by_tag()
            return delete_by_tag()
        return by_tag()

    @bp.route("/associate", methods=["POST"])
    def _associate() -> Any:
        return associate()

    return bp


def create_memory_blueprint_full(
    get_memory_graph: Callable[[], Any],
    get_qdrant_client: Callable[[], Any],
    normalize_tags: Callable[[Any], List[str]],
    normalize_tag_list: Callable[[Any], List[str]],
    compute_tag_prefixes: Callable[[List[str]], List[str]],
    coerce_importance: Callable[[Any], float],
    coerce_embedding: Callable[[Any], Optional[List[float]]],
    normalize_timestamp: Callable[[str], str],
    utc_now: Callable[[], str],
    serialize_node: Callable[[Any], Dict[str, Any]],
    parse_metadata_field: Callable[[Any], Any],
    generate_real_embedding: Callable[..., List[float]],
    enqueue_enrichment: Callable[..., None],
    enqueue_embedding: Callable[..., None],
    memory_classify: Callable[[str], tuple[str, float]],
    point_struct: Any,
    collection_name: str,
    authorable_relations: Set[str] | List[str],
    relation_types: Dict[str, Any],
    state: Any,
    logger: Any,
    on_access: Optional[Callable[[List[str]], None]] = None,
    get_openai_client: Optional[Callable[[], Any]] = None,
    generate_real_embeddings_batch: Optional[Callable[..., List[List[float]]]] = None,
) -> Blueprint:
    bp = Blueprint("memory", __name__)

    @bp.teardown_request
    def end_vector_write(_exc: Optional[BaseException]) -> None:
        memory_id = g.pop("vector_write", None)
        if memory_id is not None:
            with state.embedding_lock:
                state.vector_writes.remove(memory_id)

    def begin_vector_write(memory_id: str) -> None:
        """Keep the sync check from repairing a point that this request writes itself.

        Call it before the graph write. The note stays until the request has ended.
        """
        g.vector_write = memory_id
        with state.embedding_lock:
            state.vector_writes.append(memory_id)

    def embed_for_storage(content: str) -> Optional[List[float]]:
        """Embed a text whose vector is saved. Returns None when the provider fails.

        A placeholder must not stand in for the missing vector. Its point would look like any
        other, so nothing would ever replace it. The embedding worker tries again instead.
        """
        try:
            return generate_real_embedding(content, allow_placeholder_fallback=False)
        except Exception as exc:
            logger.warning("No embedding to store, leaving it to the worker: %s", exc)
            return None

    @bp.route("/memory", methods=["POST"])
    def store() -> Any:
        query_start = time.perf_counter()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="JSON body is required")

        content = (payload.get("content") or "").strip()
        if not content:
            abort(400, description="'content' is required")

        inline = plan_inline_store(payload, authorable_relations)
        graph = None
        if inline:
            graph = get_memory_graph()
            if graph is None:
                abort(503, description="FalkorDB is unavailable")
            replay = inline.replay(graph, get_qdrant_client, collection_name)
            if replay:
                return jsonify(replay), 200

        # The retrieval sidecar indexes the original request body, even when the
        # stored content is subsequently summarized.
        original_search_text = content

        # Content size governance: check if summarization or rejection is needed
        original_content: Optional[str] = None
        content_action = should_summarize_content(
            content, MEMORY_CONTENT_SOFT_LIMIT, MEMORY_CONTENT_HARD_LIMIT
        )

        if content_action == "reject":
            abort(
                400,
                description=f"Content exceeds maximum length of {MEMORY_CONTENT_HARD_LIMIT} characters "
                f"({len(content)} provided). Please split into smaller memories or summarize.",
            )

        if content_action == "summarize" and MEMORY_AUTO_SUMMARIZE:
            openai_client = get_openai_client() if get_openai_client else None
            if openai_client:
                summary = summarize_content(
                    content,
                    openai_client,
                    CLASSIFICATION_MODEL,
                    MEMORY_SUMMARY_TARGET_LENGTH,
                    state.enrichment_circuit,
                )
                if summary:
                    original_content = content
                    content = summary
                    logger.info(
                        "Auto-summarized oversized memory: %d -> %d chars",
                        len(original_content),
                        len(content),
                    )
                else:
                    logger.warning(
                        "Auto-summarization failed for %d char content, storing as-is",
                        len(content),
                    )
            else:
                logger.warning(
                    "Content exceeds soft limit (%d chars) but OpenAI client unavailable for summarization",
                    len(content),
                )

        tags = normalize_tags(payload.get("tags"))
        tags_lower = [t.strip().lower() for t in tags if isinstance(t, str) and t.strip()]
        tag_prefixes = compute_tag_prefixes(tags_lower)
        importance = coerce_importance(payload.get("importance"))
        memory_id = inline.memory_id if inline else str(uuid.uuid4())

        metadata_raw = payload.get("metadata")
        if metadata_raw is None:
            metadata: Dict[str, Any] = {}
        elif isinstance(metadata_raw, dict):
            metadata = metadata_raw
        else:
            abort(400, description="'metadata' must be an object")

        # If content was summarized, preserve original in metadata for audit trail
        if original_content:
            metadata["original_content"] = original_content
            metadata["was_summarized"] = True
            metadata["original_length"] = len(original_content)

        metadata_json = json.dumps(metadata, default=str)

        # Accept explicit type/confidence or classify automatically
        type_confidence = payload.get("confidence")
        if "type" in payload:
            memory_type = _explicit_memory_type(payload["type"], logger)
            if type_confidence is None:
                type_confidence = 0.9
            else:
                type_confidence = coerce_importance(type_confidence)
        else:
            memory_type, type_confidence = memory_classify(content)

        t_valid = payload.get("t_valid")
        t_invalid = payload.get("t_invalid")
        if t_valid:
            try:
                t_valid = normalize_timestamp(t_valid)
            except ValueError as exc:
                abort(400, description=f"Invalid t_valid: {exc}")
        if t_invalid:
            try:
                t_invalid = normalize_timestamp(t_invalid)
            except ValueError as exc:
                abort(400, description=f"Invalid t_invalid: {exc}")

        try:
            embedding = coerce_embedding(payload.get("embedding"))
        except ValueError as exc:
            abort(400, description=str(exc))

        if graph is None:
            graph = get_memory_graph()
            if graph is None:
                abort(503, description="FalkorDB is unavailable")

        created_at = payload.get("timestamp")
        if created_at:
            try:
                created_at = normalize_timestamp(created_at)
            except ValueError as exc:
                abort(400, description=str(exc))
        else:
            created_at = utc_now()

        updated_at = payload.get("updated_at")
        if updated_at:
            try:
                updated_at = normalize_timestamp(updated_at)
            except ValueError as exc:
                abort(400, description=f"Invalid updated_at: {exc}")
        else:
            updated_at = created_at

        last_accessed = payload.get("last_accessed")
        if last_accessed:
            try:
                last_accessed = normalize_timestamp(last_accessed)
            except ValueError as exc:
                abort(400, description=f"Invalid last_accessed: {exc}")
        else:
            last_accessed = updated_at

        if embedding is not None:
            begin_vector_write(memory_id)

        try:
            graph_result = graph.query(
                (inline.targets if inline else "")
                + """
                MERGE (m:Memory {id: $id})
                ON CREATE SET
                    m.content = $content,
                    m.original_search_text = $original_search_text,
                    m.timestamp = $timestamp,
                    m.importance = $importance,
                    m.tags = $tags,
                    m.tag_prefixes = $tag_prefixes,
                    m.type = $type,
                    m.confidence = $confidence,
                    m.t_valid = $t_valid,
                    m.t_invalid = $t_invalid,
                    m.updated_at = $updated_at,
                    m.last_accessed = $last_accessed,
                    m.metadata = $metadata,
                    m.metadata_values_v2 = $metadata_values_v2,
                    m.processed = false
                """
                + (inline.guard if inline else "")
                + """
                SET m.content = $content,
                    m.original_search_text = $original_search_text,
                    m.timestamp = $timestamp,
                    m.importance = $importance,
                    m.tags = $tags,
                    m.tag_prefixes = $tag_prefixes,
                    m.type = $type,
                    m.confidence = $confidence,
                    m.t_valid = $t_valid,
                    m.t_invalid = $t_invalid,
                    m.updated_at = $updated_at,
                    m.last_accessed = $last_accessed,
                    m.metadata = $metadata,
                    m.metadata_values_v2 = $metadata_values_v2,
                    m.processed = false
                SET m:MemoryOriginalText
                """
                + label_clause("m")
                + (inline.edges if inline else "")
                + """
                RETURN m
                """,
                {
                    **({**inline.params, "edge_time": utc_now()} if inline else {}),
                    "id": memory_id,
                    "content": content,
                    "original_search_text": original_search_text,
                    "timestamp": created_at,
                    "importance": importance,
                    "tags": tags,
                    "tag_prefixes": tag_prefixes,
                    "type": memory_type,
                    "confidence": type_confidence,
                    "t_valid": t_valid or created_at,
                    "t_invalid": t_invalid,
                    "updated_at": updated_at,
                    "last_accessed": last_accessed,
                    "metadata": metadata_json,
                    "metadata_values_v2": projection(metadata_json),
                },
            )
        except Exception:
            logger.exception("Failed to persist memory in FalkorDB")
            abort(500, description="Failed to store memory in FalkorDB")

        if inline and getattr(graph_result, "result_set", None) == []:
            # A concurrent request may have won the key since our first read.
            replay = inline.replay(graph, get_qdrant_client, collection_name)
            if replay:
                return jsonify(replay), 200
            abort(404, description="One or more association targets do not exist")

        if not _memory_write_confirmed(graph_result, memory_id):
            logger.error("FalkorDB store returned no memory row for %s", memory_id)
            abort(500, description="Failed to store memory in FalkorDB")

        # Handle embeddings
        embedding_status = "skipped"
        qdrant_client = get_qdrant_client()
        if embedding is not None:
            embedding_status = "provided"
            qdrant_result = None
            if qdrant_client is not None:
                try:
                    qdrant_client.upsert(
                        collection_name=collection_name,
                        points=[
                            point_struct(
                                id=memory_id,
                                vector=embedding,
                                payload=build_qdrant_payload(
                                    {
                                        "content": content,
                                        "tags": tags,
                                        "tag_prefixes": tag_prefixes,
                                        "importance": importance,
                                        "timestamp": created_at,
                                        "type": memory_type,
                                        "confidence": type_confidence,
                                        "t_valid": t_valid or created_at,
                                        "t_invalid": t_invalid,
                                        "updated_at": updated_at,
                                        "last_accessed": last_accessed,
                                        "metadata": metadata,
                                    }
                                ),
                            )
                        ],
                    )
                    qdrant_result = "stored"
                except Exception:
                    logger.exception(
                        "Qdrant upsert failed for memory %s in collection %s",
                        memory_id,
                        collection_name,
                    )
                    qdrant_result = "failed"
            if inline and "digest" in inline.params:
                try:
                    graph.query(
                        "MATCH (m:Memory {id:$id}) WHERE m.inline_attempt = $attempt "
                        "REMOVE m.inline_pending",
                        {"id": memory_id, "attempt": inline.params["attempt"]},
                    )
                except Exception:
                    logger.exception("Could not clear pending vector write for %s", memory_id)
        elif qdrant_client is not None:
            enqueue_embedding(memory_id, content)
            embedding_status = "queued"
            qdrant_result = "queued"
        else:
            qdrant_result = "unconfigured"

        response = {
            "status": "success",
            "memory_id": memory_id,
            "stored_at": created_at,
            "type": memory_type,
            "confidence": type_confidence,
            "qdrant": qdrant_result,
            "embedding_status": embedding_status,
            "enrichment": "queued" if state.enrichment_queue else "disabled",
            "metadata": metadata,
            "timestamp": created_at,
            "updated_at": updated_at,
            "last_accessed": last_accessed,
            "query_time_ms": round((time.perf_counter() - query_start) * 1000, 2),
        }

        if inline:
            response["associations"] = inline.outcomes

        # Include summarization info in response
        if original_content:
            response["summarized"] = True
            response["original_length"] = len(original_content)
            response["summarized_length"] = len(content)

        logger.info(
            "memory_stored",
            extra={
                "memory_id": memory_id,
                "type": memory_type,
                "importance": importance,
                "tags_count": len(tags),
                "content_length": len(content),
                "latency_ms": response["query_time_ms"],
                "embedding_status": embedding_status,
                "qdrant_status": qdrant_result,
                "enrichment_queued": bool(state.enrichment_queue),
            },
        )
        emit_event(
            "memory.store",
            {
                "id": memory_id,
                "content_preview": preview_text(content),
                "type": memory_type,
                "importance": importance,
                "tags": tags[:5],
                "size_bytes": len(content.encode("utf-8")),
                "elapsed_ms": int(response["query_time_ms"]),
                "count": 1,
            },
            utc_now,
        )
        enqueue_enrichment(memory_id)
        return jsonify(response), 201

    @bp.route("/memory/<memory_id>", methods=["GET"])
    def get(memory_id: str) -> ResponseReturnValue:
        _validate_memory_id(memory_id)

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="Graph database unavailable")

        try:
            result = graph.query(
                "MATCH (m:Memory {id: $id}) RETURN m",
                {"id": memory_id},
            )
        except Exception:
            logger.exception("Failed to fetch memory %s", memory_id)
            abort(500, description="Failed to fetch memory")

        if not getattr(result, "result_set", None):
            abort(404, description="Memory not found")

        node = serialize_node(result.result_set[0][0])
        # Parse metadata field for consistency with by_tag endpoint
        node["metadata"] = parse_metadata_field(node.get("metadata"))

        # Update last_accessed timestamp for consistency with by_tag endpoint
        if on_access:
            try:
                on_access([memory_id])
            except Exception:
                logger.exception("on_access failed for memory %s", memory_id)

        return jsonify({"status": "success", "memory": node})

    @bp.route("/memory/<memory_id>", methods=["PATCH"])
    def update(memory_id: str) -> Any:
        _validate_memory_id(memory_id)
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="JSON body is required")
        changed_fields = sorted(
            key
            for key in payload
            if key
            in {
                "content",
                "tags",
                "importance",
                "type",
                "confidence",
                "timestamp",
                "metadata",
                "t_valid",
                "t_invalid",
                "updated_at",
                "last_accessed",
            }
        )

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        result = graph.query("MATCH (m:Memory {id: $id}) RETURN m", {"id": memory_id})
        if not getattr(result, "result_set", None):
            abort(404, description="Memory not found")

        current_node = result.result_set[0][0]
        current = serialize_node(current_node)
        # The derived text is intentionally hidden from API serialization, but
        # unchanged updates need the raw graph property to retain it.
        current_properties = getattr(current_node, "properties", None)
        if not isinstance(current_properties, dict):
            current_properties = current_node if isinstance(current_node, dict) else {}
        current_search_text = current_properties.get("original_search_text")

        new_content = payload.get("content", current.get("content"))
        if "content" in payload:
            if new_content is not None and not isinstance(new_content, str):
                abort(400, description="'content' must be a string")
            # Store the same trimmed text that is checked here, as POST does.
            new_content = (new_content or "").strip()
            if not new_content:
                abort(400, description="'content' is required")
            if len(new_content) > MEMORY_CONTENT_HARD_LIMIT:
                abort(
                    400,
                    description=f"Content exceeds maximum length of {MEMORY_CONTENT_HARD_LIMIT} characters "
                    f"({len(new_content)} provided). Please split into smaller memories or summarize.",
                )
        content_changed = new_content != current.get("content")
        current_metadata = parse_metadata_field(current.get("metadata"))
        tags = normalize_tag_list(payload.get("tags", current.get("tags")))
        if content_changed and "tags" not in payload:
            # Entity tags enrichment derived from the old text go with its entities.
            # Explicit caller tags are kept as sent.
            derived_tags = _enrichment_entity_tags(current_metadata)
            tags = [tag for tag in tags if tag not in derived_tags]
        tags_lower = [t.strip().lower() for t in tags if isinstance(t, str) and t.strip()]
        tag_prefixes = compute_tag_prefixes(tags_lower)
        importance = current.get("importance")
        if "importance" in payload:
            importance = coerce_importance(payload["importance"])
        memory_type = payload.get("type", current.get("type"))
        if "type" in payload:
            memory_type = _explicit_memory_type(payload["type"], logger)
        confidence = current.get("confidence")
        if "confidence" in payload:
            confidence = payload["confidence"]
            if confidence is not None:
                confidence = coerce_importance(confidence)
        timestamp = payload.get("timestamp", current.get("timestamp"))
        t_valid = payload.get("t_valid", current.get("t_valid"))
        t_invalid = payload.get("t_invalid", current.get("t_invalid"))
        metadata_raw = payload.get("metadata", current_metadata)
        updated_at = payload.get("updated_at") or utc_now()
        last_accessed = payload.get("last_accessed", current.get("last_accessed"))

        if metadata_raw is None:
            metadata: Dict[str, Any] = {}
        elif isinstance(metadata_raw, dict):
            metadata = dict(metadata_raw)
        else:
            abort(400, description="'metadata' must be an object")

        # Existing original metadata describes the *old* summarized content.
        # A replacement body becomes authoritative; a caller-supplied metadata
        # field cannot prove that a distinct original matches the new body.
        # The same holds for the metadata enrichment derived from the old body.
        if content_changed:
            for key in ("original_content", "was_summarized", "original_length"):
                metadata.pop(key, None)
            for key in ENRICHMENT_DERIVED_METADATA_KEYS:
                metadata.pop(key, None)
        old_metadata = current_metadata if isinstance(current_metadata, dict) else {}
        original_fields = ("original_content", "was_summarized", "original_length")
        original_changed = "metadata" in payload and any(
            metadata.get(key) != old_metadata.get(key) for key in original_fields
        )
        if (
            content_changed
            or original_changed
            or not isinstance(current_search_text, str)
            or not current_search_text
        ):
            original_search_text = new_content
        else:
            original_search_text = current_search_text
        metadata_json = json.dumps(metadata, default=str)

        if timestamp:
            try:
                timestamp = normalize_timestamp(timestamp)
            except ValueError as exc:
                abort(400, description=f"Invalid timestamp: {exc}")

        if t_valid:
            try:
                t_valid = normalize_timestamp(t_valid)
            except ValueError as exc:
                abort(400, description=f"Invalid t_valid: {exc}")

        if t_invalid:
            try:
                t_invalid = normalize_timestamp(t_invalid)
            except ValueError as exc:
                abort(400, description=f"Invalid t_invalid: {exc}")

        if updated_at:
            try:
                updated_at = normalize_timestamp(updated_at)
            except ValueError as exc:
                abort(400, description=f"Invalid updated_at: {exc}")

        if last_accessed:
            try:
                last_accessed = normalize_timestamp(last_accessed)
            except ValueError as exc:
                abort(400, description=f"Invalid last_accessed: {exc}")

        update_query = """
            MATCH (m:Memory {id: $id})
            SET m.content = $content,
                m.original_search_text = $original_search_text,
                m.tags = $tags,
                m.tag_prefixes = $tag_prefixes,
                m.importance = $importance,
                m.type = $type,
                m.confidence = $confidence,
                m.timestamp = $timestamp,
                m.t_valid = $t_valid,
                m.t_invalid = $t_invalid,
                m.metadata = $metadata,
                m.metadata_values_v2 = $metadata_values_v2,
                m.updated_at = $updated_at,
                m.last_accessed = $last_accessed
        """
        derived_reset: Dict[str, Any] = {}
        if content_changed:
            # Graph fields enrichment derived from the old text. Clearing them marks
            # the memory as pending enrichment again (`processed = false`, as on store).
            update_query += """
            SET m.summary = $summary,
                m.enriched = $enriched,
                m.enriched_at = $enriched_at,
                m.processed = $processed
            """
            derived_reset = {
                "summary": None,
                "enriched": False,
                "enriched_at": None,
                "processed": False,
            }
        update_query += (
            """
            SET m:MemoryOriginalText
                """
            + label_clause("m")
            + """
            RETURN m
        """
        )

        if content_changed:
            begin_vector_write(memory_id)

        graph.query(
            update_query,
            {
                **derived_reset,
                "id": memory_id,
                "content": new_content,
                "original_search_text": original_search_text,
                "tags": tags,
                "tag_prefixes": tag_prefixes,
                "importance": importance,
                "type": memory_type,
                "confidence": confidence,
                "timestamp": timestamp,
                "t_valid": t_valid,
                "t_invalid": t_invalid,
                "metadata": metadata_json,
                "metadata_values_v2": projection(metadata_json),
                "updated_at": updated_at,
                "last_accessed": last_accessed,
            },
        )

        qdrant_client = get_qdrant_client()
        vector = None
        if qdrant_client is not None:
            if content_changed:
                vector = embed_for_storage(new_content)
                if vector is None:
                    remove_outdated_point(
                        memory_id=memory_id,
                        get_qdrant_client_fn=get_qdrant_client,
                        get_memory_graph_fn=get_memory_graph,
                        collection_name=collection_name,
                        logger=logger,
                    )
                    enqueue_embedding(memory_id, new_content, supersede_inflight=True)
            else:
                try:
                    existing = qdrant_client.retrieve(
                        collection_name=collection_name,
                        ids=[memory_id],
                        with_vectors=True,
                    )
                    if existing and point_has_text(existing[0], new_content):
                        vector = existing[0].vector
                    elif existing:
                        # An earlier edit could not replace this point. Saving its vector
                        # with the present text would hide that it belongs to another one.
                        enqueue_embedding(memory_id, new_content, supersede_inflight=True)
                except Exception:
                    logger.exception("Failed to retrieve existing vector; regenerating")
                    vector = embed_for_storage(new_content)
                    if vector is None:
                        # The text is the same, so the vector that could not be read is
                        # still right. Write the other fields now: the worker does that
                        # only with a new vector, which it may not get either.
                        _update_payload_of_unread_point(
                            graph=graph,
                            qdrant_client=qdrant_client,
                            collection_name=collection_name,
                            memory_id=memory_id,
                            content=new_content,
                            logger=logger,
                        )
                        enqueue_embedding(memory_id, new_content, supersede_inflight=True)

            if vector is not None:
                own_payload = build_qdrant_payload(
                    {
                        "archived": current.get("archived", False),
                        "relevance_score": current.get("relevance_score"),
                        "content": new_content,
                        "tags": tags,
                        "tag_prefixes": tag_prefixes,
                        "importance": importance,
                        "timestamp": timestamp,
                        "type": memory_type,
                        "confidence": confidence,
                        "t_valid": t_valid,
                        "t_invalid": t_invalid,
                        "updated_at": updated_at,
                        "last_accessed": last_accessed,
                        "metadata": metadata,
                    }
                )
                # These values predate the embedding call or the read of the old vector.
                # Prefer the graph's present state so a write that finished meanwhile is
                # not replaced.
                point_payload = _graph_payload_for_content(
                    graph=graph,
                    memory_id=memory_id,
                    content=new_content,
                    fallback=own_payload,
                    logger=logger,
                )
                if point_payload is None:
                    logger.info(
                        "Memory %s was edited or deleted meanwhile, not saving its vector",
                        memory_id,
                    )
                else:
                    try:
                        qdrant_client.upsert(
                            collection_name=collection_name,
                            points=[
                                point_struct(id=memory_id, vector=vector, payload=point_payload)
                            ],
                        )
                    except Exception:
                        logger.exception(
                            "Qdrant upsert failed for memory %s in collection %s",
                            memory_id,
                            collection_name,
                        )
                        # Qdrant still has the vector of the old text. With the same text
                        # the vector is right, and can come from the caller, so it stays.
                        if content_changed:
                            enqueue_embedding(memory_id, new_content, supersede_inflight=True)
                    else:
                        replaced_by = _text_that_replaced(
                            graph=graph, memory_id=memory_id, content=new_content, logger=logger
                        )
                        if replaced_by:
                            enqueue_embedding(memory_id, replaced_by, supersede_inflight=True)
                        elif replaced_by == "":
                            remove_outdated_point(
                                memory_id=memory_id,
                                get_qdrant_client_fn=get_qdrant_client,
                                get_memory_graph_fn=get_memory_graph,
                                collection_name=collection_name,
                                logger=logger,
                            )
                        elif content_changed:
                            _resync_payload_enriched_during_patch(
                                graph=graph,
                                qdrant_client=qdrant_client,
                                collection_name=collection_name,
                                memory_id=memory_id,
                                content=new_content,
                                upserted=point_payload,
                                logger=logger,
                            )

        if content_changed:
            # Queue after the new point is written so the run syncs onto it. A run
            # already in flight read the old text and the content_hash guards stop its
            # writes, so one follow-up job is queued behind it instead of absorbed.
            enqueue_enrichment(memory_id, supersede_inflight=True)

        emit_event(
            "memory.update",
            {
                "id": memory_id,
                "content_preview": preview_text(new_content),
                "type": memory_type,
                "importance": importance,
                "tags": tags[:5] if isinstance(tags, list) else [],
                "fields": changed_fields,
            },
            utc_now,
        )
        return jsonify({"status": "success", "memory_id": memory_id})

    @bp.route("/memory/<memory_id>", methods=["DELETE"])
    def delete(memory_id: str) -> Any:
        _validate_memory_id(memory_id)
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        result = graph.query("MATCH (m:Memory {id: $id}) RETURN m", {"id": memory_id})
        if not getattr(result, "result_set", None):
            abort(404, description="Memory not found")

        graph.query("MATCH (m:Memory {id: $id}) DETACH DELETE m", {"id": memory_id})

        _delete_qdrant_points(
            qdrant_client=get_qdrant_client(),
            collection_name=collection_name,
            memory_ids=[memory_id],
            logger=logger,
        )

        emit_event(
            "memory.delete",
            {
                "id": memory_id,
                "count": 1,
            },
            utc_now,
        )
        return jsonify({"status": "success", "memory_id": memory_id})

    @bp.route("/memory/by-tag", methods=["GET", "DELETE"])
    def by_tag() -> Any:
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        tags, limit, offset = _parse_by_tag_request(
            request_args=request.args,
            normalize_tag_list_fn=normalize_tag_list,
            abort_fn=abort,
        )

        if request.method == "DELETE":
            deleted_count = 0
            while True:
                memories, _ = _load_memories_by_tag_page(
                    graph=graph,
                    tags=tags,
                    limit=200,
                    offset=0,
                    serialize_node_fn=serialize_node,
                    parse_metadata_field_fn=parse_metadata_field,
                    logger=logger,
                    abort_fn=abort,
                )
                memory_ids = [str(memory.get("id")) for memory in memories if memory.get("id")]
                if not memory_ids:
                    break

                _delete_graph_memories(
                    graph=graph,
                    memory_ids=memory_ids,
                    logger=logger,
                    abort_fn=abort,
                )

                _delete_qdrant_points(
                    qdrant_client=get_qdrant_client(),
                    collection_name=collection_name,
                    memory_ids=memory_ids,
                    logger=logger,
                )
                deleted_count += len(memory_ids)

            emit_event(
                "memory.delete",
                {
                    "count": deleted_count,
                    "tags": tags[:5],
                },
                utc_now,
            )
            return jsonify({"status": "success", "tags": tags, "deleted_count": deleted_count})

        memories, has_more = _load_memories_by_tag_page(
            graph=graph,
            tags=tags,
            limit=limit,
            offset=offset,
            serialize_node_fn=serialize_node,
            parse_metadata_field_fn=parse_metadata_field,
            logger=logger,
            abort_fn=abort,
        )

        if on_access and memories:
            accessed_ids = [str(m.get("id")) for m in memories if m.get("id")]
            if accessed_ids:
                try:
                    on_access(accessed_ids)
                except Exception:
                    logger.exception("on_access failed for %d memories", len(accessed_ids))

        return jsonify(
            {
                "status": "success",
                "tags": tags,
                "count": len(memories),
                "limit": limit,
                "offset": offset,
                "has_more": has_more,
                "memories": memories,
            }
        )

    @bp.route("/associate", methods=["POST"])
    def associate() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="JSON body is required")
        if isinstance(payload.get("associations"), list):
            return _create_association_batch(
                payload=payload,
                coerce_importance_fn=coerce_importance,
                get_memory_graph_fn=get_memory_graph,
                authorable_relations=set(authorable_relations),
                relationship_types=relation_types,
                utc_now_fn=utc_now,
                abort_fn=abort,
                jsonify_fn=jsonify,
                logger=logger,
            )

        memory1_id = (payload.get("memory1_id") or "").strip()
        memory2_id = (payload.get("memory2_id") or "").strip()
        relation_type = (payload.get("type") or "RELATES_TO").upper()
        strength = coerce_importance(payload.get("strength", 0.5))

        if not memory1_id or not memory2_id:
            abort(400, description="'memory1_id' and 'memory2_id' are required")
        _validate_memory_id(memory1_id)
        _validate_memory_id(memory2_id)
        if memory1_id == memory2_id:
            abort(400, description="Cannot associate a memory with itself")
        if relation_type not in set(authorable_relations):
            abort(
                400,
                description=f"Relation type must be one of {sorted(authorable_relations)}",
            )

        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        timestamp = utc_now()

        relationship_props = _prepare_association_props(
            payload=payload,
            relation_type=relation_type,
            strength=strength,
            timestamp=timestamp,
            relationship_types=relation_types,
        )
        relation_config = relation_types.get(relation_type, {})

        set_clauses = [f"r.{key} = ${key}" for key in relationship_props]
        set_clause = ", ".join(set_clauses)

        try:
            result = graph.query(
                f"""
                MATCH (m1:Memory {{id: $id1}})
                MATCH (m2:Memory {{id: $id2}})
                MERGE (m1)-[r:{relation_type}]->(m2)
                SET {set_clause}
                RETURN r
                """,
                {"id1": memory1_id, "id2": memory2_id, **relationship_props},
            )
        except Exception:
            logger.exception("Failed to create association")
            abort(500, description="Failed to create association")

        if not getattr(result, "result_set", None):
            abort(404, description="One or both memories do not exist")

        response = {
            "status": "success",
            "message": f"Association created between {memory1_id} and {memory2_id}",
            "relation_type": relation_type,
            "strength": strength,
        }
        for prop in relation_config.get("properties", []):
            if prop in relationship_props:
                response[prop] = relationship_props[prop]
        emit_event(
            "memory.associate",
            {
                "memory1_id": memory1_id,
                "memory2_id": memory2_id,
                "relation_type": relation_type,
                "strength": strength,
                "count": 1,
            },
            utc_now,
        )
        return jsonify(response), 201

    def _generate_batch_embeddings_sync(contents: List[str]) -> List[Optional[List[float]]]:
        """Generate vectors inline; failed items are returned as ``None``."""
        if generate_real_embeddings_batch:
            try:
                batch_result = generate_real_embeddings_batch(
                    contents,
                    allow_placeholder_fallback=False,
                    allow_placeholder_provider=True,
                    allow_missing=True,
                )
                if len(batch_result) != len(contents):
                    logger.warning(
                        "Batch embedding returned %d vectors for %d contents, falling back",
                        len(batch_result),
                        len(contents),
                    )
                    raise ValueError("embedding count mismatch")
                return list(batch_result)
            except Exception:
                logger.exception("Batch embedding failed, falling back to individual")
        return [embed_for_storage(c) for c in contents]

    def _store_batch_embeddings_sync(qdrant_client: Any, validated: List[Dict[str, Any]]) -> str:
        """Embed and upsert persisted batch memories inline; queue any failures."""
        # A memory without a vector goes to the worker below. After a late Qdrant connection
        # the provider may not fit the collection yet, and then these calls cannot succeed.
        vector_size = state.effective_vector_size
        embeddings: List[Optional[List[float]]] = [None] * len(validated)
        if embedding_provider_is_outdated(state):
            logger.info("No fitting embedding provider yet; queueing the batch for the worker")
        else:
            embeddings = _generate_batch_embeddings_sync([v["content"] for v in validated])
            if state.effective_vector_size != vector_size:
                embeddings = [None] * len(validated)  # the collection's size was just adopted
        points = [
            point_struct(id=v["id"], vector=emb, payload=build_qdrant_payload(v))
            for v, emb in zip(validated, embeddings, strict=True)
            if emb is not None
        ]
        failed = [v for v, emb in zip(validated, embeddings, strict=True) if emb is None]
        for v in failed:
            enqueue_embedding(v["id"], v["content"])
        if not points:
            return "queued"
        try:
            qdrant_client.upsert(collection_name=collection_name, points=points)
        except Exception:
            logger.exception("Batch Qdrant upsert failed")
            for v in validated:
                enqueue_embedding(v["id"], v["content"])
            return "queued (fallback)"
        if failed:
            return f"stored ({len(points)}), queued ({len(failed)})"
        return f"stored ({len(points)})"

    @bp.route("/memory/batch", methods=["POST"])
    def store_batch() -> Any:
        """Store multiple memories in a single request.

        Graph writes are batched into one UNWIND query and committed before any
        embedding work. Vectors are then queued for the background embedding
        worker, matching ``POST /memory``, so a slow or rate-limited embedding
        provider never delays the response or the durable write.

        Body: {"memories": [{"content": "...", "tags": [...], ...}, ...],
               "sync_embeddings": false}
        Max 500 memories per request. ``sync_embeddings: true`` generates and
        upserts vectors before responding (still after the graph write), for
        benchmark ingestion that snapshots or evaluates immediately afterwards.
        In the default path enrichment is queued alongside the embedding queue,
        and waits a bounded time for each pending vector; if that wait times out
        it may miss ``SIMILAR_TO`` links. Sync mode queues enrichment after
        vectors are stored. It does not re-check content after upsert, so it
        assumes a single writer.
        """
        query_start = time.perf_counter()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="JSON body with 'memories' array required")

        single_only = {"associations", "idempotency_key"}
        if single_only.intersection(payload):
            abort(400, description="Inline associations require POST /memory")
        memories_input = payload.get("memories", [])
        if not isinstance(memories_input, list) or len(memories_input) == 0:
            abort(400, description="'memories' must be a non-empty array")
        if len(memories_input) > 500:
            abort(400, description="Batch size limit is 500 memories per request")
        sync_embeddings = payload.get("sync_embeddings", False)
        if not isinstance(sync_embeddings, bool):
            abort(400, description="'sync_embeddings' must be a boolean")

        # 1. Validate and prepare all memories
        validated = []
        for i, mem in enumerate(memories_input):
            if not isinstance(mem, dict):
                abort(400, description=f"Memory at index {i} must be an object")

            if single_only.intersection(mem):
                abort(400, description="Inline associations require POST /memory")
            content = (mem.get("content") or "").strip()
            if not content:
                abort(400, description=f"Memory at index {i} missing 'content'")
            if len(content) > MEMORY_CONTENT_HARD_LIMIT:
                abort(
                    400,
                    description=f"Memory at index {i} exceeds content limit "
                    f"({len(content)}/{MEMORY_CONTENT_HARD_LIMIT})",
                )

            # Retain the original before auto-summarization for the graph index.
            original_search_text = content
            original_content: Optional[str] = None

            # Apply soft-limit auto-summarization (same policy as single store)
            content_action = should_summarize_content(
                content, MEMORY_CONTENT_SOFT_LIMIT, MEMORY_CONTENT_HARD_LIMIT
            )
            if content_action == "summarize" and MEMORY_AUTO_SUMMARIZE:
                openai_client = get_openai_client() if get_openai_client else None
                if openai_client:
                    summary = summarize_content(
                        content,
                        openai_client,
                        CLASSIFICATION_MODEL,
                        MEMORY_SUMMARY_TARGET_LENGTH,
                        state.enrichment_circuit,
                    )
                    if summary:
                        logger.info(
                            "Auto-summarized batch memory %d: %d -> %d chars",
                            i,
                            len(content),
                            len(summary),
                        )
                        original_content = content
                        content = summary

            memory_id = str(uuid.uuid4())
            tags = normalize_tags(mem.get("tags"))
            tags_lower = [t.strip().lower() for t in tags if isinstance(t, str) and t.strip()]
            tag_prefixes = compute_tag_prefixes(tags_lower)
            importance = coerce_importance(mem.get("importance"))
            now = utc_now()
            created_at = now
            if mem.get("timestamp"):
                try:
                    created_at = normalize_timestamp(mem["timestamp"])
                except ValueError:
                    logger.warning(
                        "Invalid timestamp at index %d (%s), using current time",
                        i,
                        mem["timestamp"],
                    )

            t_valid_raw = mem.get("t_valid")
            t_valid: Optional[str] = None
            if t_valid_raw is not None and t_valid_raw != "":
                try:
                    t_valid = normalize_timestamp(t_valid_raw)
                except ValueError as exc:
                    abort(400, description=f"Memory at index {i} has invalid t_valid: {exc}")

            t_invalid_raw = mem.get("t_invalid")
            t_invalid: Optional[str] = None
            if t_invalid_raw is not None and t_invalid_raw != "":
                try:
                    t_invalid = normalize_timestamp(t_invalid_raw)
                except ValueError as exc:
                    abort(400, description=f"Memory at index {i} has invalid t_invalid: {exc}")

            metadata_raw = mem.get("metadata")
            metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
            if original_content:
                metadata["original_content"] = original_content
                metadata["was_summarized"] = True
                metadata["original_length"] = len(original_content)
            metadata_json = json.dumps(metadata, default=str)

            type_confidence = mem.get("confidence")
            if "type" in mem:
                memory_type = _explicit_memory_type(mem["type"], logger)
                type_confidence = (
                    coerce_importance(type_confidence) if type_confidence is not None else 0.9
                )
            else:
                memory_type, type_confidence = memory_classify(content)

            validated.append(
                {
                    "id": memory_id,
                    "content": content,
                    "original_search_text": original_search_text,
                    "tags": tags,
                    "tag_prefixes": tag_prefixes,
                    "importance": importance,
                    "timestamp": created_at,
                    "type": memory_type,
                    "confidence": type_confidence,
                    "updated_at": created_at,
                    "last_accessed": created_at,
                    "metadata": metadata_json,
                    "metadata_values_v2": projection(metadata_json),
                    "metadata_dict": metadata,
                    "t_valid": t_valid or created_at,
                    "t_invalid": t_invalid,
                }
            )

        # 2. Persist to FalkorDB first so slow or failing embedding providers
        #    cannot delay or discard the durable write (matches POST /memory).
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        try:
            graph_result = graph.query(
                """
                UNWIND $memories AS m
                MERGE (node:Memory {id: m.id})
                SET
                    node.content = m.content,
                    node.original_search_text = m.original_search_text,
                    node.timestamp = m.timestamp,
                    node.importance = m.importance,
                    node.tags = m.tags,
                    node.tag_prefixes = m.tag_prefixes,
                    node.type = m.type,
                    node.confidence = m.confidence,
                    node.t_valid = m.t_valid,
                    node.t_invalid = m.t_invalid,
                    node.updated_at = m.updated_at,
                    node.last_accessed = m.last_accessed,
                    node.metadata = m.metadata,
                    node.metadata_values_v2 = m.metadata_values_v2,
                    node.processed = false
                SET node:MemoryOriginalText
                """
                + label_clause("node")
                + """
                RETURN node.id
                """,
                {
                    "memories": [
                        {field: memory[field] for field in _BATCH_GRAPH_FIELDS}
                        for memory in validated
                    ]
                },
            )
        except Exception:
            logger.exception("Batch graph write failed")
            abort(500, description="Failed to store memories in FalkorDB")

        expected_ids = [memory["id"] for memory in validated]
        if not _batch_memory_write_confirmed(graph_result, expected_ids):
            logger.error(
                "Batch graph write returned %d/%d memory ids",
                len(_result_rows(graph_result)),
                len(expected_ids),
            )
            abort(500, description="Failed to store memories in FalkorDB")

        # 3. Vectors. By default hand every memory to the background embedding
        #    worker, which retries provider errors (e.g. 429s) off the request
        #    path. Benchmark ingestion opts into ``sync_embeddings`` because it
        #    snapshots or evaluates immediately after the request returns.
        qdrant_client = get_qdrant_client()
        if qdrant_client is None:
            qdrant_status = "unconfigured"
        elif sync_embeddings or state.embedding_queue is None:
            # Without a queue no worker runs, as when a WSGI server imports `app:app`
            qdrant_status = _store_batch_embeddings_sync(qdrant_client, validated)
        else:
            for v in validated:
                enqueue_embedding(v["id"], v["content"])
            qdrant_status = "queued"

        elapsed_ms = round((time.perf_counter() - query_start) * 1000, 2)
        logger.info(
            "batch_stored",
            extra={
                "count": len(validated),
                "latency_ms": elapsed_ms,
                "qdrant_status": qdrant_status,
            },
        )
        emit_event(
            "memory.store",
            {
                "count": len(validated),
                "ids": [item["id"] for item in validated][:5],
                "content_preview": f"{len(validated)} memories stored",
                "elapsed_ms": int(elapsed_ms),
            },
            utc_now,
        )
        for v in validated:
            enqueue_enrichment(v["id"])

        return (
            jsonify(
                {
                    "status": "success",
                    "stored": len(validated),
                    "memory_ids": [v["id"] for v in validated],
                    "qdrant": qdrant_status,
                    "enrichment": "queued" if state.enrichment_queue else "disabled",
                    "query_time_ms": elapsed_ms,
                }
            ),
            201,
        )

    return bp
