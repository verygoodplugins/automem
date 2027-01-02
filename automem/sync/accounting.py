from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set

from automem.backup import _resultset_cap
from automem.stores.vector_payload import content_fingerprint, payload_fingerprint
from automem.stores.vector_store import _build_qdrant_tag_filter

# A larger page of texts can take longer than FalkorDB's default query timeout of one second
TEXT_PAGE_SIZE = 1000
RECHECK_PAGE_SIZE = 500


@dataclass(frozen=True)
class VectorDrift:
    """What FalkorDB and Qdrant hold, and where Qdrant has to follow."""

    memory_ids: Set[str]
    point_ids: Set[str]
    missing: Set[str]
    outdated: Dict[str, str]  # the present text of each memory whose point has another one


def _normalized_excluded_types(excluded_types: Iterable[str] | None) -> List[str]:
    return [
        str(memory_type).strip()
        for memory_type in (excluded_types or [])
        if str(memory_type).strip()
    ]


def _excluded_type_params(excluded_types: Iterable[str] | None) -> dict[str, Any]:
    excluded = _normalized_excluded_types(excluded_types)
    return {"excluded_types": excluded} if excluded else {}


def _memory_type_where(excluded_types: Iterable[str] | None, alias: str = "m") -> str:
    excluded = _normalized_excluded_types(excluded_types)
    if not excluded:
        return ""
    return f"WHERE NOT coalesce({alias}.type, '') IN $excluded_types"


def count_falkor_memories(graph: Any, excluded_types: Iterable[str] | None) -> int:
    """Count vector-sync-eligible graph memories."""
    result = graph.query(
        f"""
        MATCH (m:Memory)
        {_memory_type_where(excluded_types)}
        RETURN COUNT(m) as count
        """,
        _excluded_type_params(excluded_types),
    )
    rows = getattr(result, "result_set", []) or []
    if not rows:
        return 0
    return int(rows[0][0] or 0)


def fetch_falkor_text_hashes(
    graph: Any, excluded_types: Iterable[str] | None
) -> Dict[str, Optional[str]]:
    """Fingerprint the text of each vector-sync-eligible memory. None: it has no text.

    Reads windows of node ids, because FalkorDB cuts a long result off without an error.
    """
    newest = graph.query("MATCH (m:Memory) RETURN max(id(m))").result_set
    if not newest or newest[0][0] is None:
        return {}
    page = _resultset_cap(graph, TEXT_PAGE_SIZE)
    excluded = _memory_type_where(excluded_types).replace("WHERE", "AND", 1)
    hashes: Dict[str, Optional[str]] = {}
    for lo in range(0, int(newest[0][0]) + 1, page):
        result = graph.query(
            f"""
            MATCH (m:Memory)
            WHERE id(m) >= $lo AND id(m) < $hi
            {excluded}
            RETURN m.id AS id, m.content AS content
            """,
            {"lo": lo, "hi": lo + page, **_excluded_type_params(excluded_types)},
        )
        for memory_id, content in result.result_set or []:
            if memory_id:
                has_text = isinstance(content, str) and content
                hashes[str(memory_id)] = content_fingerprint(content) if has_text else None
    return hashes


def _qdrant_exclusion_filter(excluded_types: Iterable[str] | None) -> Any:
    return _build_qdrant_tag_filter(None, excluded_types=excluded_types)


def count_qdrant_points(
    qdrant_client: Any,
    collection_name: str,
    excluded_types: Iterable[str] | None,
) -> int:
    """Count vector-sync-eligible Qdrant points."""
    count_filter = _qdrant_exclusion_filter(excluded_types)
    count_fn = getattr(qdrant_client, "count", None)
    if count_fn is not None:
        result = count_fn(
            collection_name=collection_name,
            count_filter=count_filter,
            exact=True,
        )
        return int(getattr(result, "count", result) or 0)

    return len(fetch_qdrant_text_hashes(qdrant_client, collection_name, excluded_types))


def fetch_qdrant_text_hashes(
    qdrant_client: Any,
    collection_name: str,
    excluded_types: Iterable[str] | None,
) -> Dict[str, Optional[str]]:
    """Fingerprint the text that each vector-sync-eligible point was written for.

    None: the payload does not tell.
    """
    hashes: Dict[str, Optional[str]] = {}
    scroll_filter = _qdrant_exclusion_filter(excluded_types)
    offset = None

    while True:
        result = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=1000,
            offset=offset,
            with_payload=["content_hash", "content"],
            with_vectors=False,
        )
        points, next_offset = result
        for point in points:
            hashes[str(point.id)] = payload_fingerprint(point.payload)

        if next_offset is None:
            break
        offset = next_offset

    return hashes


def _vector_writes(state: Any) -> Set[str]:
    """Memories whose point a request is about to write itself."""
    with state.embedding_lock:
        return set(state.vector_writes)


def find_outdated_vectors(
    graph: Any, qdrant_client: Any, collection_name: str, ids: List[str], state: Any = None
) -> Dict[str, str]:
    """Return the present text of each given memory whose point was written for another one.

    With `state`, leave out the memories whose point a request is about to write.
    """
    outdated: Dict[str, str] = {}
    page_size = _resultset_cap(graph, RECHECK_PAGE_SIZE) if ids else RECHECK_PAGE_SIZE
    for start in range(0, len(ids), page_size):
        page = ids[start : start + page_size]
        # The same order as in `find_vector_drift`: the graph, the notes, the points
        rows = graph.query(
            "MATCH (m:Memory) WHERE m.id IN $ids RETURN m.id AS id, m.content AS content",
            {"ids": page},
        ).result_set
        writes = _vector_writes(state) if state else ()
        points = qdrant_client.retrieve(
            collection_name=collection_name,
            ids=page,
            with_payload=["content_hash", "content"],
            with_vectors=False,
        )
        stored = {str(point.id): payload_fingerprint(point.payload) for point in points}
        for memory_id, content in rows or []:
            if not isinstance(content, str) or not content or memory_id in writes:
                continue
            if stored.get(memory_id) not in (None, content_fingerprint(content)):
                outdated[memory_id] = content
    return outdated


def find_vector_drift(
    graph: Any,
    qdrant_client: Any,
    collection_name: str,
    excluded_types: Iterable[str] | None,
    state: Any,
) -> VectorDrift:
    """Compare every memory with its point, by id and by text.

    Requests go on meanwhile. They write FalkorDB first and Qdrant second, and one that
    writes a point itself has a note in `state.vector_writes` from before the first write
    until after the second. A repair would replace its vector, which can come from the
    caller. So the notes are read between the two scans: a write that has ended by then is
    in the scan of Qdrant. An edit can also begin and end after its memory was scanned.
    That looks like an older text in Qdrant, so those memories are read again.
    """
    memories = fetch_falkor_text_hashes(graph, excluded_types)
    writes = _vector_writes(state)
    points = fetch_qdrant_text_hashes(qdrant_client, collection_name, excluded_types)
    suspects = [
        memory_id
        for memory_id, text_hash in memories.items()
        if text_hash and points.get(memory_id) not in (None, text_hash)
    ]
    return VectorDrift(
        memory_ids=set(memories),
        point_ids=set(points),
        missing=memories.keys() - points.keys() - writes,
        outdated=find_outdated_vectors(graph, qdrant_client, collection_name, suspects, state),
    )
