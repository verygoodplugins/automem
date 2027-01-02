"""Read all memories, or a given set of them, from FalkorDB.

FalkorDB cuts a result off at RESULTSET_SIZE (10,000 rows by default) without an error. So
these functions never ask for more rows at once than it returns. To embed many memories,
find the ids first and read each batch right before its use. That takes little memory, and a
memory that changed meanwhile is read as it is now.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple

from automem.backup import _resultset_cap

ID_PAGE_SIZE = 5000
# A larger page of texts can take longer than FalkorDB's default query timeout of one second
MEMORY_PAGE_SIZE = 500

MEMORY_ROWS_QUERY = """
    MATCH (m:Memory)
    WHERE m.id IN $ids
    RETURN m.id AS id,
           m.content AS content,
           m.tags AS tags,
           m.importance AS importance,
           m.timestamp AS timestamp,
           m.type AS type,
           m.confidence AS confidence,
           m.metadata AS metadata,
           m.updated_at AS updated_at,
           m.last_accessed AS last_accessed,
           m.t_valid AS t_valid,
           m.t_invalid AS t_invalid,
           m.archived AS archived,
           m.relevance_score AS relevance_score
"""


def _timestamp_order(row: List[Any]) -> Tuple[int, Any]:
    """Sort like ORDER BY in FalkorDB: lists, text, booleans, numbers, then no timestamp."""
    timestamp = row[1]
    if isinstance(timestamp, str):
        return 1, timestamp
    if isinstance(timestamp, bool):
        return 2, timestamp
    if isinstance(timestamp, (int, float)):
        return 3, timestamp
    return (4 if timestamp is None else 0), 0


def find_memory_ids(
    graph: Any, *, newest_first: bool, limit: Optional[int] = None, with_content: bool = False
) -> List[Any]:
    """Return the ids of all memories in the order of their timestamps.

    With `limit`, only the first ones of that order. `with_content` leaves out memories
    without content before the limit applies.
    """
    newest = graph.query("MATCH (m:Memory) RETURN max(id(m))").result_set
    if not newest or newest[0][0] is None:
        return []
    page = _resultset_cap(graph, ID_PAGE_SIZE)
    content = "AND m.content IS NOT NULL" if with_content else ""
    found: List[List[Any]] = []
    for lo in range(0, int(newest[0][0]) + 1, page):
        rows = graph.query(
            f"""
            MATCH (m:Memory)
            WHERE id(m) >= $lo AND id(m) < $hi
            {content}
            RETURN m.id AS id, m.timestamp AS timestamp
            """,
            {"lo": lo, "hi": lo + page},
        ).result_set
        found.extend(row for row in rows or [] if row[0])
    found.sort(key=_timestamp_order, reverse=newest_first)
    return [row[0] for row in found[:limit]]


def fetch_memory_rows(graph: Any, memory_ids: Iterable[Any]) -> List[List[Any]]:
    """Return the fields in MEMORY_ROWS_QUERY of each given memory that still exists."""
    ids = list(memory_ids)
    page = _resultset_cap(graph, MEMORY_PAGE_SIZE)
    rows: dict[Any, List[Any]] = {}
    for start in range(0, len(ids), page):
        result = graph.query(MEMORY_ROWS_QUERY, {"ids": ids[start : start + page]})
        rows.update((row[0], row) for row in result.result_set or [])
    return [rows[memory_id] for memory_id in ids if memory_id in rows]
