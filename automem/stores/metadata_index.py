"""Optional FalkorDB candidate index. Only the original predicate decides matches."""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from automem.search import recall_timing as timing

log = logging.getLogger(__name__)
MODE = os.getenv("RECALL_METADATA_INDEX", "off").strip().lower()
FIELD = "metadata_grams_v1"
_BATCH = 64
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metadata-index")
_slot = threading.BoundedSemaphore(1)
_building = threading.Lock()


# Any term the existing ASCII prefilter can match occurs in one of these runs.
# Cap expansion of long original_content values. Always recheck overflow records.
def _grams(text: str) -> str:
    if len(text) > 32768:
        return "zoverflow"
    tokens = set()
    for word in re.findall("[a-z0-9]{3,}", text.lower()):
        for i in range(len(word) - 2):
            tokens.add("z" + word[i : i + 3])
            if len(tokens) > 2048:
                return "zoverflow"
    return " ".join(sorted(tokens)) or "zempty"


def projection(metadata: str) -> str | None:
    # Writes while disabled invalidate old projections for a later backfill.
    return _grams(metadata) if MODE in ("shadow", "on") else None


def needle(terms: list[str]) -> str | None:
    if not terms or any(not re.fullmatch("[a-z0-9]{3,64}", term) for term in terms):
        return None
    return " | ".join([f"({_grams(term)})" for term in terms] + ["zoverflow"])


def _status(graph: Any) -> str:
    rows = graph.query(
        """
        CALL db.indexes() YIELD label, properties, types, status
        WHERE label = 'Memory' RETURN properties, types, status
    """
    ).result_set
    for props, kinds, status in rows:
        fields = [p for p in props if "FULLTEXT" in kinds.get(p, [])]
        if fields:
            # Never extend or search an operator's unrelated full-text index.
            return str(status).upper() if fields == [FIELD] else "CONFLICT"
    return "ABSENT"


_MISSING = """
    MATCH (m:Memory)
    WHERE m.metadata IS NOT NULL AND m.metadata_grams_v1 IS NULL
"""
_UPDATE = """
    UNWIND $rows AS row
    WITH row, row.id AS node_id
    MATCH (m:Memory)
    WHERE id(m) = node_id AND m.metadata = row.source AND m.metadata_grams_v1 IS NULL
    SET m.metadata_grams_v1 = row.grams
    RETURN count(m)
"""


def backfill(graph: Any) -> int:
    """The versioned field is the checkpoint. Never overwrite a concurrent edit."""
    status = _status(graph)
    if status == "CONFLICT":
        raise RuntimeError("Memory full-text index already in use")
    if status == "ABSENT":
        try:
            graph.query("CREATE FULLTEXT INDEX FOR (m:Memory) ON (m.metadata_grams_v1)")
        except Exception:
            if _status(graph) in ("ABSENT", "CONFLICT"):
                raise
    total = 0
    # Bound reads by internal ID so each new batch skips the completed prefix.
    # Fresh passes repair holes left by concurrent edits or recycled node IDs.
    for _ in range(3):
        bounds = graph.query(_MISSING + " RETURN min(id(m)), max(id(m))").result_set
        if not bounds or bounds[0][0] is None:
            return total
        first, last = bounds[0]
        for lo in range(first, last + 1, _BATCH):
            rows = graph.query(
                _MISSING + " AND id(m) >= $lo AND id(m) < $hi RETURN id(m), m.metadata",
                {"lo": lo, "hi": lo + _BATCH},
            ).result_set
            if not rows:
                continue
            batch = [{"id": key, "source": raw, "grams": _grams(raw)} for key, raw in rows]
            total += graph.query(_UPDATE, {"rows": batch}).result_set[0][0]
            time.sleep(0.05)
    if graph.query(_MISSING + " RETURN 1 LIMIT 1").result_set:
        raise RuntimeError("Metadata backfill incomplete")
    return total


def start(graph: Any) -> None:
    if MODE not in ("shadow", "on") or not _building.acquire(blocking=False):
        return

    def run() -> None:
        try:
            count = backfill(graph)
            log.info("metadata_index backfilled=%d", count)
        except Exception as exc:
            # Driver messages can contain the serialized query and metadata.
            log.warning("metadata_index backfill_error=%s", type(exc).__name__)

        finally:
            _building.release()

    # An interrupted build can resume at the next startup. Do not block shutdown.
    try:
        threading.Thread(target=run, name="metadata-backfill", daemon=True).start()
    except Exception:
        _building.release()
        raise


def _lookup(graph: Any, query: str, params: dict, expression: str) -> tuple[str, list | None]:
    if _status(graph) != "OPERATIONAL":
        return "unavailable", None
    # Request one extra result to expose ties crossing the bounded cutoff.
    rows = graph.query(query, dict(params, needle=expression, limit=params["limit"] + 1)).result_set
    if any(row[-3] == -1 for row in rows):
        return "incomplete", None
    if any(x[-3:] == y[-3:] for x, y in zip(rows, rows[1:])):
        return "tie", None
    return "index", [row[:-2] for row in rows[: params["limit"]]]


def _signature(rows: list, prefetch: bool) -> list:
    return [(row[1] if prefetch else row[0].properties["id"], row[-1]) for row in rows]


def search(
    graph: Any, scan: Callable[[], list], query: str, params: dict, terms: list[str], prefetch: bool
) -> list:
    if MODE not in ("shadow", "on") or _building.locked():
        return scan()
    if MODE == "shadow" and random.random() >= 0.1:
        return scan()
    expression = needle(terms)
    if not expression:
        log.info("metadata_index mode=%s path=length", MODE)
        return scan()
    if MODE == "on":
        try:
            with timing.measure("metadata_index"):
                path, rows = _lookup(graph, query, params, expression)
            if rows is not None:
                return rows
            log.info("metadata_index mode=on path=%s", path)
        except Exception as exc:
            log.warning("metadata_index lookup_error=%s", type(exc).__name__)
        return scan()

    before = time.perf_counter()
    actual = scan()
    elapsed = (time.perf_counter() - before) * 1000
    # The answer always comes from the scan. Drop samples under load rather than
    # queueing old queries and measuring drift from intervening writes.
    if not _slot.acquire(blocking=False):
        return actual

    def compare() -> None:
        try:
            then = time.perf_counter()
            path, rows = _lookup(graph, query, params, expression)
            took = (time.perf_counter() - then) * 1000
            if rows is not None:
                path = (
                    "equal"
                    if _signature(actual, prefetch) == _signature(rows, prefetch)
                    else "different"
                )
            log.info(
                "metadata_index mode=shadow path=%s prefetch=%d scan_ms=%.2f index_ms=%.2f count=%d",
                path,
                prefetch,
                elapsed,
                took,
                len(actual),
            )
        except Exception as exc:
            log.warning("metadata_index shadow_error=%s", type(exc).__name__)
        finally:
            _slot.release()

    try:
        _pool.submit(compare)
    except Exception as exc:
        _slot.release()
        log.warning("metadata_index submit_error=%s", type(exc).__name__)
    return actual
