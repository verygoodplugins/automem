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
FIELD = "metadata_values_v2"
# All v1 API writers replace this field with trigrams or null, even when off.
# v1 readers always recheck zoverflow. The two-word marker cannot be generated
# by v1, so a rolling rollback invalidates v2 without duplicating source JSON.
LEGACY_MARKER = "zoverflow v2"
_BATCH = 64
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metadata-index")
_slot = threading.BoundedSemaphore(1)
_building = threading.Lock()


def _values(raw: str) -> str:
    """Use exactly the scorer's field, list, entity and normalization rules."""
    from automem.search.runtime_recall_helpers import (
        _iter_metadata_search_values,
        _parse_metadata_for_search,
        _search_tokens,
    )

    if len(raw) > 32768:
        return "zoverflow"
    tokens = set()
    for _, value in _iter_metadata_search_values(_parse_metadata_for_search(raw)):
        for term in _search_tokens(value):
            if 3 <= len(term) <= 64:
                # Wrap tokens so stopwords are indexed and sentinels cannot collide.
                tokens.add("v" + term + "0")
                if len(tokens) > 2048:
                    return "zoverflow"
    return " ".join(sorted(tokens)) or "zempty"


def projection(metadata: str) -> str | None:
    # Writes while disabled invalidate old projections for a later backfill.
    return _values(metadata) if MODE in ("shadow", "on") else None


def label_clause(alias: str) -> str:
    """Only internal, fixed Cypher variable names may be supplied."""
    if alias not in ("m", "node"):
        raise ValueError("Invalid metadata alias")
    if MODE not in ("shadow", "on"):
        return f" SET {alias}.metadata_grams_v1 = null "
    return f" SET {alias}:MemoryMetadataValuesV2, {alias}.metadata_grams_v1 = '{LEGACY_MARKER}' "


def incomplete(alias: str) -> str:
    if alias not in ("m", "gap"):
        raise ValueError("Invalid metadata alias")
    return (
        f"({alias}.metadata_values_v2 IS NULL OR NOT {alias}:MemoryMetadataValuesV2 "
        f"OR coalesce({alias}.metadata_grams_v1, '') <> '{LEGACY_MARKER}')"
    )


def needle(terms: list[str]) -> str | None:
    if (
        not terms
        or len(terms) > 64
        or any(not re.fullmatch("[a-z0-9]{3,64}", term) for term in terms)
    ):
        return None
    return " | ".join([f"v{term}0" for term in terms] + ["zoverflow"])


def _status(graph: Any) -> str:
    rows = graph.query(
        """
        CALL db.indexes() YIELD label, properties, types, status
        WHERE label = 'MemoryMetadataValuesV2' RETURN properties, types, status
    """
    ).result_set
    for props, kinds, status in rows:
        fields = [p for p in props if "FULLTEXT" in kinds.get(p, [])]
        if fields:
            # Reject an unexpected index definition on the reserved label.
            return str(status).upper() if fields == [FIELD] else "CONFLICT"
    return "ABSENT"


_MISSING = f"""
    MATCH (m:Memory)
    WHERE m.metadata IS NOT NULL AND {incomplete('m')}
"""
_UPDATE = f"""
    UNWIND $rows AS row
    MATCH (m:Memory {{id: row.id}})
    WHERE m.metadata = row.source AND {incomplete('m')}
    SET m.metadata_values_v2 = row.tokens, m.metadata_grams_v1 = '{LEGACY_MARKER}'
    SET m:MemoryMetadataValuesV2
    RETURN count(m)
"""


def backfill(graph: Any) -> int:
    """The versioned field is the checkpoint. Never overwrite a concurrent edit."""
    status = _status(graph)
    if status == "CONFLICT":
        raise RuntimeError("MemoryMetadataValuesV2 full-text index already in use")
    if status == "ABSENT":
        try:
            graph.query(
                "CREATE FULLTEXT INDEX FOR (m:MemoryMetadataValuesV2) ON (m.metadata_values_v2)"
            )
        except Exception:
            if _status(graph) in ("ABSENT", "CONFLICT"):
                raise
    total = 0

    # FalkorDB 6 can turn internal-ID lookups into one full scan per row.
    # Require indexed memory IDs for both the batch reads and conditional writes.
    def id_status() -> str:
        rows = graph.query(
            """
            CALL db.indexes() YIELD label, types, status
            WHERE label = 'Memory' RETURN types, status
        """
        ).result_set
        for types, state in rows:
            if "RANGE" in types.get("id", []):
                return str(state).upper()
        return "ABSENT"

    if id_status() == "ABSENT":
        try:
            graph.query("CREATE INDEX FOR (m:Memory) ON (m.id)")
        except Exception:
            if id_status() == "ABSENT":
                raise
    for _ in range(300):
        if id_status() == "OPERATIONAL":
            break
        time.sleep(0.2)
    else:
        raise RuntimeError("Memory ID index not ready")

    # Collect only keys in one pass. Fetch the large JSON values 64 at a time.
    # Repeat to catch concurrent edits, with a bound on retries under churn.
    for _ in range(3):
        keys = graph.query(_MISSING + " RETURN collect(m.id)").result_set[0][0]
        if not keys:
            break
        for offset in range(0, len(keys), _BATCH):
            rows = graph.query(
                "MATCH (m:Memory) WHERE m.id IN $ids AND m.metadata IS NOT NULL RETURN m.id, m.metadata",
                {"ids": keys[offset : offset + _BATCH]},
            ).result_set
            if not rows:
                continue
            batch = [{"id": key, "source": raw, "tokens": _values(raw)} for key, raw in rows]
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


class ShadowRows(list):
    """Carry a sampled lookup from prefetch until the primary IDs are known."""

    def __init__(self, rows, lookup, elapsed, prefetch):
        super().__init__(rows)
        self.lookup = lookup
        self.elapsed = elapsed
        self.prefetch = prefetch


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
    return ShadowRows(actual, lambda: _lookup(graph, query, params, expression), elapsed, prefetch)


def compare_ranked(actual: ShadowRows, matches: list, rank: Callable[[list], list]) -> None:
    # Freeze results before fusion mutates them. No IDs or query text enter the logs.
    def signature(records: list) -> list:
        return [(record["id"], record["match_score"]) for record in records]

    if not _slot.acquire(blocking=False):
        return
    baseline = signature(matches)

    def compare() -> None:
        try:
            then = time.perf_counter()
            path, rows = actual.lookup()
            took = (time.perf_counter() - then) * 1000
            counts = ""
            if rows is not None:
                other = signature(rank(rows))
                path = "equal" if baseline == other else "different"
                old = {key for key, _ in baseline}
                new = {key for key, _ in other}
                counts = f" added={len(new-old)} lost={len(old-new)}"
            log.info(
                "metadata_index mode=shadow version=2 stage=ranked path=%s prefetch=%d "
                "scan_ms=%.2f index_ms=%.2f count=%d%s",
                path,
                actual.prefetch,
                actual.elapsed,
                took,
                len(baseline),
                counts,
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
