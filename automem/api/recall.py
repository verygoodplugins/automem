from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from flask import Blueprint, abort, jsonify, request
from werkzeug.exceptions import ServiceUnavailable

from automem.api.stream import emit_event, preview_text
from automem.config import (
    COLLECTION_NAME,
    DEFAULT_EXPAND_RELATIONS,
    FILTERABLE_RELATIONS,
    RECALL_ADAPTIVE_FLOOR,
    RECALL_EXCLUDED_TYPES,
    RECALL_EXPANSION_LIMIT,
    RECALL_METADATA_SEARCH_ENABLED,
    RECALL_MIN_SCORE,
    RECALL_QUERY_WORKERS,
    RECALL_RECENCY_BIAS,
    RECALL_RELATION_LIMIT,
    RECALL_VECTOR_FETCH_CAP,
    RECALL_VECTOR_OVERFETCH,
    SEARCH_WEIGHT_TEMPORAL,
    canonicalize_relation_type,
    expand_relation_query_types,
    normalize_relation_type,
)
from automem.search import recall_timing as timing
from automem.search.runtime_recall_helpers import (
    _graph_keyword_search,
    _hydrate_vector_relations,
    _metadata_keyword_search,
    _metadata_rows,
)
from automem.search.runtime_relations import fetch_relations_batch
from automem.utils.graph import _serialize_node
from automem.utils.scoring import active_score_weights
from automem.utils.time import _parse_iso_datetime, query_has_temporal_intent, utc_now

DEFAULT_STYLE_PRIORITY_TAGS: Set[str] = {
    "coding-style",
    "style",
    "style-guide",
    "preferences",
    "preference:coding",
}

RECALL_EVENT_ID_CAP = 25

CONTEXT_STYLE_KEYWORDS: Set[str] = {
    "style",
    "styles",
    "guideline",
    "guidelines",
    "pep8",
    "formatting",
    "lint",
    "preference",
    "preferences",
}

LANGUAGE_ALIASES: Dict[str, Set[str]] = {
    "python": {"python", "py"},
    "typescript": {"typescript", "ts", "tsx"},
    "javascript": {"javascript", "js", "jsx"},
    "go": {"go", "golang"},
    "rust": {"rust"},
    "java": {"java"},
    "csharp": {"csharp", "c#", "cs"},
    "cpp": {"c++", "cpp", "cc", "cxx"},
    "swift": {"swift"},
}

EXTENSION_LANGUAGE_MAP: Dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cs": "csharp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".swift": "swift",
}

STATE_SUPPRESSING_RELATIONS: Set[str] = {"INVALIDATED_BY", "EVOLVED_INTO"}

# Maximum supersession hops walked when resolving a replacement chain to its
# head (issue #159): A→B→C→… stops after this many edges from the original
# memory. Bounds query fan-out and guards against pathological chains.
STATE_REPLACEMENT_MAX_DEPTH = 5

# Words to skip when extracting entities from queries
ENTITY_STOPWORDS: Set[str] = {
    "What",
    "Would",
    "Could",
    "Does",
    "Did",
    "How",
    "Why",
    "When",
    "Where",
    "Which",
    "Who",
    "Whose",
    "Will",
    "Can",
    "Should",
    "Has",
    "Have",
    "Had",
    "Is",
    "Are",
    "Was",
    "Were",
    "Do",
    "Been",
    "Being",
    "The",
    "Answer",
    "Yes",
    "No",
    "Likely",
    "Based",
    "According",
    "Since",
    "Because",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "National",
    "American",
    "European",
    "Asian",
    "African",
}


def _extract_query_entities(query: str) -> List[str]:
    """
    Extract named entities (people, places) from a query.

    This enables entity-aware recall for questions like:
    "Would Caroline pursue writing?" -> extracts "Caroline"

    The recall can then run additional searches for entity-specific memories.
    """
    if not query:
        return []

    words = query.split()
    entities = []

    for i, word in enumerate(words):
        # Clean punctuation
        clean_word = re.sub(r"[^\w]", "", word)

        if len(clean_word) < 2:
            continue
        if clean_word in ENTITY_STOPWORDS:
            continue
        # Skip possessives (handle separately)
        if "'s" in word or "’s" in word:
            continue

        # Check for capitalized word (potential name)
        if len(clean_word) > 1 and clean_word[0].isupper() and clean_word[1:].islower():
            # Skip if first word (sentence start)
            if i == 0:
                continue
            # Skip if after sentence boundary
            if i > 0 and words[i - 1][-1] in ".?!":
                continue
            entities.append(clean_word)

    # Handle possessives like "John's" or "Caroline’s"
    possessives = re.findall(r"\b([A-Z][a-z]+)['’]s\b", query)
    for p in possessives:
        if p not in ENTITY_STOPWORDS and p not in entities:
            entities.append(p)

    return list(set(entities))


def _extract_topic_keywords(query: str, exclude_entities: Optional[List[str]] = None) -> List[str]:
    """
    Extract meaningful topic keywords from a query.

    For "Would Caroline pursue writing as a career?" extracts:
    ["writing", "career"]

    These can be combined with entities for broader searches.
    """
    if not query:
        return []

    # Build exclusion set (lowercase entity names to skip)
    exclude_lower = set()
    if exclude_entities:
        exclude_lower = {e.lower() for e in exclude_entities}

    # Common question/filler words to skip
    skip_words = {
        "would",
        "could",
        "should",
        "will",
        "can",
        "may",
        "might",
        "does",
        "did",
        "has",
        "have",
        "had",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "the",
        "a",
        "an",
        "to",
        "for",
        "of",
        "in",
        "on",
        "at",
        "by",
        "with",
        "about",
        "as",
        "if",
        "or",
        "and",
        "but",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "he",
        "she",
        "his",
        "her",
        "him",
        "likely",
        "probably",
        "possibly",
        "considered",
        "pursue",
        "want",
        "like",
        "prefer",
        "interested",
        "still",
        "ever",
        "more",
        "most",
        "some",
        "any",
        "all",
        "only",
    }

    # Extract words, lowercase, filter
    words = re.findall(r"\b[a-z]{4,}\b", query.lower())
    topics = [w for w in words if w not in skip_words and w not in exclude_lower]

    # Return unique topics, preserving order
    seen = set()
    result = []
    for t in topics:
        if t not in seen:
            seen.add(t)
            result.append(t)

    return result[:5]  # Limit to 5 topics


def _fingerprint_content(content: str) -> Optional[str]:
    """Lightweight content fingerprint for deduping near-identical memories."""
    if not content:
        return None
    cleaned = (
        re.sub(r"[`*_#>~\-]", " ", str(content).lower())
        .encode("ascii", "ignore")
        .decode("ascii", "ignore")
    )
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    return cleaned


@timing.measure("dedupe")
def _dedupe_results(results: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Dedupe by memory ID or content fingerprint, keeping highest-score/newest."""
    buckets: Dict[str, Dict[str, Any]] = {}
    removed = 0

    def _mem_id(res: Dict[str, Any]) -> Optional[str]:
        mem = res.get("memory") or {}
        for key in ("id", "memory_id", "uuid"):
            if mem.get(key):
                return str(mem[key])
        if res.get("id"):
            return str(res["id"])
        return None

    # Track fingerprints separately to catch same-content with different IDs
    fp_to_key: Dict[Tuple[str, str], str] = {}
    id_to_key: Dict[str, str] = {}

    for res in results:
        mem = res.get("memory") or {}
        mid = _mem_id(res)
        metadata = mem.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (ValueError, TypeError):
                metadata = {}
        original = metadata.get("original_content") if isinstance(metadata, dict) else None
        content_fp = _fingerprint_content(mem.get("content") or "")
        original_fp = _fingerprint_content(original) if isinstance(original, str) else None
        fp = (content_fp, original_fp or "") if content_fp else None
        key = f"id:{mid}" if mid else (f"fp:{fp}" if fp else None)
        if key is None:
            buckets[f"raw:{len(buckets)}"] = {"item": res, "sources": []}
            continue

        # Check for existing by ID first, then by fingerprint
        existing_key = None
        if mid and mid in id_to_key:
            existing_key = id_to_key[mid]
        elif key in buckets:
            existing_key = key
        elif fp and fp in fp_to_key:
            # Same content but different ID - merge into existing
            existing_key = fp_to_key[fp]

        if existing_key:
            existing = buckets[existing_key]["item"]
            removed += 1

            def _score(item: Dict[str, Any]) -> float:
                return float(item.get("final_score") or item.get("score") or 0.0)

            def _ts(item: Dict[str, Any]) -> str:
                return str((item.get("memory") or {}).get("timestamp") or "")

            choose_new = _score(res) > _score(existing) or (
                _score(res) == _score(existing) and _ts(res) > _ts(existing)
            )
            if choose_new:
                buckets[existing_key]["item"] = res
            buckets[existing_key]["sources"].append(mid or "unknown")
            if mid:
                id_to_key[mid] = existing_key
            if fp:
                fp_to_key.setdefault(fp, existing_key)
        else:
            buckets[key] = {"item": res, "sources": [mid or "unknown"]}
            if mid:
                id_to_key[mid] = key
            # Track this fingerprint -> key mapping
            if fp:
                fp_to_key[fp] = key

    deduped: List[Dict[str, Any]] = []
    for entry in buckets.values():
        item = entry["item"]
        if len(entry["sources"]) > 1:
            item["deduped_from"] = sorted(set(entry["sources"]))
        deduped.append(item)

    return deduped, removed


def _result_memory_id(result: Dict[str, Any]) -> str:
    memory = result.get("memory") or {}
    return str(
        result.get("id") or memory.get("id") or memory.get("memory_id") or memory.get("uuid") or ""
    ).strip()


def _timestamp_epoch_or_none(value: Any) -> Optional[float]:
    parsed = _parse_iso_datetime(value)
    if parsed is None:
        return None
    try:
        return parsed.timestamp()
    except (OSError, OverflowError, ValueError):  # pragma: no cover - platform date limits
        return None


def _timestamp_epoch_for_sort(result: Dict[str, Any]) -> float:
    """Best-effort epoch seconds for the result's memory timestamp (0.0 fallback).

    Defensive parse: unparseable or missing timestamps sort as the epoch so
    they lose timestamp tiebreaks against dated results without raising.
    """
    memory = result.get("memory") or {}
    epoch = _timestamp_epoch_or_none(memory.get("timestamp"))
    return epoch if epoch is not None else 0.0


def _score_sort_key(result: Dict[str, Any]) -> Tuple[float, bool, float, float, float]:
    """Sort key for score-ordered recall results (ascending sort, descending fields negated).

    Order: final score desc, qdrant-sourced first, original score desc,
    importance desc, then memory timestamp desc — so exact ties order
    newest-first deterministically (issue #159).
    """
    memory = result.get("memory") or {}
    return (
        -float(result.get("final_score", 0.0)),
        result.get("source") != "qdrant",
        -float(result.get("original_score", 0.0)),
        -float(memory.get("importance", 0.0) or 0.0),
        -_timestamp_epoch_for_sort(result),
    )


def _state_reason_for_memory(memory: Dict[str, Any], now: datetime) -> Optional[str]:
    if memory.get("archived") is True:
        return "archived"

    t_valid = _parse_iso_datetime(memory.get("t_valid"))
    if t_valid is not None and t_valid > now:
        return "not_yet_valid"

    t_invalid = _parse_iso_datetime(memory.get("t_invalid"))
    if t_invalid is not None and t_invalid <= now:
        return "expired"

    return None


def _filter_inline_relation_state(
    results: List[Dict[str, Any]],
    graph: Any,
    logger: Any,
    *,
    current_only: bool = True,
    result_passes_filters: Optional[Callable[..., bool]] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    exclude_tags: Optional[List[str]] = None,
) -> None:
    """Keep edge provenance while verifying target state and optional tag scope.

    Inline summaries omit lifecycle fields and can truncate tags, so check authoritative graph nodes
    after all result paths have hydrated their relations. Missing/unverifiable
    targets retain only their ID, including when the graph lookup fails.
    """
    relations = [
        relation
        for result in results
        for relation in result.get("relations") or []
        if isinstance(relation.get("memory"), dict)
    ]
    ids = sorted({str(rel["memory"].get("id") or "") for rel in relations} - {""})
    if not relations:
        return

    active_ids: Set[str] = set()
    now = datetime.now(timezone.utc)
    if graph is not None and ids:
        try:
            records = graph.query(
                """
                MATCH (m:Memory)
                WHERE m.id IN $ids
                OPTIONAL MATCH (m)-[r]->(replacement:Memory)
                WHERE type(r) IN $types
                RETURN m, collect(replacement) AS state_replacements
                """,
                {"ids": ids, "types": sorted(STATE_SUPPRESSING_RELATIONS)},
            )
            for node, replacements in getattr(records, "result_set", []) or []:
                memory = _serialize_node(node)
                if current_only and _state_reason_for_memory(memory, now) is not None:
                    continue
                if current_only and any(
                    _state_reason_for_memory(_serialize_node(replacement), now) is None
                    for replacement in replacements or []
                    if replacement is not None
                ):
                    continue
                if result_passes_filters is not None and not result_passes_filters(
                    {"memory": memory}, None, None, tag_filters, tag_mode, tag_match, exclude_tags
                ):
                    continue
                active_ids.add(str(memory.get("id") or ""))
        except Exception:
            active_ids.clear()
            logger.exception("Failed to verify inline relation state for %d memories", len(ids))

    for relation in relations:
        memory_id = str(relation["memory"].get("id") or "")
        if memory_id not in active_ids:
            relation["memory"] = {"id": memory_id} if memory_id else {}


@timing.measure("state_read")
def _query_state_replacements(
    graph: Any,
    ordered_ids: List[str],
    now: datetime,
    logger: Any,
    terminal_ids: Set[str],
) -> Dict[str, Dict[str, Any]]:
    """Batch-load the first *active* replacement for each id via one supersession hop."""
    try:
        records = graph.query(
            """
            MATCH (m:Memory)-[r:INVALIDATED_BY|EVOLVED_INTO]->(related:Memory)
            WHERE m.id IN $ids
            WITH m.id AS source_id, r, related,
                 size((related)-[:INVALIDATED_BY|EVOLVED_INTO]->(:Memory)) AS successors
            ORDER BY source_id, coalesce(r.updated_at, related.timestamp) DESC
            RETURN collect([source_id, type(r),
                            coalesce(r.strength, r.score, r.confidence, r.similarity,
                                     toFloat(r.count), 0.0),
                            r.kind, related, successors]) AS replacements
            """,
            {"ids": ordered_ids},
        )
        # One aggregate row avoids silently dropping supersessions when
        # FalkorDB applies RESULTSET_SIZE to a combined candidate pool.
        [[edges]] = records.result_set
    except Exception as exc:
        logger.exception(
            "Failed to load current-state replacements for %d memories", len(ordered_ids)
        )
        # A failed lookup cannot distinguish current from superseded memories.
        # Do not return a successful response that may contain stale facts.
        raise ServiceUnavailable("Current memory state could not be verified") from exc

    replacements: Dict[str, Dict[str, Any]] = {}
    for source_id, relation_type, strength, relation_kind, related, successors in edges:
        source_id = str(source_id or "")
        if not source_id or source_id in replacements:
            continue

        replacement = _serialize_node(related)
        replacement_id = str(replacement.get("id") or "")
        if not replacement_id:
            continue
        if _state_reason_for_memory(replacement, now) is not None:
            continue

        normalized_type, normalized_props = normalize_relation_type(
            relation_type,
            {"kind": relation_kind} if relation_kind else {},
        )
        replacement["_state_relation"] = {
            "type": normalized_type,
            "strength": float(strength or 0.0),
        }
        kind = normalized_props.get("kind")
        if kind:
            replacement["_state_relation"]["kind"] = kind
        replacements[source_id] = replacement
        if successors == 0:
            terminal_ids.add(replacement_id)

    return replacements


def _active_replacements_for_memories(
    graph: Any,
    memory_ids: List[str],
    now: datetime,
    logger: Any,
) -> Dict[str, Dict[str, Any]]:
    """Resolve each superseded memory to the *head* of its supersession chain.

    First hop is a single batch query (unchanged from the original single-hop
    behavior). When a replacement was found, additional batched rounds check
    whether each replacement is itself superseded, walking
    INVALIDATED_BY/EVOLVED_INTO chains to their head — bounded at
    ``STATE_REPLACEMENT_MAX_DEPTH`` hops and cycle-safe via a per-source
    visited set. The returned mapping keeps the original contract:
    ``{source_id: head_replacement}`` where the head carries the FIRST hop's
    ``_state_relation`` (the edge that actually superseded the source), so
    downstream provenance (``state_replaces``, ``relations[0].from``) keeps
    pointing at the original replaced memory.
    """
    ordered_ids = list(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
    if graph is None or not ordered_ids:
        return {}

    # Check for outgoing supersession edges in the same graph read.
    # Only skip a hop proven empty. Keep the scope of this evidence to
    # this lookup, after candidate filtering, never across pages or queries.
    terminal_ids: Set[str] = set()
    replacements = _query_state_replacements(graph, ordered_ids, now, logger, terminal_ids)
    if not replacements:
        # No first-hop replacement found: no extra chain queries fire.
        return replacements

    visited: Dict[str, Set[str]] = {
        source_id: {source_id, str(head.get("id") or "")}
        for source_id, head in replacements.items()
    }
    # Cache per-head lookups so shared chain segments are queried once.
    hop_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    for _hop in range(STATE_REPLACEMENT_MAX_DEPTH - 1):
        frontier = sorted(
            {
                head_id
                for head_id in (str(head.get("id") or "") for head in replacements.values())
                if head_id and head_id not in hop_cache and head_id not in terminal_ids
            }
        )
        if frontier:
            hop_results = _query_state_replacements(graph, frontier, now, logger, terminal_ids)
            for head_id in frontier:
                hop_cache[head_id] = hop_results.get(head_id)

        progressed = False
        for source_id, head in replacements.items():
            next_head = hop_cache.get(str(head.get("id") or ""))
            if not next_head:
                continue
            next_id = str(next_head.get("id") or "")
            if not next_id or next_id in visited[source_id]:
                continue  # cycle: stop at the current head
            promoted = dict(next_head)
            # Keep the first-hop relation: it is the edge off the original
            # memory, which is what the provenance describes.
            promoted["_state_relation"] = head.get("_state_relation") or promoted.get(
                "_state_relation"
            )
            replacements[source_id] = promoted
            visited[source_id].add(next_id)
            progressed = True

        if not progressed:
            break

    return replacements


@timing.measure("state")
def _apply_current_state_filter(
    *,
    results: List[Dict[str, Any]],
    graph: Any,
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    start_time: Optional[str],
    end_time: Optional[str],
    tag_filters: Optional[List[str]],
    tag_mode: str,
    tag_match: str,
    exclude_tags: Optional[List[str]],
    logger: Any,
    state_debug: bool = False,
    existing_ids: Optional[Set[str]] = None,
    dedupe_replacements: bool = True,
    priority_aliases: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    now = datetime.now(timezone.utc)
    filtered_results: List[Dict[str, Any]] = []
    seen_ids = set(existing_ids or ())
    seen_ids.update(_result_memory_id(result) for result in results if _result_memory_id(result))
    replacements_by_id = _active_replacements_for_memories(
        graph,
        [_result_memory_id(result) for result in results],
        now,
        logger,
    )
    suppressed_debug: List[Dict[str, Any]] = []
    replacements_debug: List[Dict[str, Any]] = []
    suppressed_count = 0
    replacement_count = 0

    for result in results:
        memory = result.get("memory") or {}
        memory_id = _result_memory_id(result)
        reason = _state_reason_for_memory(memory, now)
        replacement = None
        relation_type = None

        if memory_id:
            replacement = replacements_by_id.get(memory_id)
            if replacement is not None:
                relation = replacement.get("_state_relation") or {}
                relation_type = str(relation.get("type") or "").strip() or None
                if reason is None:
                    reason = "superseded"

        if reason is None:
            filtered_results.append(result)
            continue

        suppressed_count += 1
        debug_item: Dict[str, Any] = {"id": memory_id, "reason": reason}

        if replacement is not None:
            replacement_id = str(replacement.get("id") or "")
            debug_item["replacement_id"] = replacement_id
            if relation_type:
                debug_item["relation_type"] = relation_type

            candidate_memory = dict(replacement)
            relation = candidate_memory.pop("_state_relation", {})
            candidate = {
                "id": replacement_id,
                "score": float(result.get("score") or result.get("final_score") or 0.0),
                "match_score": float(result.get("match_score") or result.get("score") or 0.0),
                "match_type": "state_replacement",
                "source": "graph",
                "memory": candidate_memory,
                "relations": [
                    {
                        "type": relation.get("type", relation_type or "INVALIDATED_BY"),
                        "strength": float(relation.get("strength") or 0.0),
                        "from": memory_id,
                    }
                ],
                "state_replaces": memory_id,
                "final_score": float(result.get("final_score") or result.get("score") or 0.0),
                "score_components": dict(result.get("score_components") or {}),
            }
            # Preserve only query-topical signals actually scored for the
            # superseded memory. Their inherited names identify their origin;
            # query-independent metadata and graph relations are not copied as
            # evidence about the replacement.
            components = candidate["score_components"]
            direct_channel = {
                "vector": "vector",
                "keyword": "keyword",
                "trending": "keyword",
                "metadata": "metadata",
            }.get(result.get("match_type"))
            for component in ("vector", "keyword", "metadata", "exact"):
                value = components.get(component)
                if value is None and component == direct_channel:
                    value = result.get("match_score")
                if isinstance(value, (int, float)) and value > 0:
                    components[f"inherited_{component}"] = min(1.0, value)
            if relation.get("kind"):
                candidate["relations"][0]["kind"] = relation["kind"]

            replacement_passes_filters = bool(
                replacement_id
                and (
                    not dedupe_replacements
                    or replacement_id not in seen_ids
                    or priority_aliases is not None
                )
                and result_passes_filters(
                    candidate,
                    start_time,
                    end_time,
                    tag_filters,
                    tag_mode,
                    tag_match,
                    exclude_tags,
                )
            )
            if replacement_passes_filters and priority_aliases is not None:
                # The current head may already be in the pool, in which case
                # no synthetic state_replaces result is emitted. Keep this
                # validated alias in request-local selection state only.
                priority_aliases[memory_id] = replacement_id

            if replacement_passes_filters and (
                not dedupe_replacements or replacement_id not in seen_ids
            ):
                filtered_results.append(candidate)
                seen_ids.add(replacement_id)
                replacement_count += 1
                if state_debug:
                    replacements_debug.append(
                        {
                            "id": replacement_id,
                            "replaces_id": memory_id,
                            "relation_type": relation_type,
                        }
                    )

        if state_debug:
            suppressed_debug.append(debug_item)

    state_filter: Dict[str, Any] = {
        "current_only": True,
        "suppressed_count": suppressed_count,
        "replacement_count": replacement_count,
    }
    if state_debug:
        state_filter["suppressed"] = suppressed_debug
        state_filter["replacements"] = replacements_debug

    return filtered_results, state_filter


def _hydrate_missing_summaries_from_graph(
    results: List[Dict[str, Any]], graph: Any, logger: Any, check_enrichment: bool = False
) -> Set[str]:
    """Read summaries and already-processed IDs together. Never expose the flags."""
    if graph is None or not results:
        return set()

    results_by_id: Dict[str, Dict[str, Any]] = {}
    memory_ids: List[str] = []
    for result in results:
        memory = result.get("memory")
        if not isinstance(memory, dict):
            continue
        if memory.get("summary") and not (
            check_enrichment and not memory.get("enriched") and memory.get("content")
        ):
            continue
        memory_id = _result_memory_id(result)
        if not memory_id or memory_id in results_by_id:
            continue
        results_by_id[memory_id] = result
        memory_ids.append(memory_id)

    if not memory_ids:
        return set()

    try:
        records = graph.query(
            """
            MATCH (m:Memory)
            WHERE m.id IN $ids
            RETURN collect([m.id, m.summary, m.enriched, m.processed]) AS details
            """,
            {"ids": memory_ids},
        )
    except Exception:
        logger.debug("Failed to hydrate recall summaries from graph", exc_info=True)
        return set()

    processed = set()
    for row in records.result_set[0][0] if records.result_set else ():
        if len(row) < 2:
            continue
        key = str(row[0] or "")
        if len(row) >= 4 and (row[2] or row[3]):
            processed.add(key)
        result = results_by_id.get(key)
        if result is None or row[1] is None or (result.get("memory") or {}).get("summary"):
            continue
        memory = dict(result.get("memory") or {})
        memory["summary"] = row[1]
        result["memory"] = memory
    return processed


def _apply_scope_fallback(
    *,
    results: List[Dict[str, Any]],
    limit: int,
    fallback_query: str,
    query_text: str,
    query_tokens: List[str],
    embedding_param: Optional[str],
    graph: Any,
    qdrant_client: Any,
    vector_search: Callable[..., List[Dict[str, Any]]],
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    compute_metadata_score: Callable[
        [Dict[str, Any], str, List[str], Optional[Dict[str, Any]]],
        Tuple[float, Dict[str, Any]],
    ],
    extract_keywords: Callable[[str], List[str]],
    context_profile: Optional[Dict[str, Any]],
    start_time: Optional[str],
    end_time: Optional[str],
    tag_filters: List[str],
    tag_mode: str,
    tag_match: str,
    exclude_tags: Optional[List[str]],
    min_score: Optional[float],
    current_only: bool,
    recall_max_limit: int,
    logger: Any,
) -> List[Dict[str, Any]]:
    """Top up under-limit tag-scoped results from an unscoped vector search.

    Returns the fill results to append after the scoped results (never
    interleaved with them), each flagged ``outside_tag_scope``. Fills get
    filter parity with the scoped path: time, ``exclude_tags``, ``min_score``,
    and current-state filtering (payload-level reasons plus graph-edge
    supersession via ``_apply_current_state_filter``) all still apply — only
    the tags scope is lifted. A candidate whose tags match ``tag_filters`` is
    never a valid fill: it is in-scope by definition (already returned, or
    dropped by a score filter) and must not be resurrected mislabeled as
    outside the scope.
    """
    fill_slots = limit - len(results)
    if fill_slots <= 0:
        return []

    scoped_ids = {_result_memory_id(res) for res in results}
    scoped_ids.discard("")
    try:
        with timing.measure("fallback_vector"):
            fallback_matches = vector_search(
                qdrant_client,
                graph,
                fallback_query,
                embedding_param,
                min(limit * 2, recall_max_limit),
                set(scoped_ids),  # copy: vector_search mutates its seen set
                None,  # lifting the tag scope is the point of the fallback
                tag_mode,
                tag_match,
            )
    except Exception:
        logger.exception("Scope-fallback vector search failed")
        return []

    fallback_tokens = (
        query_tokens
        if fallback_query == query_text
        else (extract_keywords(fallback_query.lower()) if fallback_query else [])
    )

    def _in_tag_scope(res: Dict[str, Any]) -> bool:
        return bool(tag_filters) and result_passes_filters(
            res, None, None, tag_filters, tag_mode, tag_match, None
        )

    now_utc = datetime.now(timezone.utc)
    fills: List[Dict[str, Any]] = []
    for res in fallback_matches:
        if not result_passes_filters(
            res, start_time, end_time, None, tag_mode, tag_match, exclude_tags
        ):
            continue
        # In-scope candidates were either already returned or dropped by a
        # score filter; refusing them here keeps min_score/adaptive-floor
        # decisions final and the outside_tag_scope label truthful.
        if _in_tag_scope(res):
            continue
        # Cheap payload-level state check before scoring; edge-based
        # supersession runs on the survivors below.
        if current_only and _state_reason_for_memory(res.get("memory") or {}, now_utc):
            continue
        fill_score, fill_components = compute_metadata_score(
            res, fallback_query, fallback_tokens, context_profile
        )
        res.setdefault("score_components", fill_components)
        res["score_components"].update(fill_components)
        res["final_score"] = fill_score
        res["original_score"] = res.get("score", 0.0)
        res["score"] = fill_score
        fills.append(res)

    # Filter parity with the scoped path: the request's min_score applies to
    # fills too.
    if min_score is not None and min_score > 0:
        fills = [f for f in fills if float(f.get("final_score", 0.0)) >= min_score]

    # Filter parity for current state mode: the main path also suppresses
    # results superseded by graph edges (INVALIDATED_BY / EVOLVED_INTO) and
    # injects their active replacements; fills go through the same pass.
    # Replacement rows it injects are deduped against the scoped results and
    # rejected when in-scope, same as direct fills above.
    if current_only and fills:
        fills, _fill_state_info = _apply_current_state_filter(
            results=fills,
            graph=graph,
            result_passes_filters=result_passes_filters,
            start_time=start_time,
            end_time=end_time,
            tag_filters=None,  # fills are unscoped by design
            tag_mode=tag_mode,
            tag_match=tag_match,
            exclude_tags=exclude_tags,
            logger=logger,
        )
        fills = [
            f for f in fills if _result_memory_id(f) not in scoped_ids and not _in_tag_scope(f)
        ]

    for fill in fills:
        fill["outside_tag_scope"] = True

    fills.sort(key=lambda r: -float(r.get("final_score", 0.0)))
    return fills[:fill_slots]


def _split_multi_value(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, (list, tuple, set)):
        values = [str(item) for item in raw if item is not None]
    else:
        return []
    normalized: List[str] = []
    for entry in values:
        text = str(entry).strip()
        if not text:
            continue
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if parts:
            normalized.extend(parts)
        else:
            normalized.append(text)
    return normalized


def _parse_bool_param(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _tokenize_lower(text: str) -> Set[str]:
    if not text:
        return set()
    return {token for token in re.findall(r"[a-z0-9_\-\+#\.]+", text.lower()) if token}


def _detect_language_hint(
    explicit_language: Optional[str],
    context_label: str,
    active_path: str,
) -> Optional[str]:
    """Use caller-provided context only. A language name can be an ordinary word."""

    def _normalize_candidate(candidate: Optional[str]) -> Optional[str]:
        if not candidate:
            return None
        lowered = candidate.strip().lower()
        return lowered or None

    normalized_explicit = _normalize_candidate(explicit_language)
    if normalized_explicit:
        for lang, aliases in LANGUAGE_ALIASES.items():
            if normalized_explicit == lang or normalized_explicit in aliases:
                return lang

    normalized_context = _normalize_candidate(context_label)
    if normalized_context:
        for lang, aliases in LANGUAGE_ALIASES.items():
            if normalized_context == lang or normalized_context in aliases:
                return lang

    suffix = ""
    if active_path:
        try:
            suffix = Path(active_path).suffix.lower()
        except Exception:
            suffix = ""
    if suffix and suffix in EXTENSION_LANGUAGE_MAP:
        return EXTENSION_LANGUAGE_MAP[suffix]

    return None


def _build_context_profile(
    manual_tags: List[str],
    manual_types: List[str],
    manual_ids: List[str],
    language_hint: Optional[str],
    context_label: str,
) -> Optional[Dict[str, Any]]:
    priority_tags: Set[str] = {tag.strip().lower() for tag in manual_tags if tag and tag.strip()}
    priority_types: Set[str] = {typ.strip().title() for typ in manual_types if typ and typ.strip()}
    priority_id_order: List[str] = []
    priority_ids: Set[str] = set()
    for value in manual_ids:
        normalized = value.strip()
        if not normalized or normalized in priority_ids:
            continue
        priority_ids.add(normalized)
        priority_id_order.append(normalized)
    priority_keywords: Set[str] = set()

    style_focus = False
    if language_hint:
        priority_tags.update(
            {
                language_hint,
                f"{language_hint}-style",
                f"{language_hint}:style",
            }
        )
        priority_keywords.add(language_hint)
        style_focus = True

    context_tokens = _tokenize_lower(context_label)
    if context_tokens & CONTEXT_STYLE_KEYWORDS:
        style_focus = True

    if style_focus:
        priority_tags.update(DEFAULT_STYLE_PRIORITY_TAGS)
        priority_types.update({"Style", "Preference"})
    elif context_label:
        priority_tags.add(context_label.strip().lower())

    if not (priority_tags or priority_types or priority_ids or priority_keywords):
        return None

    return {
        "priority_tags": priority_tags,
        "priority_types": priority_types,
        "priority_ids": priority_ids,
        "priority_id_order": priority_id_order,
        "priority_keywords": priority_keywords,
        "weights": {
            "tag": 0.45,
            "type": 0.25,
            "keyword": 0.2,
            "anchor": 0.9,
        },
        "language": language_hint,
        "context_label": context_label,
        "require_injection": style_focus or bool(manual_tags),
    }


def _result_matches_context_priority(result: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    memory = result.get("memory", {}) or {}
    priority_ids: Set[str] = profile.get("priority_ids", set())
    priority_tags: Set[str] = profile.get("priority_tags", set())
    priority_types: Set[str] = profile.get("priority_types", set())

    memory_id = str(result.get("id") or memory.get("id") or "")
    if priority_ids and memory_id and memory_id in priority_ids:
        return True

    if priority_tags:
        tags = {
            str(tag).strip().lower()
            for tag in (memory.get("tags") or [])
            if isinstance(tag, str) and tag.strip()
        }
        for tag in tags:
            for priority_tag in priority_tags:
                if tag == priority_tag or tag.startswith(priority_tag) or priority_tag in tag:
                    return True

    if priority_types:
        mem_type = memory.get("type")
        if isinstance(mem_type, str) and mem_type.strip().title() in priority_types:
            return True

    return False


@timing.measure("priority")
def _inject_priority_memories(
    results: List[Dict[str, Any]],
    graph: Any,
    qdrant_client: Any,
    graph_keyword_search: Callable[..., List[Dict[str, Any]]],
    vector_filter_only_tag_search: Callable[..., List[Dict[str, Any]]],
    context_profile: Dict[str, Any],
    seen_ids: Set[str],
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    start_time: Optional[str],
    end_time: Optional[str],
    tag_mode: str,
    tag_match: str,
    limit: int,
    logger: Any,
    exclude_tags: Optional[List[str]] = None,
) -> bool:
    injected = False
    priority_id_order: List[str] = context_profile.get("priority_id_order") or []
    priority_tags: Set[str] = context_profile.get("priority_tags") or set()

    if priority_id_order:
        fetched_ids: Set[str] = set()
        if graph is not None:
            for memory_id in priority_id_order:
                if memory_id in seen_ids or memory_id in fetched_ids:
                    continue
                try:
                    record = graph.query(
                        "MATCH (m:Memory {id: $id}) RETURN m",
                        {"id": memory_id},
                    )
                except Exception:
                    logger.exception("Failed to fetch priority memory %s from graph", memory_id)
                    continue
                if not getattr(record, "result_set", None):
                    continue
                data = _serialize_node(record.result_set[0][0])
                priority_result = {
                    "id": memory_id,
                    "memory": data,
                    "source": "graph",
                    "match_type": "priority_id",
                    "match_score": 0.0,
                }
                results.append(priority_result)
                seen_ids.add(memory_id)
                fetched_ids.add(memory_id)
                injected = True

        if qdrant_client is not None:
            remaining_ids = [
                memory_id
                for memory_id in priority_id_order
                if memory_id not in seen_ids and memory_id not in fetched_ids
            ]
            if remaining_ids:
                try:
                    points = qdrant_client.retrieve(
                        collection_name=COLLECTION_NAME,
                        ids=remaining_ids,
                        with_payload=True,
                        with_vectors=False,
                    )
                except Exception:
                    logger.exception("Failed to fetch priority memories from qdrant")
                    points = []

                points_by_id = {
                    str(getattr(point, "id", "") or "").strip(): point for point in points if point
                }
                for memory_id in remaining_ids:
                    point = points_by_id.get(memory_id)
                    if point is None:
                        continue
                    payload = getattr(point, "payload", None) or {}
                    priority_result = {
                        "id": memory_id,
                        "memory": {
                            "id": memory_id,
                            "content": payload.get("content", ""),
                            "tags": payload.get("tags", []),
                            "tag_prefixes": payload.get("tag_prefixes", []),
                            "importance": payload.get("importance", 0.5),
                            "timestamp": payload.get("timestamp"),
                            "type": payload.get("type", "Context"),
                            "confidence": payload.get("confidence", 0.0),
                            "updated_at": payload.get("updated_at"),
                            "last_accessed": payload.get("last_accessed"),
                            "metadata": payload.get("metadata", {}),
                        },
                        "source": "qdrant",
                        "match_type": "priority_id",
                        "match_score": 0.0,
                    }
                    results.append(priority_result)
                    seen_ids.add(memory_id)
                    fetched_ids.add(memory_id)
                    injected = True

    if not priority_tags:
        return injected

    effective_tag_mode = tag_mode if tag_mode in {"any", "all"} else "any"
    effective_tag_match = tag_match if tag_match in {"exact", "prefix"} else "prefix"
    fetch_limit = max(1, min(limit, 3))
    tag_list = list(priority_tags)

    if graph is not None:
        priority_matches = graph_keyword_search(
            graph,
            "",
            fetch_limit,
            seen_ids,
            start_time=start_time,
            end_time=end_time,
            tag_filters=tag_list,
            tag_mode=effective_tag_mode,
            tag_match=effective_tag_match,
        )
        if priority_matches:
            filtered_priority = [
                record
                for record in priority_matches
                if result_passes_filters(
                    record,
                    start_time,
                    end_time,
                    tag_list,
                    effective_tag_mode,
                    effective_tag_match,
                    exclude_tags,
                )
            ]
            if filtered_priority:
                results.extend(filtered_priority)
                injected = True

    if qdrant_client is not None:
        tag_results = vector_filter_only_tag_search(
            qdrant_client,
            tag_list,
            effective_tag_mode,
            effective_tag_match,
            fetch_limit,
            seen_ids,
        )
        if tag_results:
            filtered_results = [
                record
                for record in tag_results
                if result_passes_filters(
                    record,
                    start_time,
                    end_time,
                    tag_list,
                    effective_tag_mode,
                    effective_tag_match,
                    exclude_tags,
                )
            ]
            if filtered_results:
                results.extend(filtered_results)
                injected = True

    return injected


def _guarantee_priority_results(
    results: List[Dict[str, Any]],
    context_profile: Optional[Dict[str, Any]],
    limit: int,
    priority_aliases: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    if not context_profile:
        return results[:limit]

    priority_id_order: List[str] = context_profile.get("priority_id_order") or []
    if not priority_id_order:
        return results[:limit]

    by_id: Dict[str, Dict[str, Any]] = {}
    by_replaced_id: Dict[str, Dict[str, Any]] = {}
    ordered_results: List[Dict[str, Any]] = []
    for result in results:
        memory = result.get("memory") or {}
        memory_id = str(result.get("id") or memory.get("id") or "").strip()
        if memory_id and memory_id not in by_id:
            by_id[memory_id] = result
        replaced_id = str(result.get("state_replaces") or "").strip()
        if replaced_id and replaced_id not in by_replaced_id:
            by_replaced_id[replaced_id] = result
        ordered_results.append(result)

    guaranteed: List[Dict[str, Any]] = []
    guaranteed_ids: Set[str] = set()
    for priority_id in priority_id_order:
        # A current-state replacement represents the requested priority memory,
        # but may only compete after it has passed the regular state and scope filters.
        result = (
            by_id.get(priority_id)
            or by_replaced_id.get(priority_id)
            or by_id.get((priority_aliases or {}).get(priority_id, ""))
        )
        if result is None:
            continue
        memory_id = _result_memory_id(result)
        if memory_id and memory_id not in guaranteed_ids:
            guaranteed.append(result)
            guaranteed_ids.add(memory_id)
    if len(guaranteed) >= limit:
        return guaranteed[:limit]

    selected_ids = {
        str(item.get("id") or (item.get("memory") or {}).get("id") or "").strip()
        for item in guaranteed
    }
    combined = list(guaranteed)
    for result in ordered_results:
        memory = result.get("memory") or {}
        memory_id = str(result.get("id") or memory.get("id") or "").strip()
        if memory_id and memory_id in selected_ids:
            continue
        combined.append(result)
        if len(combined) >= limit:
            break

    return combined[:limit]


def _results_have_priority(results: List[Dict[str, Any]], profile: Dict[str, Any]) -> bool:
    for result in results:
        if _result_matches_context_priority(result, profile):
            return True
    return False


def _results_have_priority_ids(results: List[Dict[str, Any]], profile: Dict[str, Any]) -> bool:
    priority_ids: Set[str] = profile.get("priority_ids") or set()
    if not priority_ids:
        return True

    seen_priority_ids: Set[str] = set()
    for result in results:
        memory = result.get("memory") or {}
        memory_id = str(result.get("id") or memory.get("id") or "").strip()
        if memory_id and memory_id in priority_ids:
            seen_priority_ids.add(memory_id)

    return priority_ids.issubset(seen_priority_ids)


_FULL_NAME_LEADING_STOPWORDS: Set[str] = {
    "About",
    "Check",
    "Explain",
    "Find",
    "Get",
    "Give",
    "List",
    "Recall",
    "Search",
    "Show",
    "Summarize",
    "Tell",
}


def _extract_query_full_names(query: str) -> List[str]:
    """Extract capitalized multi-word person-like names (e.g. 'Alex Panagis') from a query."""
    if not query:
        return []

    raw_words = query.split()
    names: List[str] = []
    current: List[str] = []

    def _flush() -> None:
        if len(current) >= 2:
            full_name = " ".join(current).lower()
            if full_name not in names:
                names.append(full_name)
        current.clear()

    for raw_word in raw_words:
        stripped = re.sub(r"^[(\[\"'“‘]+", "", raw_word)
        had_trailing_punct = bool(re.search(r"[.,;:!?)\]}'\"”’]+$", stripped))
        stripped = re.sub(r"['’]s$", "", stripped)
        clean = re.sub(r"[^A-Za-z]", "", stripped)

        is_title_word = (
            len(clean) >= 2
            and clean[0].isupper()
            and clean[1:].islower()
            and clean not in ENTITY_STOPWORDS
            and not (not current and clean in _FULL_NAME_LEADING_STOPWORDS)
        )
        if is_title_word:
            current.append(clean)
            if had_trailing_punct:
                _flush()
        else:
            _flush()

    _flush()
    return names


def _normalize_entity_filter_tags(raw_values: List[str]) -> List[str]:
    """Normalize query-time entity_filter values into entity:{category}:{slug} tags."""
    normalized: List[str] = []
    for raw in raw_values:
        value = (raw or "").strip()
        if not value:
            continue
        lowered = value.lower()
        if lowered.startswith("entity:"):
            parts = lowered.split(":", 2)
            if len(parts) == 3 and parts[1].strip() and parts[2].strip():
                slug = re.sub(r"[^a-z0-9]+", "-", parts[2].strip()).strip("-")
                if slug:
                    tag = f"entity:{parts[1].strip()}:{slug}"
                    if tag not in normalized:
                        normalized.append(tag)
        else:
            slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
            if slug:
                tag = f"entity:people:{slug}"
                if tag not in normalized:
                    normalized.append(tag)
    return normalized


def _extract_result_people_slugs(result: Dict[str, Any]) -> Set[str]:
    """Extract normalized people entity slugs from a recall result's tags and metadata."""
    memory = result.get("memory") or result
    slugs: Set[str] = set()

    tags = memory.get("tags") or []
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and tag.lower().startswith("entity:people:"):
                slug = tag.lower().split(":", 2)[-1].strip("-")
                if slug:
                    slugs.add(slug)

    metadata = memory.get("metadata")
    if isinstance(metadata, dict):
        ent_section = metadata.get("entities")
        if isinstance(ent_section, dict):
            people = ent_section.get("people") or []
            if isinstance(people, list):
                for person in people:
                    if isinstance(person, str):
                        slug = re.sub(r"[^a-z0-9]+", "-", person.lower()).strip("-")
                        if slug:
                            slugs.add(slug)

    return slugs


def _result_conflicts_with_full_names(result: Dict[str, Any], query_full_names: List[str]) -> bool:
    """Return True if result refers to a different person sharing a queried first name."""
    if not query_full_names:
        return False
    people_slugs = _extract_result_people_slugs(result)
    if not people_slugs:
        return False

    query_slugs = {name.replace(" ", "-") for name in query_full_names}
    query_firsts = {name.split()[0] for name in query_full_names}

    has_exact_full = any(
        slug in query_slugs or any(slug.startswith(f"{qs}-") for qs in query_slugs)
        for slug in people_slugs
    )
    if has_exact_full:
        return False

    return any(
        "-" in slug
        and slug.split("-")[0] in query_firsts
        and not any(slug == qs or slug.startswith(f"{qs}-") for qs in query_slugs)
        for slug in people_slugs
    )


def _apply_full_name_disambiguation(
    results: List[Dict[str, Any]], query_full_names: List[str]
) -> None:
    """Boost exact full-name entity matches and penalize partial/conflicting first-name matches."""
    if not query_full_names:
        return

    query_slugs = {name.replace(" ", "-") for name in query_full_names}
    query_firsts = {name.split()[0] for name in query_full_names}

    for result in results:
        people_slugs = _extract_result_people_slugs(result)
        if not people_slugs:
            continue

        has_exact_full = any(
            slug in query_slugs or any(slug.startswith(f"{qs}-") for qs in query_slugs)
            for slug in people_slugs
        )
        has_conflicting_full = not has_exact_full and any(
            "-" in slug
            and slug.split("-")[0] in query_firsts
            and not any(slug == qs or slug.startswith(f"{qs}-") for qs in query_slugs)
            for slug in people_slugs
        )
        has_only_bare_first = (
            not has_exact_full
            and not has_conflicting_full
            and any(slug in query_firsts for slug in people_slugs)
        )

        delta = 0.0
        if has_exact_full:
            delta = 0.15
        elif has_conflicting_full:
            delta = -0.35
        elif has_only_bare_first:
            content = str((result.get("memory") or result).get("content") or "").lower()
            if not any(full_name in content for full_name in query_full_names):
                delta = -0.15

        if delta != 0.0:
            new_score = max(0.0, float(result.get("final_score", 0.0)) + delta)
            result["final_score"] = new_score
            result["score"] = new_score
            result.setdefault("score_components", {})["entity_disambiguation"] = delta


def _extract_entities_from_results(results: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract entity names (people, places) from seed result metadata.

    Returns entity names that can be used to search for related memories.
    Entity tags are created by enrichment as: entity:{category}:{slug}
    """
    entities: Set[str] = set()

    for result in results:
        memory = result.get("memory") or result

        # Check metadata.entities (populated by enrichment)
        metadata = memory.get("metadata")
        if isinstance(metadata, dict):
            ent_section = metadata.get("entities")
            if isinstance(ent_section, dict):
                # Extract people and places - most useful for multi-hop
                for category in ("people", "places", "organizations"):
                    values = ent_section.get(category, [])
                    if isinstance(values, list):
                        for v in values:
                            if isinstance(v, str) and len(v) > 1:
                                entities.add(v.lower().strip())

        # Also check tags for entity: prefixed tags
        tags = memory.get("tags") or []
        if isinstance(tags, list):
            for tag in tags:
                if isinstance(tag, str) and tag.startswith("entity:people:"):
                    # entity:people:amanda -> amanda
                    name = tag.split(":")[-1].replace("-", " ").strip()
                    if name:
                        entities.add(name)

    # Drop bare single-token names when a multi-token name with the same first token exists
    # (e.g. "alex panagis" subsumes bare "alex").
    multi_token_firsts = {
        tokens[0] for entity in entities for tokens in [entity.split()] if len(tokens) >= 2
    }
    if multi_token_firsts:
        entities = {
            entity
            for entity in entities
            if len(entity.split()) >= 2 or entity not in multi_token_firsts
        }

    return entities


def _serialize_entity_identity_row(row: List[Any]) -> Dict[str, Any]:
    aliases = row[4] or []
    if isinstance(aliases, str):
        try:
            aliases = json.loads(aliases)
        except Exception:
            aliases = []
    return {
        "id": row[0],
        "slug": row[1],
        "category": row[2],
        "name": row[3],
        "aliases": aliases,
        "identity": row[5],
        "identity_source_count": int(row[6] or 0),
        "identity_updated_at": row[7],
    }


def _expand_entity_memories(
    seed_results: List[Dict[str, Any]],
    seen_ids: Set[str],
    vector_filter_only_tag_search: Callable[..., List[Dict[str, Any]]],
    qdrant_client: Any,
    compute_metadata_score: Callable[
        [Dict[str, Any], str, List[str], Optional[Dict[str, Any]]], tuple[float, Dict[str, float]]
    ],
    query_text: str,
    query_tokens: List[str],
    context_profile: Optional[Dict[str, Any]],
    limit_per_entity: int,
    total_limit: int,
    logger: Any,
    additional_tag_filters: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Expand results by finding memories that mention entities found in seed results.

    This enables multi-hop reasoning:
    1. Query: "What is Amanda's sister's career?"
    2. Seed result: "Amanda's sister is Rachel"
    3. Entity expansion: Find memories tagged with entity:people:rachel
    4. Returns: "Rachel works as a counselor"

    Args:
        additional_tag_filters: Extra tags to filter by (e.g., conversation:conv-26)
                               to ensure expanded memories are from same context.
    """
    if qdrant_client is None:
        return []

    entities = _extract_entities_from_results(seed_results)
    if not entities:
        return []

    query_full_names = _extract_query_full_names(query_text)
    query_full_set = set(query_full_names)
    query_full_first_tokens = {name.split()[0] for name in query_full_names}

    # Filter out ambiguous single-token first names or conflicting full names when the
    # query specifies a full name (e.g. "Alex Panagis" blocks bare "alex" and "alex beck").
    if query_full_first_tokens:
        filtered_entities: Set[str] = set()
        for entity in entities:
            tokens = entity.split()
            if not tokens:
                continue
            if len(tokens) == 1 and tokens[0] in query_full_first_tokens:
                continue
            if (
                len(tokens) >= 2
                and tokens[0] in query_full_first_tokens
                and entity not in query_full_set
                and not any(entity.startswith(f"{qfn} ") for qfn in query_full_names)
            ):
                continue
            filtered_entities.add(entity)
        entities = filtered_entities

    if not entities:
        return []

    # Prefer multi-token entities (especially those matching a queried full name) over
    # single-token entities so full-name expansion runs first.
    ordered_entities = sorted(
        entities,
        key=lambda ent: (
            0 if ent in query_full_set else (1 if len(ent.split()) >= 2 else 2),
            -len(ent.split()),
            ent,
        ),
    )

    logger.debug("Entity expansion: found entities %s", ordered_entities)

    expanded: Dict[str, Dict[str, Any]] = {}
    total_added = 0

    # Add any required tag filters (e.g., conversation tag)
    base_filters = list(additional_tag_filters) if additional_tag_filters else []

    for entity in ordered_entities[:5]:  # Limit to 5 entities
        if total_added >= total_limit:
            break

        # Search for entity tag + any additional filters.
        # Single-token people entities use exact match so "entity:people:alex" cannot
        # prefix-match "entity:people:alex-beck". Multi-token entities use prefix match
        # so "entity:people:alex-panagis" still matches role-suffixed variants.
        is_multi_token = len(entity.split()) >= 2
        entity_slug = entity.lower().replace(" ", "-")
        entity_tags = [f"entity:people:{entity_slug}"] + base_filters
        entity_tag_match = "prefix" if is_multi_token else "exact"

        try:
            entity_results = vector_filter_only_tag_search(
                qdrant_client,
                entity_tags,
                "all" if base_filters else "any",  # Must match all tags if filtering
                entity_tag_match,
                limit_per_entity,
                seen_ids,
            )
        except Exception:
            logger.exception("Entity expansion search failed for %s", entity)
            continue

        expansion_boost = 0.20 if is_multi_token else 0.15

        for result in entity_results:
            result_id = str(result.get("id") or (result.get("memory") or {}).get("id") or "")
            if not result_id or result_id in seen_ids:
                continue
            if query_full_names and _result_conflicts_with_full_names(result, query_full_names):
                continue

            # Mark as entity-expanded result
            result["match_type"] = "entity_expansion"
            result["expanded_from_entity"] = entity

            # Score the result
            final_score, components = compute_metadata_score(
                result,
                query_text or "",
                query_tokens,
                context_profile,
            )
            components["entity_expansion"] = expansion_boost
            result.setdefault("score_components", {}).update(components)
            result["final_score"] = final_score + expansion_boost
            result["score"] = result["final_score"]

            if result_id not in expanded:
                expanded[result_id] = result
                seen_ids.add(result_id)
                total_added += 1

                if total_added >= total_limit:
                    break

    expanded_list = list(expanded.values())
    expanded_list.sort(key=lambda r: -float(r.get("final_score", 0.0)))

    logger.debug(
        "Entity expansion: added %d memories from %d entities", len(expanded_list), len(entities)
    )

    return expanded_list


def _expand_related_memories(
    graph: Any,
    seed_results: List[Dict[str, Any]],
    seen_ids: Set[str],
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    compute_metadata_score: Callable[
        [Dict[str, Any], str, List[str], Optional[Dict[str, Any]]], tuple[float, Dict[str, float]]
    ],
    query_text: str,
    query_tokens: List[str],
    context_profile: Optional[Dict[str, Any]],
    start_time: Optional[str],
    end_time: Optional[str],
    tag_filters: Optional[List[str]],
    tag_mode: str,
    tag_match: str,
    per_seed_limit: int,
    expansion_limit: int,
    allowed_relations: Set[str],
    logger: Any,
    seed_score_boost: float = 0.25,
    expand_min_strength: Optional[float] = None,
    expand_min_importance: Optional[float] = None,
    exclude_tags: Optional[List[str]] = None,
    expand_respect_tags: bool = False,
) -> List[Dict[str, Any]]:
    if graph is None or not seed_results or expansion_limit <= 0:
        return []

    relation_types = (
        sorted({canonicalize_relation_type(rel) for rel in allowed_relations})
        if allowed_relations
        else []
    )
    query_relation_types = expand_relation_query_types(relation_types)
    per_seed_limit = max(1, per_seed_limit)
    expansion_limit = max(1, expansion_limit)

    expansions: Dict[str, Dict[str, Any]] = {}
    total_added = 0

    for seed_rank, seed in enumerate(seed_results):
        if total_added >= expansion_limit:
            break

        memory = seed.get("memory") or {}
        seed_id = str(seed.get("id") or memory.get("id") or memory.get("memory_id") or "").strip()
        if not seed_id:
            continue

        seed_score = float(seed.get("final_score", seed.get("score", 0.0)) or 0.0)

        try:
            where_clauses = ["m.id <> related.id"]
            if query_relation_types:
                where_clauses.append("type(r) IN $types")
            if RECALL_EXCLUDED_TYPES:
                where_clauses.append("NOT coalesce(related.type, '') IN $excluded_types")
            query = f"""
                MATCH (m:Memory {{id: $id}})-[r]-(related:Memory)
                WHERE {' AND '.join(where_clauses)}
                RETURN type(r) as relation_type,
                       coalesce(
                           r.strength,
                           r.score,
                           r.confidence,
                           r.similarity,
                           toFloat(r.count),
                           0.0
                       ) as strength,
                       r.kind as relation_kind,
                       related
                ORDER BY coalesce(r.updated_at, related.timestamp) DESC
                LIMIT $limit
            """
            params: Dict[str, Any] = {"id": seed_id, "limit": per_seed_limit}
            if query_relation_types:
                params["types"] = query_relation_types
            if RECALL_EXCLUDED_TYPES:
                params["excluded_types"] = list(RECALL_EXCLUDED_TYPES)
            records = graph.query(query, params)
        except Exception:
            logger.exception("Failed to expand relations for seed %s", seed_id)
            continue

        for row in getattr(records, "result_set", []) or []:
            if len(row) >= 4:
                relation_type, relation_strength, relation_kind, related = row[:4]
            elif len(row) >= 3:
                relation_type, relation_strength, related = row[:3]
                relation_kind = None
            else:  # pragma: no cover - defensive for malformed graph rows
                continue
            if total_added >= expansion_limit:
                break

            data = _serialize_node(related)
            related_id = str(data.get("id") or "")
            if not related_id or related_id in seen_ids:
                continue

            candidate = {"id": related_id, "memory": data}

            # Relation strength filter (applies only to expanded results)
            relation_strength_val = 0.0
            try:
                relation_strength_val = (
                    float(relation_strength) if relation_strength is not None else 0.0
                )
            except (TypeError, ValueError):  # pragma: no cover - defensive
                relation_strength_val = 0.0

            if expand_min_strength is not None and relation_strength_val < expand_min_strength:
                continue

            # Importance filter (applies only to expanded results)
            importance_val = data.get("importance")
            if expand_min_importance is not None:
                try:
                    if float(importance_val or 0.0) < expand_min_importance:
                        continue
                except (TypeError, ValueError):
                    continue
            candidate_tag_filters = tag_filters if expand_respect_tags else None
            candidate_tag_mode = tag_mode if expand_respect_tags else "any"
            candidate_tag_match = tag_match if expand_respect_tags else "exact"
            if not result_passes_filters(
                candidate,
                start_time,
                end_time,
                candidate_tag_filters,
                candidate_tag_mode,
                candidate_tag_match,
                exclude_tags,
            ):
                continue

            relation_score = relation_strength_val + max(seed_score, 0.0) * seed_score_boost
            normalized_type, normalized_props = normalize_relation_type(
                relation_type,
                {"kind": relation_kind} if relation_kind else {},
            )

            edge_info = {
                "type": normalized_type,
                "strength": relation_strength_val,
                "from": seed_id,
                "seed_rank": seed_rank,
                "seed_score": seed_score,
            }
            kind = normalized_props.get("kind")
            if kind:
                edge_info["kind"] = kind

            if related_id in expansions:
                existing = expansions[related_id]
                existing["relation_score"] = max(
                    existing.get("relation_score", 0.0), relation_score
                )
                existing.setdefault("relations", []).append(edge_info)
                existing.setdefault("related_to", []).append(edge_info)
            else:
                record: Dict[str, Any] = {
                    "id": related_id,
                    "match_type": "relation",
                    "source": "graph",
                    "memory": data,
                    "relations": [edge_info],
                    "related_to": [edge_info],
                    "relation_score": relation_score,
                    "match_score": relation_score,
                }
                expansions[related_id] = record
                seen_ids.add(related_id)
                total_added += 1

    expanded_list = list(expansions.values())

    for result in expanded_list:
        final_score, components = compute_metadata_score(
            result,
            query_text or "",
            query_tokens,
            context_profile,
        )
        components["relation"] = result.get("relation_score", 0.0)
        result.setdefault("score_components", {}).update(components)
        result["final_score"] = final_score
        result["score"] = final_score

    expanded_list.sort(key=lambda r: -float(r.get("final_score", 0.0)))
    return expanded_list


# Share a bounded pool across requests. Threads start on the first multi-query call.
_query_pool = ThreadPoolExecutor(max_workers=RECALL_QUERY_WORKERS, thread_name_prefix="recall")
_pool_available = Lock()
# A speculative scan must not take capacity from multi-query requests.
_metadata_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recall-metadata")
_metadata_slot = Lock()


@dataclass
class _QueryCandidates:
    query: str
    results: List[Dict[str, Any]]
    profile: Optional[Dict[str, Any]]
    vector_count: int
    vector_ms: float
    metadata_ms: float


def _load_in_order(
    queries: List[str], load: Callable[[str], _QueryCandidates]
) -> Iterable[_QueryCandidates]:
    """Bound queued work per request and finish all reads before unwinding Flask."""

    def run(query: str, submitted: float) -> _QueryCandidates:
        if trace is not None:
            trace.observe("worker_wait", submitted)
        return load(query)

    trace = timing.active()
    for offset in range(0, len(queries), RECALL_QUERY_WORKERS):
        batch = queries[offset : offset + RECALL_QUERY_WORKERS]
        # A slow provider must not queue unrelated requests behind its retries.
        # Reserve one whole batch or keep this request on its original serial path.
        if len(batch) == 1 or not _pool_available.acquire(blocking=False):
            if len(batch) > 1 and trace is not None:
                trace.increment("busy_batches")
            for query in batch:
                yield load(query)
            continue

        futures = []
        try:
            for query in batch:
                futures.append(
                    _query_pool.submit(copy_context().run, run, query, time.perf_counter())
                )
        finally:
            # Even a partial submission must finish before the request can unwind.
            wait(futures)
            _pool_available.release()
        for future in futures:
            yield future.result()


@timing.collect()
def handle_recall(
    get_memory_graph: Callable[[], Any],
    get_qdrant_client: Callable[[], Any],
    normalize_tag_list: Callable[[Any], List[str]],
    normalize_timestamp: Callable[[str], str],
    parse_time_expression: Callable[[Optional[str]], Tuple[Optional[str], Optional[str]]],
    extract_keywords: Callable[[str], List[str]],
    compute_metadata_score: Callable[
        [Dict[str, Any], str, List[str], Optional[Dict[str, Any]]], tuple[float, Dict[str, float]]
    ],
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    graph_keyword_search: Callable[..., List[Dict[str, Any]]],
    vector_search: Callable[..., List[Dict[str, Any]]],
    vector_filter_only_tag_search: Callable[..., List[Dict[str, Any]]],
    recall_max_limit: int,
    logger: Any,
    allowed_relations: Optional[Set[str]] = None,
    default_expand_relations: Optional[Set[str]] = None,
    relation_limit: Optional[int] = None,
    expansion_limit_default: Optional[int] = None,
    on_access: Optional[Callable[[List[str]], None]] = None,
    jit_enrich_fn: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    metadata_keyword_search: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    original_text_search: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    batch_relations: Optional[Callable[..., Any]] = None,
):
    # Bind once for both primary and priority lookups. Custom search functions
    # retain their existing signature and own their relationship loading.
    if graph_keyword_search is _graph_keyword_search and batch_relations is not None:
        graph_keyword_search = partial(graph_keyword_search, batch_relations=batch_relations)

    trace = timing.current()
    query_start = trace.cursor
    query_text = (request.args.get("query") or "").strip()
    multi_queries = _split_multi_value(
        request.args.getlist("queries") or request.args.get("queries")
    )
    sort_param = (
        (request.args.get("sort") or request.args.get("order_by") or "score").strip().lower()
    )
    if sort_param not in {"score", "time_desc", "time_asc", "updated_desc", "updated_asc"}:
        sort_param = "score"
    try:
        requested_limit = int(request.args.get("limit", 5))
    except (TypeError, ValueError):
        requested_limit = 5
    limit = max(1, min(requested_limit, recall_max_limit))

    embedding_param = request.args.get("embedding")
    time_query = request.args.get("time_query") or request.args.get("time")
    start_param = request.args.get("start")
    end_param = request.args.get("end")
    tags_param = request.args.getlist("tags") or request.args.get("tags")

    tag_mode = (request.args.get("tag_mode") or "any").strip().lower()
    if tag_mode not in {"any", "all"}:
        tag_mode = "any"

    tag_match = (request.args.get("tag_match") or "prefix").strip().lower()
    if tag_match not in {"exact", "prefix"}:
        tag_match = "prefix"

    time_start, time_end = parse_time_expression(time_query)
    start_time = time_start
    end_time = time_end

    if start_param:
        try:
            start_time = normalize_timestamp(start_param)
        except ValueError as exc:
            abort(400, description=f"Invalid start time: {exc}")
    if end_param:
        try:
            end_time = normalize_timestamp(end_param)
        except ValueError as exc:
            abort(400, description=f"Invalid end time: {exc}")

    # If caller gives a time window but no query, they usually want a chronological "dump",
    # not relevance ranking. Default to newest-first in that case unless an explicit sort was set.
    if (
        sort_param == "score"
        and not query_text
        and not multi_queries
        and not (embedding_param and str(embedding_param).strip())
        and (start_time or end_time)
    ):
        sort_param = "time_desc"

    tag_filters = normalize_tag_list(tags_param)

    # Optional query-time entity filter (issue #71): constrain recall results
    # to memories carrying specific entity tag(s) before expansion begins.
    entity_filter_input = _split_multi_value(
        request.args.getlist("entity_filter") or request.args.get("entity_filter")
    )
    entity_filter_tags = _normalize_entity_filter_tags(entity_filter_input)
    if entity_filter_tags:
        tag_filters = list(dict.fromkeys(tag_filters + entity_filter_tags))

    # Parse exclude_tags parameter
    exclude_tags_input = _split_multi_value(
        request.args.getlist("exclude_tags") or request.args.get("exclude_tags")
    )
    exclude_tags = normalize_tag_list(exclude_tags_input)

    allowed_rel_set: Set[str] = (
        {canonicalize_relation_type(rel) for rel in allowed_relations}
        if allowed_relations
        else set(FILTERABLE_RELATIONS)
    )
    default_expand_rel_set: Set[str] = (
        {canonicalize_relation_type(rel) for rel in default_expand_relations}
        if default_expand_relations
        else set(DEFAULT_EXPAND_RELATIONS)
    )
    relation_limit = relation_limit or RECALL_RELATION_LIMIT
    expansion_limit = expansion_limit_default or RECALL_EXPANSION_LIMIT

    def _parse_threshold(param_name: str) -> Optional[float]:
        raw = request.args.get(param_name)
        if raw is None:
            return None
        try:
            val = float(raw)
            if val < 0:
                return 0.0
            if val > 1:
                return 1.0
            return val
        except (TypeError, ValueError):
            return None

    expand_relations = _parse_bool_param(
        request.args.get("expand_relations")
        or request.args.get("expand_associations")
        or request.args.get("expand"),
        False,
    )
    expand_respect_tags = _parse_bool_param(
        request.args.get("expand_respect_tags"),
        bool(entity_filter_tags),
    )
    # Opt-in scope fallback (issue #130): when tag scoping plus a semantic
    # query leaves the response under the requested limit, fill the remaining
    # slots from an unscoped vector search (results flagged outside_tag_scope).
    scope_fallback = _parse_bool_param(request.args.get("scope_fallback"), False)
    # Relative-recency re-rank (issues #158/#159): "on" always re-ranks this
    # request, "auto" only when the query expresses temporal intent ("latest",
    # "current", ...), "off" never. Default comes from RECALL_RECENCY_BIAS
    # (ships "off"). Unrecognized values fall back to the env default,
    # mirroring the tag_mode/sort leniency.
    recency_bias_param = (request.args.get("recency_bias") or "").strip().lower()
    recency_bias_mode = (
        recency_bias_param if recency_bias_param in {"auto", "on", "off"} else RECALL_RECENCY_BIAS
    )
    state_mode_param = (request.args.get("state_mode") or "").strip().lower()
    if state_mode_param and state_mode_param not in {"current", "history"}:
        abort(400, description="'state_mode' must be 'current' or 'history'")

    current_only_param = request.args.get("current_only")
    if current_only_param is not None:
        current_only = _parse_bool_param(current_only_param, True)
        resolved_state_mode = "current" if current_only else "history"
    elif state_mode_param:
        resolved_state_mode = state_mode_param
        current_only = resolved_state_mode == "current"
    else:
        current_only = True
        resolved_state_mode = "current"
    state_debug = _parse_bool_param(request.args.get("state_debug"), False)

    # Entity expansion for multi-hop reasoning
    expand_entities = _parse_bool_param(
        request.args.get("expand_entities") or request.args.get("entity_expansion"),
        False,
    )

    try:
        relation_limit = max(1, min(int(request.args.get("relation_limit", relation_limit)), 200))
    except (TypeError, ValueError):
        relation_limit = max(1, relation_limit)

    try:
        expansion_limit_param = request.args.get("expansion_limit") or request.args.get(
            "relation_expansion_limit"
        )
        if expansion_limit_param is not None:
            expansion_limit = int(expansion_limit_param)
        expansion_limit = max(1, min(expansion_limit, 500))
    except (TypeError, ValueError):
        expansion_limit = max(1, expansion_limit)

    expand_min_importance = _parse_threshold("expand_min_importance")
    expand_min_strength = _parse_threshold("expand_min_strength")

    min_score_param = _parse_threshold("min_score")
    min_score = min_score_param if min_score_param is not None else (RECALL_MIN_SCORE or None)
    adaptive_floor = _parse_bool_param(request.args.get("adaptive_floor"), RECALL_ADAPTIVE_FLOOR)

    context_label = (request.args.get("context") or "").strip().lower()
    active_path = (
        request.args.get("active_path")
        or request.args.get("file_path")
        or request.args.get("focus_path")
        or ""
    )
    language_hint_param = (request.args.get("language") or request.args.get("lang") or "").strip()

    context_tags_input = _split_multi_value(
        request.args.getlist("context_tags") or request.args.get("context_tags")
    )
    context_types_input = _split_multi_value(
        request.args.getlist("context_types") or request.args.get("context_types")
    )
    priority_ids_input = _split_multi_value(
        request.args.getlist("priority_ids") or request.args.get("priority_ids")
    )

    context_tags = normalize_tag_list(context_tags_input)
    graph = get_memory_graph()
    qdrant_client = get_qdrant_client()
    state_suppressed: Dict[str, Dict[str, Any]] = {}
    state_replacements: Dict[Tuple[str, str], Dict[str, Any]] = {}
    state_priority_aliases: Dict[str, str] = {}

    def _filter_current_and_record(
        candidates: List[Dict[str, Any]], *, dedupe_replacements: bool = True
    ) -> List[Dict[str, Any]]:
        if not current_only:
            return candidates
        checked = [candidate for candidate in candidates if candidate.get("_current_state_checked")]
        unchecked = [
            candidate for candidate in candidates if not candidate.get("_current_state_checked")
        ]
        if not unchecked:
            return checked
        filtered, info = _apply_current_state_filter(
            results=unchecked,
            graph=graph,
            result_passes_filters=result_passes_filters,
            start_time=start_time,
            end_time=end_time,
            tag_filters=tag_filters,
            tag_mode=tag_mode,
            tag_match=tag_match,
            exclude_tags=exclude_tags,
            logger=logger,
            state_debug=True,
            existing_ids={_result_memory_id(candidate) for candidate in checked},
            dedupe_replacements=dedupe_replacements,
            priority_aliases=(
                state_priority_aliases
                if (expand_relations or expand_entities) and priority_ids_input
                else None
            ),
        )
        for item in info.get("suppressed", []):
            state_suppressed[str(item.get("id") or "")] = item
        for item in info.get("replacements", []):
            state_replacements[(str(item.get("replaces_id") or ""), str(item.get("id") or ""))] = (
                item
            )
        for candidate in filtered:
            candidate["_current_state_checked"] = True
        return checked + filtered

    def _parse_iso_for_sort(value: Any) -> str:
        """
        Best-effort ISO-ish sort key. We keep it as a string because timestamps are stored normalized
        (UTC ISO) by the API, and lexicographic order matches chronological order.
        """
        if not value:
            return ""
        return str(value)

    def _time_sort_key(result: Dict[str, Any]) -> tuple[str, str, str]:
        mem = result.get("memory") or {}
        ts = _parse_iso_for_sort(mem.get("timestamp"))
        upd = _parse_iso_for_sort(mem.get("updated_at"))
        la = _parse_iso_for_sort(mem.get("last_accessed"))
        # Prefer updated_at, then timestamp, then last_accessed for deterministic ordering
        primary = upd or ts or la
        secondary = ts or upd or la
        mid = str(result.get("id") or mem.get("id") or mem.get("memory_id") or "")
        return (primary, secondary, mid)

    def _load_primary(query_str: str) -> _QueryCandidates:
        """Independent reads only. Keep state replacements and ranking on the request thread."""
        language_hint = _detect_language_hint(language_hint_param, context_label, active_path)
        context_profile = _build_context_profile(
            manual_tags=context_tags,
            manual_types=context_types_input,
            manual_ids=priority_ids_input,
            language_hint=language_hint,
            context_label=context_label,
        )

        local_results: List[Dict[str, Any]] = []
        vector_matches: List[Dict[str, Any]] = []
        vector_seen: set[str] = set()
        vector_ms = 0.0

        if qdrant_client is not None:
            # Over-fetch vector candidates so the richer final scoring
            # (importance, exact-match, tags) re-ranks a wide enough pool. A
            # high-importance, exact-topic memory that is a slightly weaker
            # pure-vector match would otherwise be cut before its signal can
            # lift it. Results are trimmed to `limit` downstream, so the
            # response size is unchanged. OVERFETCH=1 restores legacy behavior.
            vector_fetch_limit = max(
                per_query_limit,
                min(per_query_limit * RECALL_VECTOR_OVERFETCH, RECALL_VECTOR_FETCH_CAP),
            )
            priority_tags = (context_profile or {}).get("priority_tags") or set()
            if (tag_filters or priority_tags) and (query_str or embedding_param):
                vector_fetch_limit = max(
                    per_query_limit,
                    min(max(vector_fetch_limit, recall_max_limit), RECALL_VECTOR_FETCH_CAP),
                )
            started = time.perf_counter()
            vector_matches = vector_search(
                qdrant_client,
                graph,
                query_str,
                embedding_param,
                vector_fetch_limit,
                vector_seen,
                tag_filters,
                tag_mode,
                tag_match,
            )
            vector_ms = (time.perf_counter() - started) * 1000
            if start_time or end_time or tag_filters or exclude_tags:
                vector_matches = [
                    res
                    for res in vector_matches
                    if result_passes_filters(
                        res, start_time, end_time, tag_filters, tag_mode, tag_match, exclude_tags
                    )
                ]
        local_results.extend(vector_matches)

        remaining_slots = max(0, per_query_limit - len(local_results))
        if remaining_slots and graph is not None:
            graph_seen = set(vector_seen)
            graph_matches = graph_keyword_search(
                graph,
                query_str,
                remaining_slots,
                graph_seen,
                start_time=start_time,
                end_time=end_time,
                tag_filters=tag_filters,
                tag_mode=tag_mode,
                tag_match=tag_match,
            )
            local_results.extend(graph_matches[:remaining_slots])

        return _QueryCandidates(
            query_str, local_results, context_profile, len(vector_matches), vector_ms, 0.0
        )

    @timing.measure("candidate")
    def _load_candidates(query_str: str) -> _QueryCandidates:
        if (
            graph is None
            or metadata_keyword_search is None
            or not query_str
            or not RECALL_METADATA_SEARCH_ENABLED
        ):
            return _load_primary(query_str)

        metadata_slots = max(1, min(per_query_limit, 10))

        def scan() -> Tuple[List[Any], float]:
            trace.observe("prefetch_wait", submitted)
            started = time.perf_counter()
            rows = _metadata_rows(
                graph,
                query_str,
                metadata_slots,
                start_time,
                end_time,
                tag_filters,
                tag_mode,
                tag_match,
                prefetch=True,
            )
            return rows, (time.perf_counter() - started) * 1000

        # Only the built-in graph scan is independent. Wait for vector IDs
        # before scoring upgrades, limiting the results or loading relations.
        # Multi-query requests already use the worker pool, never nest jobs.
        prepared = {}
        if (
            len(queries_to_run) == 1
            and RECALL_QUERY_WORKERS > 1
            and qdrant_client is not None
            and not embedding_param
            and query_str != "*"
            and metadata_keyword_search is _metadata_keyword_search
            and _metadata_slot.acquire(blocking=False)
        ):
            try:
                submitted = time.perf_counter()
                future = _metadata_pool.submit(copy_context().run, scan)
                try:
                    candidates = _load_primary(query_str)
                finally:
                    wait([future])
                prepared["prefetched_rows"], candidates.metadata_ms = future.result()
            finally:
                _metadata_slot.release()
        else:
            candidates = _load_primary(query_str)

        local_results = candidates.results
        metadata_upgrade_ids = {
            memory_id
            for memory_id in (_result_memory_id(result) for result in local_results)
            if memory_id
        }
        started = time.perf_counter()
        metadata_matches = metadata_keyword_search(
            graph,
            query_str,
            metadata_slots,
            set(metadata_upgrade_ids),
            start_time=start_time,
            end_time=end_time,
            tag_filters=tag_filters,
            tag_mode=tag_mode,
            tag_match=tag_match,
            exclude_tags=exclude_tags,
            include_seen_ids=metadata_upgrade_ids,
            **prepared,
        )
        candidates.metadata_ms += (time.perf_counter() - started) * 1000
        local_results.extend(metadata_matches)

        return candidates

    def _rank_query(candidates: _QueryCandidates) -> Tuple[List[Dict[str, Any]], bool]:
        query_str = candidates.query
        local_results = candidates.results
        context_profile = candidates.profile
        local_seen: set[str] = set()

        if graph is not None and original_text_search is not None and query_str:
            # Run independently of the vector pool: the desired fact may occur
            # only in the preserved original and therefore lack vector evidence.
            existing_ids = {
                memory_id
                for memory_id in (_result_memory_id(result) for result in local_results)
                if memory_id
            }

            def filter_original_state(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                # Preserve multiple hits that resolve to one replacement until
                # the original channel has compared their lexical evidence.
                return _filter_current_and_record(candidates, dedupe_replacements=False)

            with timing.measure("original_text"):
                original_matches = original_text_search(
                    graph,
                    query_str,
                    per_query_limit,
                    set(existing_ids),
                    start_time=start_time,
                    end_time=end_time,
                    tag_filters=tag_filters,
                    tag_mode=tag_mode,
                    tag_match=tag_match,
                    exclude_tags=exclude_tags,
                    include_seen_ids=existing_ids,
                    candidate_filter=filter_original_state,
                )
            local_results.extend(original_matches)

        local_seen.update(
            str(result.get("id") or (result.get("memory") or {}).get("id") or "")
            for result in local_results
            if result.get("id") or (result.get("memory") or {}).get("id")
        )

        tags_only_request = (
            not query_str
            and not (embedding_param and embedding_param.strip())
            and bool(tag_filters)
        )
        if tags_only_request and qdrant_client is not None and len(local_results) < per_query_limit:
            tag_only_results = vector_filter_only_tag_search(
                qdrant_client,
                tag_filters,
                tag_mode,
                tag_match,
                per_query_limit - len(local_results),
                local_seen,
            )
            local_results.extend(tag_only_results)

        query_tokens = extract_keywords(query_str.lower()) if query_str else []

        def _rank_local_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            scoring_start = time.perf_counter()
            for result in results:
                final_score, components = compute_metadata_score(
                    result,
                    query_str or "",
                    query_tokens,
                    context_profile,
                )
                score_components = result.setdefault("score_components", {})
                score_components.update(components)
                result["final_score"] = final_score
                if "original_score" not in result:
                    result["original_score"] = result.get("score", 0.0)
                result["score"] = final_score

            trace.observe("score", scoring_start)
            ranked = [
                res
                for res in results
                if result_passes_filters(
                    res, start_time, end_time, tag_filters, tag_mode, tag_match, exclude_tags
                )
            ]

            if min_score is not None and min_score > 0:
                ranked = [res for res in ranked if float(res.get("final_score", 0.0)) >= min_score]

            # Filter the whole combined candidate pool before deduplication and
            # per-query trimming: stale vector hits must not crowd out current
            # original-text candidates.
            # Resolve all sources before deduplication. A checked original-text
            # replacement may share an ID with a stronger vector replacement;
            # suppressing the latter here would prevent score-based selection.
            ranked = _filter_current_and_record(ranked, dedupe_replacements=False)
            ranked, _local_dedup_removed = _dedupe_results(ranked)

            if sort_param == "score":
                ranked.sort(key=_score_sort_key)
            elif sort_param in {"time_desc", "time_asc"}:
                ranked.sort(key=_time_sort_key, reverse=(sort_param == "time_desc"))
            elif sort_param in {"updated_desc", "updated_asc"}:
                # Same key, but favor updated_at (already primary) and keep the name explicit for callers
                ranked.sort(key=_time_sort_key, reverse=(sort_param == "updated_desc"))

            return ranked

        local_results = _rank_local_results(local_results)

        context_injected = False
        if context_profile:
            returnable_results = _guarantee_priority_results(
                local_results,
                context_profile,
                per_query_limit,
                priority_aliases=state_priority_aliases,
            )
            priority_ids_missing = not _results_have_priority_ids(
                returnable_results, context_profile
            )
            needs_context_injection = not _results_have_priority(
                returnable_results, context_profile
            )
            if priority_ids_missing or needs_context_injection:
                injection_seen = {
                    memory_id
                    for memory_id in (_result_memory_id(result) for result in returnable_results)
                    if memory_id
                }
                context_injected = _inject_priority_memories(
                    local_results,
                    graph,
                    qdrant_client,
                    graph_keyword_search,
                    vector_filter_only_tag_search,
                    context_profile,
                    injection_seen,
                    result_passes_filters,
                    start_time,
                    end_time,
                    tag_mode,
                    tag_match,
                    per_query_limit,
                    logger,
                    exclude_tags,
                )
                if context_injected:
                    local_results = _rank_local_results(local_results)

        local_results = _guarantee_priority_results(
            local_results, context_profile, per_query_limit, priority_aliases=state_priority_aliases
        )

        # Track originating query for debugging/clients
        for res in local_results:
            res["_query"] = query_str

        return local_results, context_injected

    # Auto-decompose: extract entities from query and generate supplementary queries
    auto_decompose = _parse_bool_param(request.args.get("auto_decompose"), False)
    decomposed_queries: List[str] = []

    if auto_decompose and query_text and not multi_queries:
        entities = _extract_query_entities(query_text)
        topics = _extract_topic_keywords(query_text, exclude_entities=entities)

        # Generate entity+topic focused queries for multi-hop reasoning
        # Strategy: Search both entity+specific_topic AND entity+broad_topic
        # E.g., for "Would Caroline pursue writing?" with entities=["Caroline"], topics=["writing", "career"]
        # Generate: ["Caroline", "Caroline career", "Caroline interests", "Caroline writing"]
        for entity in entities[:2]:  # Limit to 2 entities
            # First: entity alone with implicit career/interests context
            decomposed_queries.append(entity)

            # Second: entity + each topic for specific focus
            for topic in topics[:3]:
                decomposed_queries.append(f"{entity} {topic}")

            # Third: entity + broad related terms to catch alternative answers
            # E.g., "Caroline career writing" might not find "counseling" but "Caroline interests" might
            if "career" in topics or "job" in topics or "work" in topics:
                decomposed_queries.append(f"{entity} interests goals plans")

        # Also add topic-only queries for broader coverage
        if topics and not entities:
            for topic in topics[:3]:
                decomposed_queries.append(topic)

    is_multi = bool(multi_queries) or bool(decomposed_queries)
    queries_to_run: List[str] = [q for q in multi_queries if q]

    # Add decomposed queries if auto_decompose is enabled
    if decomposed_queries:
        # Original query first, then decomposed variations
        queries_to_run = [query_text] + decomposed_queries
    elif not queries_to_run and query_text:
        queries_to_run = [query_text]
    if not queries_to_run:
        queries_to_run = [query_text] if query_text else [""]

    per_query_limit = limit
    try:
        per_query_limit = max(
            1, min(int(request.args.get("per_query_limit", per_query_limit)), recall_max_limit)
        )
    except (TypeError, ValueError):
        per_query_limit = limit

    aggregated_results: List[Dict[str, Any]] = []
    any_context_profile: Optional[Dict[str, Any]] = None
    any_context_injected = False
    total_vector_matches = 0

    max_vector_ms = max_metadata_ms = 0.0
    trace.checkpoint("setup")
    for candidates in _load_in_order(queries_to_run, _load_candidates):
        trace.checkpoint("load")
        single_results, injected = _rank_query(candidates)
        aggregated_results.extend(single_results)
        total_vector_matches += candidates.vector_count
        max_vector_ms = max(max_vector_ms, candidates.vector_ms)
        max_metadata_ms = max(max_metadata_ms, candidates.metadata_ms)
        if any_context_profile is None:
            any_context_profile = candidates.profile
        any_context_injected = any_context_injected or injected
        trace.checkpoint("rank")

    deduped_results, dedup_removed = _dedupe_results(aggregated_results)
    if sort_param == "score":
        deduped_results.sort(key=_score_sort_key)
    elif sort_param in {"time_desc", "time_asc"}:
        deduped_results.sort(key=_time_sort_key, reverse=(sort_param == "time_desc"))
    elif sort_param in {"updated_desc", "updated_asc"}:
        deduped_results.sort(key=_time_sort_key, reverse=(sort_param == "updated_desc"))
    deduped_results = _guarantee_priority_results(
        deduped_results, any_context_profile, limit, priority_aliases=state_priority_aliases
    )

    trace.checkpoint("merge")
    # Graph expansion feature (from upstream branch)
    seed_results = list(deduped_results)
    expansion_results: List[Dict[str, Any]] = []
    entity_expansion_results: List[Dict[str, Any]] = []
    results = deduped_results

    # Track seen IDs for both expansion types
    seen_ids = {
        str(r.get("id") or (r.get("memory") or {}).get("id") or "")
        for r in seed_results
        if r.get("id") or (r.get("memory") or {}).get("id")
    }
    query_tokens = extract_keywords(query_text.lower()) if query_text else []

    if expand_relations and graph is not None:
        expansion_results = _expand_related_memories(
            graph=graph,
            seed_results=seed_results,
            seen_ids=seen_ids,
            result_passes_filters=result_passes_filters,
            compute_metadata_score=compute_metadata_score,
            query_text=query_text,
            query_tokens=query_tokens,
            context_profile=any_context_profile,
            start_time=start_time,
            end_time=end_time,
            tag_filters=tag_filters,
            tag_mode=tag_mode,
            tag_match=tag_match,
            per_seed_limit=relation_limit,
            expansion_limit=expansion_limit,
            allowed_relations=default_expand_rel_set,
            logger=logger,
            expand_min_strength=expand_min_strength,
            expand_min_importance=expand_min_importance,
            exclude_tags=exclude_tags,
            expand_respect_tags=expand_respect_tags,
        )
        results = seed_results + expansion_results

    # Entity-based expansion for multi-hop reasoning
    if expand_entities and qdrant_client is not None:
        entity_expansion_results = _expand_entity_memories(
            seed_results=seed_results + expansion_results,  # Include relation-expanded results too
            seen_ids=seen_ids,
            vector_filter_only_tag_search=vector_filter_only_tag_search,
            qdrant_client=qdrant_client,
            compute_metadata_score=compute_metadata_score,
            query_text=query_text,
            query_tokens=query_tokens,
            context_profile=any_context_profile,
            limit_per_entity=5,
            total_limit=expansion_limit,
            logger=logger,
            additional_tag_filters=tag_filters if expand_respect_tags else None,
        )
        entity_tag_filters = tag_filters if expand_respect_tags else None
        entity_tag_mode = tag_mode if expand_respect_tags else "any"
        entity_tag_match = tag_match if expand_respect_tags else "exact"
        entity_expansion_results = [
            r
            for r in entity_expansion_results
            if result_passes_filters(
                r,
                start_time,
                end_time,
                entity_tag_filters,
                entity_tag_mode,
                entity_tag_match,
                exclude_tags,
            )
        ]
        results = seed_results + expansion_results + entity_expansion_results

    trace.checkpoint("expand")
    state_filter_info: Optional[Dict[str, Any]] = None
    if current_only:
        results = _filter_current_and_record(results)
        state_filter_info = {
            "current_only": True,
            "suppressed_count": len(state_suppressed),
            "replacement_count": len(state_replacements),
        }
        if state_debug:
            state_filter_info["suppressed"] = list(state_suppressed.values())
            state_filter_info["replacements"] = list(state_replacements.values())

    # Relative-recency re-rank (issues #158/#159): when active, min-max
    # normalize candidate timestamps across the CURRENT candidate set and add
    # SEARCH_WEIGHT_TEMPORAL * relative_recency to each final score, so the
    # newest version of a conflicting fact can outrank an older-but-heavier
    # one. Runs after dedup/expansion/state filtering and before the adaptive
    # floor; only meaningful for score ordering (time sorts are already
    # chronological). Single-candidate or all-same-timestamp sets contribute
    # nothing (no div-by-zero); unparseable timestamps contribute 0.
    if recency_bias_mode == "on":
        recency_bias_active = True
    elif recency_bias_mode == "auto":
        recency_bias_active = any(query_has_temporal_intent(q) for q in queries_to_run)
    else:
        recency_bias_active = False
    recency_bias_active = recency_bias_active and sort_param == "score" and bool(results)

    if recency_bias_active:
        epochs: List[Optional[float]] = []
        for res in results:
            epochs.append(_timestamp_epoch_or_none((res.get("memory") or {}).get("timestamp")))
        valid_epochs = [epoch for epoch in epochs if epoch is not None]
        spread = (max(valid_epochs) - min(valid_epochs)) if valid_epochs else 0.0
        if spread > 0 and SEARCH_WEIGHT_TEMPORAL > 0:
            oldest = min(valid_epochs)
            for res, epoch in zip(results, epochs):
                if epoch is None:
                    continue
                relative_recency = (epoch - oldest) / spread
                res["final_score"] = (
                    float(res.get("final_score", 0.0)) + SEARCH_WEIGHT_TEMPORAL * relative_recency
                )
                res["score"] = res["final_score"]
                components = res.setdefault("score_components", {})
                components["temporal"] = relative_recency
            results.sort(key=_score_sort_key)

    # Full-name entity disambiguation (issue #71): when the query names a specific
    # full person (e.g. "Alex Panagis"), boost exact full-name entity matches and
    # penalize partial/conflicting first-name matches (e.g. "Alex Beck" / bare "Alex").
    query_full_names = _extract_query_full_names(query_text) if query_text else []
    if query_full_names and sort_param == "score" and results:
        _apply_full_name_disambiguation(results, query_full_names)
        results.sort(key=_score_sort_key)

    pre_filter_count = len(results)

    # Apply adaptive score floor: detect a pronounced dropoff without discarding most results.
    score_floor_applied = None
    if sort_param == "score" and adaptive_floor and len(results) > 3:
        scores = sorted([float(r.get("final_score", 0.0)) for r in results], reverse=True)
        # Find the largest gap between consecutive scores in the top half
        max_gap = 0.0
        gap_idx = -1
        halfway = max(3, len(scores) // 2)
        for i in range(1, halfway):
            gap = scores[i - 1] - scores[i]
            if gap > max_gap:
                max_gap = gap
                gap_idx = i
        # Only cut on a large dropoff (>25% of top score), and only if at least half survive.
        if max_gap > 0.25 * scores[0] and gap_idx > 0:
            candidate_floor = scores[gap_idx]
            filtered_results = [
                r for r in results if float(r.get("final_score", 0.0)) >= candidate_floor
            ]
            minimum_retained = (len(results) + 1) // 2
            if len(filtered_results) >= minimum_retained:
                score_floor_applied = candidate_floor
                results = filtered_results

    # Apply explicit min_score on final assembled results (catches expansions)
    if min_score is not None and min_score > 0:
        results = [r for r in results if float(r.get("final_score", 0.0)) >= min_score]

    # Capture score-filter accounting before scope-fallback fills are appended
    # so `score_filter.filtered_count` keeps describing the score filters only.
    score_filtered_count = pre_filter_count - len(results)

    # Expansion produces additional candidates, not additional response slots.
    # Re-rank the combined pool with the caller's sort before applying the
    # existing priority guarantee, so strong expanded evidence can compete with
    # seed results instead of being silently starved by a full seed pool.
    if expand_relations or expand_entities:
        if sort_param == "score":
            results.sort(key=_score_sort_key)
        elif sort_param in {"time_desc", "time_asc", "updated_desc", "updated_asc"}:
            results.sort(key=_time_sort_key, reverse=sort_param.endswith("desc"))
        results = _guarantee_priority_results(
            results, any_context_profile, limit, priority_aliases=state_priority_aliases
        )

    # fallback_query/has_semantic_query serve both the scope-fallback fill
    # search below and the tag_scope diagnostics in the response assembly.
    fallback_query = query_text or next((q for q in queries_to_run if q), "")
    has_semantic_query = bool(fallback_query) or bool(
        embedding_param and str(embedding_param).strip()
    )

    # Scope fallback (opt-in, issue #130): the tag gate is working as intended
    # but can leave a scoped pool with too few topical results. When requested,
    # top up the response from an unscoped vector search. Fills never displace
    # scoped results — they are appended after them — and each one is flagged
    # with outside_tag_scope; see _apply_scope_fallback for the filter-parity
    # rules (time, exclude_tags, min_score, and current-state filtering all
    # still apply — only the tags scope is lifted).
    scope_fallback_active = False
    if (
        scope_fallback
        and tag_filters
        and has_semantic_query
        and qdrant_client is not None
        and len(results) < limit
    ):
        scope_fallback_active = True
        results = results + _apply_scope_fallback(
            results=results,
            limit=limit,
            fallback_query=fallback_query,
            query_text=query_text,
            query_tokens=query_tokens,
            embedding_param=embedding_param,
            graph=graph,
            qdrant_client=qdrant_client,
            vector_search=vector_search,
            result_passes_filters=result_passes_filters,
            compute_metadata_score=compute_metadata_score,
            extract_keywords=extract_keywords,
            context_profile=any_context_profile,
            start_time=start_time,
            end_time=end_time,
            tag_filters=tag_filters,
            tag_mode=tag_mode,
            tag_match=tag_match,
            exclude_tags=exclude_tags,
            min_score=min_score,
            current_only=current_only,
            recall_max_limit=recall_max_limit,
            logger=logger,
        )

    trace.checkpoint("select")
    # Hydrate vector relations after trimming/selection so over-fetched candidates
    # do not fan out into graph relation queries before most of them are dropped.
    _hydrate_vector_relations(graph, results, logger, batch_relations)

    inline_scope_enabled = expand_respect_tags and bool(tag_filters or exclude_tags)
    if current_only or inline_scope_enabled:
        _filter_inline_relation_state(
            results,
            graph,
            logger,
            current_only=current_only,
            result_passes_filters=result_passes_filters if inline_scope_enabled else None,
            tag_filters=tag_filters if inline_scope_enabled else None,
            tag_mode=tag_mode,
            tag_match=tag_match,
            exclude_tags=exclude_tags if inline_scope_enabled else None,
        )

    trace.checkpoint("relations")
    # Hydrate after scope-fallback fills so appended results get summaries too
    processed = _hydrate_missing_summaries_from_graph(
        results, graph, logger, jit_enrich_fn is not None
    )
    trace.checkpoint("summaries")

    # JIT-enrich unenriched memories inline (cheap: entities + summary ~50ms each)
    jit_enriched_count = 0
    if jit_enrich_fn is not None:
        for result in results:
            mem = result.get("memory") or {}
            mem_id = mem.get("id") or result.get("id") or mem.get("memory_id") or mem.get("uuid")
            if not mem.get("enriched") and mem_id and mem.get("content"):
                if str(mem_id) in processed:
                    trace.increment("enrichment_skipped")
                    continue
                # Preserve the last-moment check for writes and failed batch reads.
                updated = jit_enrich_fn(str(mem_id), mem)
                if updated:
                    result["memory"] = updated
                    result["jit_enriched"] = True
                    jit_enriched_count += 1

    trace.checkpoint("enrich")
    # Entity identity injection: look up Entity nodes for entities in query/results
    entity_identities: List[Dict[str, Any]] = []
    if graph is not None and (query_text or results):
        try:
            query_entities = _extract_query_entities(query_text) if query_text else []
            result_entity_slugs: Set[str] = set()
            for res in results[:10]:
                mem = res.get("memory") or res
                for tag in mem.get("tags") or []:
                    if isinstance(tag, str) and tag.startswith("entity:"):
                        parts = tag.split(":")
                        if len(parts) >= 3:
                            result_entity_slugs.add(parts[2])
            all_entity_slugs: Set[str] = set()
            for ent_name in query_entities:
                all_entity_slugs.add(ent_name.lower().replace(" ", "-"))
            all_entity_slugs.update(result_entity_slugs)

            slug_list = list(all_entity_slugs)[:10]
            try:
                ent_result = graph.query(
                    """
                    MATCH (e:Entity)
                    WHERE e.merged_into IS NULL
                      AND e.identity IS NOT NULL
                      AND (e.slug IN $slugs OR any(a IN e.aliases WHERE a IN $slugs))
                    RETURN e.id, e.slug, e.category, e.name, e.aliases,
                           e.identity, e.identity_source_count,
                           e.identity_updated_at
                    """,
                    {"slugs": slug_list},
                )
                for row in getattr(ent_result, "result_set", []) or []:
                    entity_identities.append(_serialize_entity_identity_row(row))
            except Exception:
                logger.debug("Entity identity batch lookup failed for slugs %s", slug_list)
        except Exception:
            logger.debug("Entity identity injection failed")

    trace.checkpoint("identity")
    for result in results:
        result.pop("_current_state_checked", None)

    response = {
        "status": "success",
        "query": query_text,
        "results": results,
        "score_weights": {**active_score_weights(), "temporal": SEARCH_WEIGHT_TEMPORAL},
        "count": len(results),
        "dedup_removed": dedup_removed,
        "sort": sort_param,
        "state_mode": resolved_state_mode,
        "vector_search": {
            "enabled": qdrant_client is not None,
            "matched": bool(total_vector_matches),
        },
    }

    def _returned_expansion_count(candidates: List[Dict[str, Any]]) -> int:
        candidate_ids = {_result_memory_id(candidate) for candidate in candidates} - {""}
        return sum(
            1
            for result in results
            if not result.get("outside_tag_scope")
            and str(result.get("state_replaces") or _result_memory_id(result)) in candidate_ids
        )

    if expand_relations:
        response["expansion"] = {
            "enabled": True,
            "seed_count": len(seed_results),
            # Existing clients describe expanded_count as returned evidence.
            # Keep the pre-filter pool visible separately for diagnostics.
            "expanded_count": _returned_expansion_count(expansion_results),
            "candidate_count": len(expansion_results),
            "relation_limit": relation_limit,
            "expansion_limit": expansion_limit,
            "respect_tags": expand_respect_tags,
        }
    if expand_entities:
        response["entity_expansion"] = {
            "enabled": True,
            "expanded_count": _returned_expansion_count(entity_expansion_results),
            "candidate_count": len(entity_expansion_results),
            "entities_found": list(
                _extract_entities_from_results(seed_results + expansion_results)
            )[:10],
        }
    if is_multi:
        response["queries"] = queries_to_run
    if query_text and not is_multi:
        response["keywords"] = extract_keywords(query_text.lower()) if query_text else []
    if start_time or end_time:
        response["time_window"] = {"start": start_time, "end": end_time}
    if tag_filters:
        response["tags"] = tag_filters
        # Scope diagnostics (issue #130): make it visible that the candidate
        # pool was constrained by the tag gate. pool_size_hint is the
        # post-tag-filter, pre-limit vector candidate count (null when no
        # semantic query ran against the vector store — e.g. tag-only
        # recall — because no comparable pool count exists cheaply there).
        response["tag_scope"] = {
            "filtered": True,
            "pool_size_hint": (
                total_vector_matches if (qdrant_client is not None and has_semantic_query) else None
            ),
            "gated_low_evidence": sum(
                1 for res in results if (res.get("score_components") or {}).get("relevance_gated")
            ),
        }
    if scope_fallback_active:
        response["scope_fallback"] = True
    if recency_bias_active:
        # Echoed whenever the mode activated for this request ("on", or
        # "auto" with temporal intent, on a score-sorted non-empty result
        # set) — even when the re-rank was a no-op (zero timestamp spread
        # or zero SEARCH_WEIGHT_TEMPORAL). "auto" without temporal intent
        # stays silent. Per-result "temporal" score components only appear
        # when scores actually changed.
        response["recency_bias"] = "on"
    if exclude_tags:
        response["exclude_tags"] = exclude_tags
    if entity_filter_tags:
        response["entity_filter"] = entity_filter_tags
    if state_filter_info is not None:
        response["state_filter"] = state_filter_info
    response["tag_mode"] = tag_mode
    response["tag_match"] = tag_match
    if jit_enriched_count:
        response["jit_enriched_count"] = jit_enriched_count
    if min_score or score_floor_applied:
        response["score_filter"] = {
            "min_score": min_score,
            "adaptive_floor": score_floor_applied,
            "filtered_count": score_filtered_count,
        }
    response["query_time_ms"] = round((trace.checkpoint("response") - query_start) * 1000, 2)
    if entity_identities:
        response["entities"] = entity_identities
    if any_context_profile:
        response["context_priority"] = {
            "language": any_context_profile.get("language"),
            "context": any_context_profile.get("context_label"),
            "priority_tags": sorted(any_context_profile.get("priority_tags") or [])[:10],
            "priority_types": sorted(any_context_profile.get("priority_types") or []),
            "injected": any_context_injected,
        }

    logger.info(
        "recall_complete",
        extra={
            "results": len(deduped_results),
            "latency_ms": response["query_time_ms"],
            **trace.fields(),
            "jit_count": jit_enriched_count,
            "query_count": len(queries_to_run),
            "max_vector_ms": round(max(max_vector_ms, trace.work["fallback_vector_max_ms"]), 2),
            "max_metadata_ms": round(max_metadata_ms, 2),
            "vector_enabled": qdrant_client is not None,
            "vector_matches": total_vector_matches,
            "has_time_filter": bool(start_time or end_time),
            "has_tag_filter": bool(tag_filters),
            "has_exclude_filter": bool(exclude_tags),
            "limit": limit,
            "dedup_removed": dedup_removed,
            "is_multi": is_multi,
            "context_language": (
                (any_context_profile or {}).get("language") if any_context_profile else None
            ),
        },
    )
    recall_preview = query_text or " | ".join(q for q in queries_to_run if q)
    emit_event(
        "memory.recall",
        {
            "query": preview_text(recall_preview, 50) if recall_preview else "(no query)",
            "limit": limit,
            "result_count": len(results),
            "result_ids": [i for i in map(_result_memory_id, results) if i][:RECALL_EVENT_ID_CAP],
            "elapsed_ms": int(response["query_time_ms"]),
            "tags": tag_filters[:3] if tag_filters else [],
        },
        utc_now,
    )

    # Update last_accessed for direct matches (not expanded related memories)
    if on_access and seed_results:
        if expand_relations or expand_entities:
            seed_ids = {_result_memory_id(seed) for seed in seed_results} - {""}
            accessed_ids = [
                _result_memory_id(result)
                for result in results
                if _result_memory_id(result)
                and (
                    _result_memory_id(result) in seed_ids
                    or str(result.get("state_replaces") or "") in seed_ids
                )
            ]
        else:
            accessed_ids = [
                _result_memory_id(seed) for seed in seed_results if _result_memory_id(seed)
            ]
        if accessed_ids:
            on_access(accessed_ids)

    return jsonify(response)


def create_recall_blueprint(
    get_memory_graph: Callable[[], Any],
    get_qdrant_client: Callable[[], Any],
    normalize_tag_list: Callable[[Any], List[str]],
    normalize_timestamp: Callable[[str], str],
    parse_time_expression: Callable[[Optional[str]], Tuple[Optional[str], Optional[str]]],
    extract_keywords: Callable[[str], List[str]],
    compute_metadata_score: Callable[
        [Dict[str, Any], str, List[str], Optional[Dict[str, Any]]], tuple[float, Dict[str, float]]
    ],
    result_passes_filters: Callable[
        [
            Dict[str, Any],
            Optional[str],
            Optional[str],
            Optional[List[str]],
            str,
            str,
            Optional[List[str]],
        ],
        bool,
    ],
    graph_keyword_search: Callable[..., List[Dict[str, Any]]],
    vector_search: Callable[..., List[Dict[str, Any]]],
    vector_filter_only_tag_search: Callable[..., List[Dict[str, Any]]],
    recall_max_limit: int,
    logger: Any,
    filterable_relations: Iterable[str] | None = None,
    default_expand_relations: Iterable[str] | None = None,
    relation_limit: int = 5,
    serialize_node: Callable[[Any], Dict[str, Any]] | None = None,
    summarize_relation_node: Callable[[Dict[str, Any]], Dict[str, Any]] | None = None,
    on_access: Optional[Callable[[List[str]], None]] = None,
    jit_enrich_fn: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    metadata_keyword_search: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    original_text_search: Optional[Callable[..., List[Dict[str, Any]]]] = None,
) -> Blueprint:
    bp = Blueprint("recall", __name__)

    def hydrate_batch(graph: Any, ids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        # Inline edges use the configured limit, independent of expansion options.
        return fetch_relations_batch(
            graph, ids, relation_limit, serialize_node, summarize_relation_node
        )

    @bp.route("/recall", methods=["GET"])
    def recall_memories() -> Any:
        return handle_recall(
            get_memory_graph,
            get_qdrant_client,
            normalize_tag_list,
            normalize_timestamp,
            parse_time_expression,
            extract_keywords,
            compute_metadata_score,
            result_passes_filters,
            graph_keyword_search,
            vector_search,
            vector_filter_only_tag_search,
            recall_max_limit,
            logger,
            allowed_relations=(
                filterable_relations if filterable_relations else set(FILTERABLE_RELATIONS)
            ),
            default_expand_relations=(
                default_expand_relations
                if default_expand_relations
                else set(DEFAULT_EXPAND_RELATIONS)
            ),
            relation_limit=relation_limit,
            expansion_limit_default=RECALL_EXPANSION_LIMIT,
            on_access=on_access,
            jit_enrich_fn=jit_enrich_fn,
            metadata_keyword_search=metadata_keyword_search,
            original_text_search=original_text_search,
            batch_relations=hydrate_batch if serialize_node and summarize_relation_node else None,
        )

    @bp.route("/startup-recall", methods=["GET"])
    def startup_recall() -> Any:
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        try:
            lesson_query = """
                MATCH (m:Memory)
                WHERE 'critical' IN m.tags OR 'lesson' IN m.tags OR 'ai-assistant' IN m.tags
                RETURN m.id as id, m.content as content, m.tags as tags,
                       m.importance as importance, m.type as type, m.metadata as metadata
                ORDER BY m.importance DESC
                LIMIT 10
            """

            lesson_results = graph.query(lesson_query)
            lessons = []
            if getattr(lesson_results, "result_set", None):
                for row in lesson_results.result_set:
                    lessons.append(
                        {
                            "id": row[0],
                            "content": row[1],
                            "tags": row[2] if row[2] else [],
                            "importance": row[3] if row[3] else 0.5,
                            "type": row[4] if row[4] else "Context",
                            "metadata": json.loads(row[5]) if row[5] else {},
                        }
                    )

            system_query = """
                MATCH (m:Memory)
                WHERE 'system' IN m.tags OR 'memory-recall' IN m.tags
                RETURN m.id as id, m.content as content, m.tags as tags
                LIMIT 5
            """

            system_results = graph.query(system_query)
            system_rules = []
            if getattr(system_results, "result_set", None):
                for row in system_results.result_set:
                    system_rules.append(
                        {"id": row[0], "content": row[1], "tags": row[2] if row[2] else []}
                    )

            response = {
                "status": "success",
                "critical_lessons": lessons,
                "system_rules": system_rules,
                "lesson_count": len(lessons),
                "has_critical": any(lesson.get("importance", 0) >= 0.9 for lesson in lessons),
                "summary": f"Recalled {len(lessons)} lesson(s) and {len(system_rules)} system rule(s)",
            }
            return jsonify(response), 200
        except Exception as e:
            logger.error(f"Startup recall failed: {e}")
            return jsonify({"error": "Startup recall failed", "details": str(e)}), 500

    @bp.route("/analyze", methods=["GET"])
    def analyze_memories() -> Any:
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")
        analytics = {
            "memory_types": {},
            "patterns": [],
            "preferences": [],
            "temporal_insights": {},
            "entity_frequency": {},
            "confidence_distribution": {},
        }
        try:
            type_result = graph.query("""
                MATCH (m:Memory)
                WHERE m.type IS NOT NULL
                RETURN m.type, COUNT(m) as count, AVG(m.confidence) as avg_confidence
                ORDER BY count DESC
                """)
            for mem_type, count, avg_conf in getattr(type_result, "result_set", []) or []:
                analytics["memory_types"][mem_type] = {
                    "count": count,
                    "average_confidence": round(avg_conf, 3) if avg_conf else 0,
                }

            pattern_result = graph.query("""
                MATCH (p:Pattern)
                WHERE p.confidence > 0.6
                RETURN p.type, p.content, p.confidence, p.observations
                ORDER BY p.confidence DESC
                LIMIT 10
                """)
            for p_type, content, confidence, observations in (
                getattr(pattern_result, "result_set", []) or []
            ):
                analytics["patterns"].append(
                    {
                        "type": p_type,
                        "description": content,
                        "confidence": round(confidence, 3) if confidence else 0,
                        "observations": observations or 0,
                    }
                )

            pref_result = graph.query("""
                MATCH (m1:Memory)-[r:PREFERS_OVER]->(m2:Memory)
                RETURN m1.content, m2.content, r.context, r.strength
                ORDER BY r.strength DESC
                LIMIT 10
                """)
            for preferred, over, context, strength in getattr(pref_result, "result_set", []) or []:
                analytics["preferences"].append(
                    {
                        "prefers": preferred,
                        "over": over,
                        "context": context,
                        "strength": round(strength, 3) if strength else 0,
                    }
                )

            try:
                temporal_result = graph.query("""
                    MATCH (m:Memory)
                    WHERE m.timestamp IS NOT NULL
                    RETURN m.timestamp, m.importance
                    LIMIT 100
                    """)
                from collections import defaultdict

                hour_data = defaultdict(lambda: {"count": 0, "total_importance": 0})
                for timestamp, importance in getattr(temporal_result, "result_set", []) or []:
                    if timestamp and len(timestamp) > 13:
                        hour_str = timestamp[11:13]
                        if hour_str.isdigit():
                            hour = int(hour_str)
                            hour_data[hour]["count"] += 1
                            hour_data[hour]["total_importance"] += importance or 0.5
                for hour, data in hour_data.items():
                    if data["count"] > 0:
                        analytics["temporal_insights"][f"hour_{hour:02d}"] = {
                            "count": data["count"],
                            "avg_importance": round(data["total_importance"] / data["count"], 3),
                        }
            except Exception:
                pass

            entity_result = graph.query("""
                MATCH (m:Memory)
                WHERE m.metadata IS NOT NULL
                RETURN m.metadata
                LIMIT 200
                """)
            from collections import Counter

            entities = Counter()
            for (metadata_json,) in getattr(entity_result, "result_set", []) or []:
                try:
                    metadata = (
                        json.loads(metadata_json)
                        if isinstance(metadata_json, str)
                        else (metadata_json or {})
                    )
                except Exception:
                    metadata = {}
                if not isinstance(metadata, dict):
                    # Skip unsupported metadata shapes (e.g., SimpleNamespace in dummy graphs)
                    continue
                for key in ("entities", "keywords", "topics"):
                    for item in metadata.get(key) or []:
                        val = str(item).strip().lower()
                        if len(val) >= 3:
                            entities[val] += 1
            analytics["entity_frequency"] = dict(entities.most_common(50))

            conf_result = graph.query("""
                MATCH (m:Memory)
                WHERE m.confidence IS NOT NULL
                RETURN m.confidence
                LIMIT 500
                """)
            conf_dist: Dict[str, int] = {"low": 0, "medium": 0, "high": 0}
            for (conf,) in getattr(conf_result, "result_set", []) or []:
                try:
                    c = float(conf or 0)
                except Exception:
                    c = 0.0
                if c < 0.4:
                    conf_dist["low"] += 1
                elif c < 0.7:
                    conf_dist["medium"] += 1
                else:
                    conf_dist["high"] += 1
            analytics["confidence_distribution"] = conf_dist
            return jsonify({"status": "success", "analytics": analytics, "elapsed_ms": 0}), 200
        except Exception as e:
            logger.error(f"Analyze failed: {e}")
            return jsonify({"error": "Analyze failed", "details": str(e)}), 500

    @bp.route("/memories/<memory_id>/related", methods=["GET"])
    def get_related_memories(memory_id: str) -> Any:
        graph = get_memory_graph()
        if graph is None:
            abort(503, description="FalkorDB is unavailable")

        allowed = (
            {canonicalize_relation_type(rel) for rel in filterable_relations}
            if filterable_relations
            else set(FILTERABLE_RELATIONS)
        )
        default_relations = (
            {canonicalize_relation_type(rel) for rel in default_expand_relations}
            if default_expand_relations
            else set(DEFAULT_EXPAND_RELATIONS)
        )

        rel_types_param = (request.args.get("relationship_types") or "").strip()
        if rel_types_param:
            requested = [part.strip() for part in rel_types_param.split(",") if part.strip()]
            rel_types = []
            seen_types: Set[str] = set()
            for relation_type in requested:
                normalized_type = canonicalize_relation_type(relation_type)
                if normalized_type and (normalized_type in allowed if allowed else True):
                    if normalized_type not in seen_types:
                        rel_types.append(normalized_type)
                        seen_types.add(normalized_type)
            if not rel_types and default_relations:
                rel_types = sorted(default_relations)
        else:
            rel_types = sorted(default_relations) if default_relations else []

        query_relation_types = expand_relation_query_types(rel_types)

        try:
            max_depth = int(request.args.get("max_depth", 1))
        except (TypeError, ValueError):
            max_depth = 1
        max_depth = max(1, min(max_depth, 3))

        try:
            limit = int(request.args.get("limit", relation_limit))
        except (TypeError, ValueError):
            limit = relation_limit
        limit = max(1, min(limit, 200))

        rel_pattern = ":" + "|".join(query_relation_types) if query_relation_types else ""
        query = f"""
            MATCH (m:Memory {{id: $id}}){'-[r' + rel_pattern + ']-' if rel_pattern else '-[r]-'}(related:Memory)
            WHERE m.id <> related.id
            CALL apoc.path.expandConfig(related, {{
                relationshipFilter: '{"|".join(query_relation_types)}',
                minLevel: 0,
                maxLevel: $max_depth,
                bfs: true,
                filterStartNode: true
            }}) YIELD path
            WITH DISTINCT related
            RETURN related
            ORDER BY coalesce(related.importance, 0.0) DESC, coalesce(related.timestamp, '') DESC
            LIMIT $limit
        """
        # FalkorDB does not accept parameters inside variable-length relationship ranges.
        # max_depth is parsed and clamped above, so inlining it here is safe.
        fallback_depth = max_depth
        fallback_query = f"""
            MATCH (m:Memory {{id: $id}}){'-[r' + rel_pattern + f'*1..{fallback_depth}]-' if rel_pattern else f'-[r*1..{fallback_depth}]-'}(related:Memory)
            WHERE m.id <> related.id
            RETURN DISTINCT related
            ORDER BY coalesce(related.importance, 0.0) DESC, coalesce(related.timestamp, '') DESC
            LIMIT $limit
        """
        params = {"id": memory_id, "max_depth": max_depth, "limit": limit}
        fallback_params = {"id": memory_id, "limit": limit}
        try:
            result = graph.query(query, params)
        except Exception:
            try:
                result = graph.query(fallback_query, fallback_params)
            except Exception:
                logger.exception("Failed to traverse related memories for %s", memory_id)
                abort(500, description="Failed to fetch related memories")

        related: List[Dict[str, Any]] = []
        for row in getattr(result, "result_set", []) or []:
            node = row[0]
            data = serialize_node(node) if serialize_node else {"value": node}
            if data.get("id") != memory_id:
                if summarize_relation_node:
                    # Present summarized node info
                    related.append(summarize_relation_node(data))
                else:
                    related.append(data)
        return jsonify(
            {
                "status": "success",
                "memory_id": memory_id,
                "count": len(related),
                "related_memories": related,
                "relationship_types": rel_types,
                "max_depth": max_depth,
                "limit": limit,
            }
        )

    return bp
