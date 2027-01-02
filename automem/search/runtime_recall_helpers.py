from __future__ import annotations

import inspect
import json
import re
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional

from flask import abort, request
from qdrant_client import QdrantClient
from werkzeug.exceptions import HTTPException

from automem.config import RECALL_EXCLUDED_TYPES
from automem.search import recall_timing as timing
from automem.stores import metadata_index
from automem.utils.tags import _canonicalize_prefix_filters, _compute_tag_prefixes

_parse_iso_datetime: Optional[Callable[[Any], Optional[Any]]] = None
_prepare_tag_filters: Optional[Callable[[Optional[List[str]]], List[str]]] = None
_build_graph_tag_predicate: Optional[Callable[[str, str], str]] = None
_build_qdrant_tag_filter: Optional[Callable[..., Any]] = None
_serialize_node: Optional[Callable[[Any], Dict[str, Any]]] = None
_fetch_relations: Optional[Callable[[Any, str], List[Dict[str, Any]]]] = None
_extract_keywords: Optional[Callable[[str], List[str]]] = None
_coerce_embedding: Optional[Callable[[Any], Optional[List[float]]]] = None
_generate_real_embedding: Optional[Callable[[str], List[float]]] = None
_logger: Any = None
_collection_name: str = ""

METADATA_SEARCH_FIELDS = (
    "source",
    "source_agent",
    "source_agents",
    "repo",
    "project",
    "tool",
    "surface",
    "applies_to",
    "trigger",
    "provider",
    "model",
    "entities",
)
# Safety guard: these must never become searchable even if a future edit adds
# them to METADATA_SEARCH_FIELDS. None of them are in the whitelist today.
METADATA_SKIP_FIELDS = {
    "original_content",
    "enrichment",
    "semantic_neighbors",
    "patterns_detected",
}
METADATA_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "source": ("source",),
    "source_agent": ("source agent", "source agents"),
    "source_agents": ("source agents", "source agent"),
    "repo": ("repo", "repository"),
    "project": ("project",),
    "tool": ("tool",),
    "surface": ("surface",),
    "applies_to": ("applies to", "apply to"),
    "trigger": ("trigger",),
    "provider": ("provider",),
    "model": ("model",),
    "entities": ("entity", "entities"),
}
METADATA_QUERY_STOPWORDS = {
    "all",
    "any",
    "about",
    "by",
    "find",
    "for",
    "from",
    "in",
    "me",
    "memory",
    "memories",
    "of",
    "on",
    "please",
    "show",
    "that",
    "the",
    "to",
    "with",
}
METADATA_FIELD_TOKENS = {
    "source",
    "agent",
    "agents",
    "repo",
    "repository",
    "project",
    "tool",
    "surface",
    "applies",
    "apply",
    "trigger",
    "provider",
    "model",
    "entity",
    "entities",
    "metadata",
}
METADATA_PREFILTER_MAX_TERMS = 12
METADATA_SCAN_LIMIT_MIN = 200
METADATA_SCAN_LIMIT_MAX = 1000
MAX_METADATA_STRING_LENGTH = 96
MAX_METADATA_ARRAY_LENGTH = 12


def _embed_query(embed_fn: Callable[..., List[float]], text: str) -> List[float]:
    """Embed a recall query, passing query=True when the embedder accepts it."""
    try:
        params = inspect.signature(embed_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "query" in params:
        return embed_fn(text, query=True)
    return embed_fn(text)


def _normalize_tags(tags: List[Any]) -> List[str]:
    return [str(tag).strip().lower() for tag in tags if isinstance(tag, str) and str(tag).strip()]


def _parse_metadata_for_search(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            decoded = json.loads(value)
        except (ValueError, RecursionError):
            # Also skip legacy JSON over the interpreter's integer or nesting limits.
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _ascii_search_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _search_tokens(value: Any) -> set[str]:
    normalized = _ascii_search_text(value)
    return {token for token in re.findall(r"[a-z0-9]+", normalized) if len(token) >= 2}


def _ordered_search_tokens(value: Any) -> list[str]:
    normalized = _ascii_search_text(value)
    seen: set[str] = set()
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9]+", normalized):
        if len(token) < 2 or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _iter_scalar_metadata_values(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and len(stripped) <= MAX_METADATA_STRING_LENGTH:
            yield stripped
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)
        return
    if isinstance(value, (list, tuple, set)):
        values = list(value)
        if len(values) > MAX_METADATA_ARRAY_LENGTH:
            return
        for item in values:
            yield from _iter_scalar_metadata_values(item)


def _iter_metadata_search_values(metadata: Dict[str, Any]) -> Iterable[tuple[str, str]]:
    for field in METADATA_SEARCH_FIELDS:
        if field in METADATA_SKIP_FIELDS or field not in metadata:
            continue
        raw = metadata.get(field)
        if field == "entities":
            if not isinstance(raw, dict):
                continue
            for category, values in raw.items():
                category_text = str(category).strip().lower()
                if not category_text:
                    continue
                # Entity people are content-derived and noisy personal names;
                # they are always excluded from sidecar matching.
                if category_text == "people":
                    continue
                if isinstance(values, dict):
                    continue
                for item in _iter_scalar_metadata_values(values):
                    yield f"entities.{category_text}", item
            continue
        if isinstance(raw, dict):
            continue
        for item in _iter_scalar_metadata_values(raw):
            yield field, item


def _metadata_value_terms(query_text: str) -> list[str]:
    terms = _ordered_search_tokens(query_text)
    value_terms = [
        term
        for term in terms
        if term not in METADATA_FIELD_TOKENS and term not in METADATA_QUERY_STOPWORDS
    ]
    return value_terms


def _requested_metadata_fields(query_text: str) -> set[str]:
    normalized = _ascii_search_text(query_text)
    if not normalized:
        return set()

    padded = f" {normalized} "
    requested: set[str] = set()
    phrase_fields: set[str] = set()
    for field, aliases in METADATA_FIELD_ALIASES.items():
        for alias in aliases:
            alias_text = _ascii_search_text(alias)
            if " " in alias_text and f" {alias_text} " in padded:
                requested.add(field)
                phrase_fields.add(field)

    tokens = set(normalized.split())
    for field, aliases in METADATA_FIELD_ALIASES.items():
        if field in phrase_fields:
            continue
        for alias in aliases:
            alias_text = _ascii_search_text(alias)
            if " " in alias_text:
                continue
            if alias_text in tokens:
                if alias_text == "source" and (
                    "source_agent" in requested or "source_agents" in requested
                ):
                    continue
                requested.add(field)

    return requested


def _metadata_field_requested(field: str, requested_fields: set[str]) -> bool:
    if not requested_fields:
        return True
    base = field.split(".", 1)[0]
    if base in {"source_agent", "source_agents"}:
        return bool({"source_agent", "source_agents"} & requested_fields)
    if base == "entities":
        return "entities" in requested_fields
    return base in requested_fields


def _metadata_value_has_strong_evidence(
    *,
    value_hits: set[str],
    value_tokens: set[str],
    query_value_tokens: set[str],
    exact_hit: bool,
    field_requested: bool,
    requested_fields: set[str],
) -> bool:
    if len(value_tokens) > 1 and len(value_hits) >= min(2, len(value_tokens)):
        return True

    if len(value_hits) != 1:
        return False

    hit = next(iter(value_hits))
    if field_requested and requested_fields and exact_hit and len(hit) >= 3:
        return True
    if len(hit) < 5:
        return False
    if field_requested and requested_fields:
        return True
    if exact_hit and len(query_value_tokens) <= 3:
        return True
    return len(query_value_tokens) == 1 and len(value_tokens) <= 4


def _metadata_match_score(query_text: str, metadata: Dict[str, Any]) -> tuple[float, list[str]]:
    query_tokens = _search_tokens(query_text)
    if not query_tokens:
        return 0.0, []
    query_value_tokens = {
        token
        for token in query_tokens
        if token not in METADATA_FIELD_TOKENS
        and token not in METADATA_QUERY_STOPWORDS
        and len(token) >= 3
    }
    if not query_value_tokens:
        return 0.0, []

    requested_fields = _requested_metadata_fields(query_text)
    normalized_query = _ascii_search_text(query_text)
    matched_values: list[str] = []
    covered_tokens: set[str] = set()
    evidence: list[tuple[float, int]] = []
    # The two spellings are aliases for one logical field.
    multiple_fields = (
        len({"source_agent" if key == "source_agents" else key for key in requested_fields}) > 1
    )
    best_score = 0.0

    for field, value in _iter_metadata_search_values(metadata):
        value_text = _ascii_search_text(value)
        value_tokens = _search_tokens(value)
        if not value_text or not value_tokens:
            continue

        value_hits = query_value_tokens & value_tokens
        exact_hit = value_text in normalized_query
        if not value_hits:
            continue

        field_requested = _metadata_field_requested(field, requested_fields)
        # Generated entities are frequently content-derived; keep them out of the
        # general sidecar path unless the query explicitly asks for entity metadata.
        if field.startswith("entities.") and "entities" not in requested_fields:
            continue
        # Repo queries are high-cardinality and often share owner/suffix tokens
        # like "verygoodplugins" and "mcp"; require the value to cover the
        # requested repo terms unless the full normalized value is present.
        if field == "repo" and "repo" in requested_fields and not exact_hit:
            repo_query_tokens = query_value_tokens - value_tokens
            if repo_query_tokens:
                continue
        if requested_fields and not field_requested and len(value_hits) < 2:
            continue
        if not _metadata_value_has_strong_evidence(
            value_hits=value_hits,
            value_tokens=value_tokens,
            query_value_tokens=query_value_tokens,
            exact_hit=exact_hit,
            field_requested=field_requested,
            requested_fields=requested_fields,
        ):
            continue

        value_ratio = len(value_hits) / max(len(value_tokens), 1)
        query_ratio = len(value_hits) / max(len(query_value_tokens), 1)
        score = min(
            1.0,
            0.15
            + (0.45 * value_ratio)
            + (0.20 * query_ratio)
            + (0.15 if exact_hit else 0.0)
            + (0.20 if requested_fields and field_requested else 0.0),
        )
        if requested_fields and not field_requested:
            score *= 0.6
        if len(query_value_tokens) > 1 and field_requested:
            covered_tokens.update(value_hits)
            evidence.append((score, len(value_hits)))
        else:
            best_score = max(best_score, score)
        matched_values.append(f"{field}: {value}")

    # Score each accepted value against the distinct terms supplied by the
    # others. Duplicating a term or moving it between fields cannot change
    # the bonus, and new evidence cannot reduce a previous value's score.
    for score, hits in evidence:
        if multiple_fields:
            # Leave headroom when explicit field bonuses saturate a partial hit.
            missing = len(query_value_tokens) - hits
            score = min(score, 1.0 - 0.15 * missing / len(query_value_tokens))
        extra = (len(covered_tokens) - hits) / len(query_value_tokens)
        best_score = max(best_score, min(1.0, score + 0.15 * extra))

    return best_score, matched_values


def configure_recall_helpers(
    *,
    parse_iso_datetime: Callable[[Any], Optional[Any]],
    prepare_tag_filters: Callable[[Optional[List[str]]], List[str]],
    build_graph_tag_predicate: Callable[[str, str], str],
    build_qdrant_tag_filter: Callable[[Optional[List[str]], str, str], Any],
    serialize_node: Callable[[Any], Dict[str, Any]],
    fetch_relations: Callable[[Any, str], List[Dict[str, Any]]],
    extract_keywords: Callable[[str], List[str]],
    coerce_embedding: Callable[[Any], Optional[List[float]]],
    generate_real_embedding: Callable[[str], List[float]],
    logger: Any,
    collection_name: str,
) -> None:
    global _parse_iso_datetime
    global _prepare_tag_filters
    global _build_graph_tag_predicate
    global _build_qdrant_tag_filter
    global _serialize_node
    global _fetch_relations
    global _extract_keywords
    global _coerce_embedding
    global _generate_real_embedding
    global _logger
    global _collection_name

    _parse_iso_datetime = parse_iso_datetime
    _prepare_tag_filters = prepare_tag_filters
    _build_graph_tag_predicate = build_graph_tag_predicate
    _build_qdrant_tag_filter = build_qdrant_tag_filter
    _serialize_node = serialize_node
    _fetch_relations = fetch_relations
    _extract_keywords = extract_keywords
    _coerce_embedding = coerce_embedding
    _generate_real_embedding = generate_real_embedding
    _logger = logger
    _collection_name = collection_name


def _result_passes_filters(
    result: Dict[str, Any],
    start_time: Optional[str],
    end_time: Optional[str],
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    exclude_tags: Optional[List[str]] = None,
) -> bool:
    parse_iso_datetime = _parse_iso_datetime
    prepare_tag_filters = _prepare_tag_filters
    if parse_iso_datetime is None or prepare_tag_filters is None:
        raise RuntimeError("recall helpers are not configured")

    memory = result.get("memory", {}) or {}

    # Universal exclusion of internal artifact types (e.g. MetaPattern cluster
    # summaries). This is the single chokepoint applied to vector, keyword, and
    # metadata candidates plus every expansion/state-filter path, so excluded
    # types can never surface in user-facing recall regardless of how they were
    # retrieved.
    if RECALL_EXCLUDED_TYPES:
        memory_type = memory.get("type")
        if memory_type and memory_type in RECALL_EXCLUDED_TYPES:
            return False

    timestamp = memory.get("timestamp")
    if start_time or end_time:
        parsed = parse_iso_datetime(timestamp) if timestamp else None
        parsed_start = parse_iso_datetime(start_time) if start_time else None
        parsed_end = parse_iso_datetime(end_time) if end_time else None
        if parsed is None:
            return False
        if parsed_start and parsed < parsed_start:
            return False
        if parsed_end and parsed > parsed_end:
            return False

    if tag_filters:
        normalized_filters = prepare_tag_filters(tag_filters)
        if tag_match == "prefix":
            normalized_filters = _canonicalize_prefix_filters(normalized_filters)
        if normalized_filters:
            normalized_mode = "all" if tag_mode == "all" else "any"
            normalized_match = "prefix" if tag_match == "prefix" else "exact"

            tags = memory.get("tags") or []
            lowered_tags = _normalize_tags(tags)

            if normalized_match == "exact":
                tag_set = set(lowered_tags)
                if not tag_set:
                    return False
                if normalized_mode == "all":
                    if not all(filter_tag in tag_set for filter_tag in normalized_filters):
                        return False
                else:
                    if not any(filter_tag in tag_set for filter_tag in normalized_filters):
                        return False
            else:
                prefixes = memory.get("tag_prefixes") or []
                prefix_set = {
                    str(prefix).strip().lower()
                    for prefix in prefixes
                    if isinstance(prefix, str) and str(prefix).strip()
                }

                if not prefix_set:
                    # Keep legacy nodes searchable before the prefix backfill runs.
                    prefix_set = set(_compute_tag_prefixes(lowered_tags))
                if normalized_mode == "all":
                    if not all(filter_tag in prefix_set for filter_tag in normalized_filters):
                        return False
                elif not any(filter_tag in prefix_set for filter_tag in normalized_filters):
                    return False

    if exclude_tags:
        normalized_exclude = prepare_tag_filters(exclude_tags)
        if normalized_exclude:
            tags = memory.get("tags") or []
            lowered_tags = _normalize_tags(tags)

            tag_set = set(lowered_tags)
            if any(exclude_tag in tag_set for exclude_tag in normalized_exclude):
                return False

            if any(
                tag.startswith(exclude_tag)
                for exclude_tag in normalized_exclude
                for tag in lowered_tags
            ):
                return False

    return True


def _format_graph_result(
    node: Any,
    score: Optional[float],
    match_type: str,
    seen_ids: set[str],
) -> Optional[Dict[str, Any]]:
    serialize_node = _serialize_node
    if serialize_node is None or _fetch_relations is None:
        raise RuntimeError("recall helpers are not configured")

    data = serialize_node(node)
    memory_id = str(data.get("id")) if data.get("id") is not None else None
    if not memory_id or memory_id in seen_ids:
        return None

    seen_ids.add(memory_id)

    numeric_score = float(score) if score is not None else 0.0
    return {
        "id": memory_id,
        "score": numeric_score,
        "match_score": numeric_score,
        "match_type": match_type,
        "source": "graph",
        "memory": data,
        "relations": [],
    }


def _graph_trending_results(
    graph: Any,
    limit: int,
    seen_ids: set[str],
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    *,
    batch_relations: Optional[Callable[..., Any]] = None,
) -> List[Dict[str, Any]]:
    prepare_tag_filters = _prepare_tag_filters
    build_graph_tag_predicate = _build_graph_tag_predicate
    logger = _logger
    if prepare_tag_filters is None or build_graph_tag_predicate is None or logger is None:
        raise RuntimeError("recall helpers are not configured")

    try:
        sort_param = (
            ((request.args.get("sort") or request.args.get("order_by") or "score") or "")
            .strip()
            .lower()
        )
        order_by = {
            "time_asc": "m.timestamp ASC, m.importance DESC",
            "time_desc": "m.timestamp DESC, m.importance DESC",
            "updated_asc": "coalesce(m.updated_at, m.timestamp) ASC, m.importance DESC",
            "updated_desc": "coalesce(m.updated_at, m.timestamp) DESC, m.importance DESC",
        }.get(sort_param, "m.importance DESC, m.timestamp DESC")

        where_clauses = ["coalesce(m.archived, false) = false"]
        params: Dict[str, Any] = {"limit": limit}
        if RECALL_EXCLUDED_TYPES:
            where_clauses.append("NOT coalesce(m.type, '') IN $excluded_types")
            params["excluded_types"] = list(RECALL_EXCLUDED_TYPES)
        if start_time:
            where_clauses.append("m.timestamp >= $start_time")
            params["start_time"] = start_time
        if end_time:
            where_clauses.append("m.timestamp <= $end_time")
            params["end_time"] = end_time
        if tag_filters:
            normalized_filters = prepare_tag_filters(tag_filters)
            if tag_match == "prefix":
                normalized_filters = _canonicalize_prefix_filters(normalized_filters)
            if normalized_filters:
                where_clauses.append(build_graph_tag_predicate(tag_mode, tag_match))
                params["tag_filters"] = normalized_filters

        query = f"""
            MATCH (m:Memory)
            WHERE {' AND '.join(where_clauses)}
            RETURN m
            ORDER BY {order_by}
            LIMIT $limit
        """
        result = graph.query(query, params)
    except Exception as exc:
        timing.graph_failure("keyword", exc)
        logger.exception("Failed to load trending memories")
        return []

    trending: List[Dict[str, Any]] = []
    for row in getattr(result, "result_set", []) or []:
        record = _format_graph_result(row[0], None, "trending", seen_ids)
        if record is None:
            continue
        importance = record["memory"].get("importance")
        record["score"] = float(importance) if isinstance(importance, (int, float)) else 0.0
        record["match_score"] = record["score"]
        trending.append(record)

    _hydrate_pending_relations(
        graph, [(r["id"], r) for r in trending], logger, batch_relations, "keyword_relations"
    )
    return trending


@timing.measure("keyword")
def _graph_keyword_search(
    graph: Any,
    query_text: str,
    limit: int,
    seen_ids: set[str],
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    *,
    batch_relations: Optional[Callable[..., Any]] = None,
) -> List[Dict[str, Any]]:
    extract_keywords = _extract_keywords
    prepare_tag_filters = _prepare_tag_filters
    build_graph_tag_predicate = _build_graph_tag_predicate
    logger = _logger
    if (
        extract_keywords is None
        or prepare_tag_filters is None
        or build_graph_tag_predicate is None
        or logger is None
    ):
        raise RuntimeError("recall helpers are not configured")

    normalized = query_text.strip().lower()
    if not normalized or normalized == "*":
        return _graph_trending_results(
            graph,
            limit,
            seen_ids,
            start_time,
            end_time,
            tag_filters,
            tag_mode,
            tag_match,
            batch_relations=batch_relations,
        )

    keywords = extract_keywords(normalized)
    phrase = normalized if len(normalized) >= 3 else ""

    try:
        base_where = ["m.content IS NOT NULL", "coalesce(m.archived, false) = false"]
        params: Dict[str, Any] = {"limit": limit}
        if RECALL_EXCLUDED_TYPES:
            base_where.append("NOT coalesce(m.type, '') IN $excluded_types")
            params["excluded_types"] = list(RECALL_EXCLUDED_TYPES)
        if start_time:
            base_where.append("m.timestamp >= $start_time")
            params["start_time"] = start_time
        if end_time:
            base_where.append("m.timestamp <= $end_time")
            params["end_time"] = end_time
        if tag_filters:
            normalized_filters = prepare_tag_filters(tag_filters)
            if tag_match == "prefix":
                normalized_filters = _canonicalize_prefix_filters(normalized_filters)
            if normalized_filters:
                base_where.append(build_graph_tag_predicate(tag_mode, tag_match))
                params["tag_filters"] = normalized_filters

        where_clause = " AND ".join(base_where)

        if keywords:
            params.update({"keywords": keywords, "phrase": phrase})
            # Raw Cypher maximum: content (+2) and tag (+1) per keyword, plus
            # the whole-phrase bonus (+2 content, +1 tag). Used to normalize
            # scores into 0-1 so the keyword channel blends with the others.
            max_raw_score = 3 * len(keywords) + (3 if phrase else 0)
            query = f"""
                MATCH (m:Memory)
                WHERE {where_clause}
                WITH m,
                     toLower(m.content) AS content,
                     [tag IN coalesce(m.tags, []) | toLower(tag)] AS tags
                UNWIND $keywords AS kw
                WITH m, content, tags, kw,
                     CASE WHEN content CONTAINS kw THEN 2 ELSE 0 END +
                     CASE WHEN any(tag IN tags WHERE tag CONTAINS kw) THEN 1 ELSE 0 END AS kw_score
                WITH m, content, tags, SUM(kw_score) AS keyword_score
                WITH m, keyword_score +
                     CASE WHEN $phrase <> '' AND content CONTAINS $phrase THEN 2 ELSE 0 END +
                     CASE WHEN $phrase <> '' AND any(tag IN tags WHERE tag CONTAINS $phrase) THEN 1 ELSE 0 END AS score
                WHERE score > 0
                RETURN m, score
                ORDER BY score DESC, m.importance DESC, m.timestamp DESC
                LIMIT $limit
            """
            result = graph.query(query, params)
        elif phrase:
            params.update({"phrase": phrase})
            max_raw_score = 3
            query = f"""
                MATCH (m:Memory)
                WHERE {where_clause}
                WITH m,
                     toLower(m.content) AS content,
                     [tag IN coalesce(m.tags, []) | toLower(tag)] AS tags
                WITH m,
                     CASE WHEN content CONTAINS $phrase THEN 2 ELSE 0 END +
                     CASE WHEN any(tag IN tags WHERE tag CONTAINS $phrase) THEN 1 ELSE 0 END AS score
                WHERE score > 0
                RETURN m, score
                ORDER BY score DESC, m.importance DESC, m.timestamp DESC
                LIMIT $limit
            """
            result = graph.query(query, params)
        else:
            return _graph_trending_results(
                graph,
                limit,
                seen_ids,
                start_time,
                end_time,
                tag_filters,
                tag_mode,
                tag_match,
                batch_relations=batch_relations,
            )
    except Exception as exc:
        timing.graph_failure("keyword", exc)
        logger.exception("Graph keyword search failed")
        return []

    matches: List[Dict[str, Any]] = []
    for row in getattr(result, "result_set", []) or []:
        node = row[0]
        score = row[1] if len(row) > 1 else None
        if score is not None and max_raw_score > 0:
            score = min(1.0, float(score) / max_raw_score)
        record = _format_graph_result(node, score, "keyword", seen_ids)
        if record is None:
            continue
        matches.append(record)

    _hydrate_pending_relations(
        graph, [(r["id"], r) for r in matches], logger, batch_relations, "keyword_relations"
    )
    return matches


def _original_text_query_tokens(query: str) -> List[str]:
    """Extract operator-free terms before building a RediSearch OR query."""
    from automem.utils.text import SEARCH_STOPWORDS

    terms: List[str] = []
    seen: set[str] = set()
    for term in re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE):
        if term in SEARCH_STOPWORDS or term in seen:
            continue
        if len(term) < 2 and term.isascii():
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) == 12:
            break
    return terms


_ORIGINAL_TEXT_MAX_SCAN = 5000


def _original_text_search(
    graph: Any,
    query_text: str,
    limit: int,
    seen_ids: set[str],
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    exclude_tags: Optional[List[str]] = None,
    include_seen_ids: Optional[set[str]] = None,
    candidate_filter: Optional[Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Search the dedicated index; scope and current-state filtering precede the result cap.

    The indexed original is examined transiently for lexical relevance but never
    placed into a response. Vector-seen IDs remain eligible for a score upgrade.
    """
    if limit <= 0 or graph is None:
        return []
    if (
        _prepare_tag_filters is None
        or _build_graph_tag_predicate is None
        or _serialize_node is None
        or _fetch_relations is None
        or _logger is None
    ):
        raise RuntimeError("recall helpers are not configured")
    terms = _original_text_query_tokens(query_text)
    if not terms:
        return []
    # Each token consists solely of Unicode alphanumerics. Operators and syntax
    # from untrusted queries cannot reach RediSearch's query parser.
    search_query = " | ".join('"' + token + '"' for token in terms)
    where = [
        "m:Memory",
        "m.original_search_text IS NOT NULL",
        "coalesce(m.archived, false) = false",
    ]
    params: Dict[str, Any] = {
        "query": search_query,
        "offset": 0,
        "batch": max(32, min(200, limit * 4)),
    }
    if RECALL_EXCLUDED_TYPES:
        where.append("NOT coalesce(m.type, '') IN $excluded_types")
        params["excluded_types"] = list(RECALL_EXCLUDED_TYPES)
    if start_time:
        where.append("m.timestamp >= $start_time")
        params["start_time"] = start_time
    if end_time:
        where.append("m.timestamp <= $end_time")
        params["end_time"] = end_time
    if tag_filters:
        normalized = _prepare_tag_filters(tag_filters)
        if tag_match == "prefix":
            normalized = _canonicalize_prefix_filters(normalized)
        if normalized:
            where.append(_build_graph_tag_predicate(tag_mode, tag_match))
            params["tag_filters"] = normalized
    query = f"""
        CALL db.idx.fulltext.queryNodes('MemoryOriginalText', $query) YIELD node AS m, score
        WHERE {' AND '.join(where)}
        RETURN m, score ORDER BY score DESC, m.id ASC SKIP $offset LIMIT $batch
    """
    upgrades = {str(mid) for mid in (include_seen_ids or set())}
    emitted: Dict[str, int] = {}
    matches: List[Dict[str, Any]] = []
    novel_count = 0
    # Index order is not the same as bounded lexical coverage. Overfetch a
    # bounded pool before choosing novel hits so an early partial match cannot
    # displace a stronger match from the same page.
    novel_budget = max(limit, min(200, max(32, limit * 4)))
    try:
        while novel_count < novel_budget:
            if params["offset"] >= _ORIGINAL_TEXT_MAX_SCAN:
                _logger.warning(
                    "Original-text search truncated after %d candidates; recall may be incomplete",
                    _ORIGINAL_TEXT_MAX_SCAN,
                )
                break
            params["batch"] = min(params["batch"], _ORIGINAL_TEXT_MAX_SCAN - params["offset"])
            with timing.measure("original_scan"):
                rows = getattr(graph.query(query, params), "result_set", []) or []
            if not rows:
                break
            page: List[Dict[str, Any]] = []
            for node, _raw_score in rows:
                raw = getattr(node, "properties", node)
                if not isinstance(raw, dict):
                    continue
                text = raw.get("original_search_text")
                if not isinstance(text, str):
                    continue
                data = _serialize_node(node)
                # Defend against alternate serializers leaking the index source.
                data.pop("original_search_text", None)
                data.pop(metadata_index.FIELD, None)
                data.pop("metadata_grams_v1", None)
                memory_id = str(data.get("id") or "")
                if not memory_id or (memory_id in seen_ids and memory_id not in upgrades):
                    continue
                source_terms = set(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))
                score = len(set(terms) & source_terms) / len(terms)
                if not score:
                    continue
                record = {
                    "id": memory_id,
                    "score": score,
                    "match_score": score,
                    "match_type": "keyword",
                    "source": "graph",
                    "memory": data,
                    "relations": [],
                    "_hydrate_original_text_relations": True,
                    "score_components": {"original_text": score},
                }
                if not _result_passes_filters(
                    record, start_time, end_time, tag_filters, tag_mode, tag_match, exclude_tags
                ):
                    continue
                page.append(record)
            if candidate_filter is not None and page:
                page = candidate_filter(page)
            for record in page:
                memory_id = str(record.get("id") or (record.get("memory") or {}).get("id") or "")
                if not memory_id:
                    continue
                if memory_id in seen_ids and memory_id not in upgrades:
                    continue
                if memory_id in emitted:
                    previous = matches[emitted[memory_id]]
                    if float(record.get("match_score") or 0.0) > float(
                        previous.get("match_score") or 0.0
                    ):
                        matches[emitted[memory_id]] = record
                    continue
                emitted[memory_id] = len(matches)
                matches.append(record)
                if memory_id not in seen_ids:
                    novel_count += 1
            if len(rows) < params["batch"]:
                break
            params["offset"] += len(rows)
    except HTTPException:
        # The current-state callback can reject recall when it cannot verify
        # supersession. Do not hide that failure behind the optional channel.
        raise
    except Exception as exc:
        timing.graph_failure("original_text", exc)
        _logger.exception(
            "Original-text full-text search failed; other recall channels remain available"
        )
        return []
    matches.sort(key=lambda record: float(record.get("match_score") or 0.0), reverse=True)
    selected: List[Dict[str, Any]] = []
    novel_count = 0
    for record in matches:
        memory_id = str(record.get("id") or "")
        if memory_id not in seen_ids:
            if novel_count >= limit:
                continue
            novel_count += 1
        selected.append(record)
    return selected


def _metadata_rows(
    graph: Any,
    query_text: str,
    limit: int,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    *,
    prefetch: bool = False,
) -> List[Any]:
    prepare_tag_filters = _prepare_tag_filters
    build_graph_tag_predicate = _build_graph_tag_predicate
    logger = _logger
    if prepare_tag_filters is None or build_graph_tag_predicate is None or logger is None:
        raise RuntimeError("recall helpers are not configured")

    normalized = query_text.strip().lower()
    if not normalized or normalized == "*" or limit <= 0:
        return []

    # The scorer can use a value outside the first 12 substring checks. A row
    # can pass one of those checks on ignored metadata and match a later value.
    index_terms = _metadata_value_terms(normalized)
    keywords = index_terms[:METADATA_PREFILTER_MAX_TERMS]
    if not keywords:
        return []
    try:
        base_where = ["m.metadata IS NOT NULL", "coalesce(m.archived, false) = false"]
        scan_limit = min(max(limit * 25, METADATA_SCAN_LIMIT_MIN), METADATA_SCAN_LIMIT_MAX)
        # Score each memory once. Group before discarding misses to retain FalkorDB's
        # tie behavior at the scan limit without expanding one row per keyword.
        # Only the bounded term count changes the query shape. Values stay parameters.
        terms = {f"term{i}": term for i, term in enumerate(keywords)}
        exact_terms = {f"exact{i}": f'"{term}"' for i, term in enumerate(keywords)}
        score = " + ".join(
            f"(CASE WHEN metadata_text CONTAINS $exact{i} THEN 1.05 "
            f"WHEN metadata_text CONTAINS $term{i} THEN 1 ELSE 0 END)"
            for i in range(len(keywords))
        )
        params: Dict[str, Any] = {"limit": scan_limit, **terms, **exact_terms}
        if RECALL_EXCLUDED_TYPES:
            base_where.append("NOT coalesce(m.type, '') IN $excluded_types")
            params["excluded_types"] = list(RECALL_EXCLUDED_TYPES)
        if start_time:
            base_where.append("m.timestamp >= $start_time")
            params["start_time"] = start_time
        if end_time:
            base_where.append("m.timestamp <= $end_time")
            params["end_time"] = end_time
        if tag_filters:
            normalized_filters = prepare_tag_filters(tag_filters)
            if tag_match == "prefix":
                normalized_filters = _canonicalize_prefix_filters(normalized_filters)
            if normalized_filters:
                base_where.append(build_graph_tag_predicate(tag_mode, tag_match))
                params["tag_filters"] = normalized_filters

        def statement(indexed: bool) -> str:
            columns = "id(m), m.id, m.updated_at, m.metadata" if prefetch else "m"
            source = "MATCH (m:Memory)"
            order_fields = ""
            if indexed:
                # A writer may invalidate its projection during a rolling rollback.
                # Return a negative sentinel in the same graph read even when the
                # index has no hits. Ordinary candidate scores are strictly positive.
                # Check the projection first so a complete index can skip
                # reading the potentially large metadata value on every node.
                order_fields = ", m.importance, m.timestamp"
                source = f"""
                    MATCH (gap:Memory)
                    WHERE {metadata_index.incomplete('gap')} AND gap.metadata IS NOT NULL
                    WITH gap AS m, -1 AS score
                    RETURN {columns}, score{order_fields} LIMIT 1
                    UNION ALL
                    CALL db.idx.fulltext.queryNodes('MemoryMetadataValuesV2', $needle) YIELD node AS m
                    WITH m WHERE m:Memory WITH m
                """
            return f"""
            {source}
            WHERE {' AND '.join(base_where)}
            WITH m, toLower(m.metadata) AS metadata_text
            WITH m, {score} AS hits
            WITH m, SUM(hits) AS score
            WHERE score > 0
            RETURN {columns}, score{order_fields}
            ORDER BY score DESC, m.importance DESC, m.timestamp DESC
            LIMIT $limit
        """

        def scan() -> List[Any]:
            with timing.measure("metadata_scan"):
                return getattr(graph.query(statement(False), params), "result_set", []) or []

        return metadata_index.search(graph, scan, statement(True), params, index_terms, prefetch)
    except Exception as exc:
        timing.graph_failure("metadata", exc)
        logger.exception("Graph metadata keyword search failed")
        return []


@timing.measure("metadata_refresh")
def _refresh_metadata_rows(
    graph: Any,
    candidates: List[Any],
    hits: Dict[int, tuple[float, Dict[str, Any]]],
    *,
    shadow: bool = False,
) -> Optional[List[Any]]:
    """Return fresh rows in scan order, or request a new scan if the set changed."""
    try:
        # UNWIND with an internal ID equality uses a direct FalkorDB node lookup
        # even without a property index. Internal IDs can be reused after deletion.
        # Revalidate misses as well. An edit during vector search can turn a
        # miss into a hit. For hits the full node already contains these fields.
        current = graph.query(
            """
            UNWIND $ids AS node_id
            MATCH (m:Memory) WHERE id(m) = node_id
            RETURN id(m), CASE WHEN node_id IN $keep THEN m ELSE {
                id: m.id, updated_at: m.updated_at, metadata: m.metadata, archived: m.archived
            } END
            """,
            {"ids": [row[0] for row in candidates], "keep": list(hits)},
        )
        by_id = dict(current.result_set)
        rows = []
        for node_id, memory_id, updated_at, metadata, _ in candidates:
            node = by_id.get(node_id)
            if node is None:
                return None
            props = getattr(node, "properties", node)
            if (
                props.get("id") != memory_id
                or props.get("updated_at") != updated_at
                or props.get("metadata") != metadata
                or props.get("archived")
            ):
                return None
            if node_id in hits:
                # The raw metadata is unchanged. Reuse its decoded value without
                # mutating the graph node or bypassing serialization.
                score, decoded = hits[node_id]
                rows.append(({**props, "metadata": decoded}, score))
        return rows
    except Exception as exc:
        if shadow:
            raise
        timing.graph_failure("metadata_refresh", exc)
        if _logger is not None:
            _logger.exception("Could not refresh metadata candidates, retrying serially")
        return None


def _metadata_keyword_search(
    graph: Any,
    query_text: str,
    limit: int,
    seen_ids: set[str],
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
    exclude_tags: Optional[List[str]] = None,
    include_seen_ids: Optional[set[str]] = None,
    *,
    prefetched_rows: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    serialize_node = _serialize_node
    fetch_relations = _fetch_relations
    if serialize_node is None or fetch_relations is None:
        raise RuntimeError("recall helpers are not configured")

    def refresh(raw_rows: list, *, shadow: bool = False) -> Optional[list]:
        if not raw_rows:
            return []
        hits = {}
        for node_id, _, _, raw, _ in raw_rows:
            decoded = _parse_metadata_for_search(raw)
            score, _ = _metadata_match_score(query_text, decoded)
            if score > 0:
                hits[node_id] = (score, decoded)
        return _refresh_metadata_rows(graph, raw_rows, hits, shadow=shadow)

    rows = refresh(prefetched_rows) if prefetched_rows is not None else None
    prescored = rows is not None
    sample = prefetched_rows
    if rows is None:
        rows = _metadata_rows(
            graph, query_text, limit, start_time, end_time, tag_filters, tag_mode, tag_match
        )
        sample = rows

    upgrade_seen_ids = {
        str(memory_id).strip()
        for memory_id in (include_seen_ids or set())
        if str(memory_id).strip()
    }

    def rank(source: list, seen: set[str]) -> list:
        return _rank_metadata_rows(
            source,
            serialize_node,
            query_text,
            limit,
            seen,
            upgrade_seen_ids,
            prescored,
            start_time,
            end_time,
            tag_filters,
            tag_mode,
            tag_match,
            exclude_tags,
        )

    if isinstance(sample, metadata_index.ShadowRows):
        # Capture primary IDs before ranking adds the scan's matches. The worker
        # must neither mutate request state nor load relations for discarded hits.
        primary = seen_ids.copy()

        def compare_rows(index_rows: list) -> list:
            current = refresh(index_rows, shadow=True) if prescored else index_rows
            if current is None:
                raise RuntimeError("metadata changed during shadow refresh")
            return rank(current, primary)

        matches = rank(rows, seen_ids)
        metadata_index.compare_ranked(sample, matches, compare_rows)
    else:
        matches = rank(rows, seen_ids)
    for record in matches:
        with timing.measure("metadata_relations"):
            record["relations"] = fetch_relations(graph, record["id"])
    return matches


def _rank_metadata_rows(
    rows: list,
    serialize_node: Callable,
    query_text: str,
    limit: int,
    seen_ids: set[str],
    upgrade_seen_ids: set[str],
    prescored: bool,
    start_time: Optional[str],
    end_time: Optional[str],
    tag_filters: Optional[List[str]],
    tag_mode: str,
    tag_match: str,
    exclude_tags: Optional[List[str]],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        node = row[0]
        data = serialize_node(node)
        memory_id = str(data.get("id")) if data.get("id") is not None else None
        already_seen = bool(memory_id and memory_id in seen_ids)
        if not memory_id or (already_seen and memory_id not in upgrade_seen_ids):
            continue
        if data.get("archived"):
            continue
        if prescored:
            match_score = row[1]
        else:
            metadata = _parse_metadata_for_search(data.get("metadata"))
            match_score, _ = _metadata_match_score(query_text, metadata)
        if match_score <= 0:
            continue

        record: Dict[str, Any] = {
            "id": memory_id,
            "score": match_score,
            "match_score": match_score,
            "match_type": "metadata",
            "source": "graph",
            "memory": data,
            "relations": [],
            "score_components": {"metadata": match_score},
        }
        if not _result_passes_filters(
            record,
            start_time,
            end_time,
            tag_filters,
            tag_mode,
            tag_match,
            exclude_tags,
        ):
            continue
        candidates.append(record)

    candidates.sort(
        key=lambda record: (
            float(record.get("match_score") or 0.0),
            float((record.get("memory") or {}).get("importance") or 0.0),
            str((record.get("memory") or {}).get("timestamp") or ""),
        ),
        reverse=True,
    )

    matches: List[Dict[str, Any]] = []
    metadata_only_count = 0
    max_matches = limit + len(upgrade_seen_ids)
    for record in candidates:
        memory_id = str(record.get("id") or "")
        already_seen = memory_id in seen_ids
        if not memory_id or (already_seen and memory_id not in upgrade_seen_ids):
            continue
        if not already_seen:
            seen_ids.add(memory_id)
            metadata_only_count += 1
        matches.append(record)
        if metadata_only_count >= limit or len(matches) >= max_matches:
            break

    return matches


def _vector_filter_only_tag_search(
    qdrant_client: Optional[QdrantClient],
    tag_filters: Optional[List[str]],
    tag_mode: str,
    tag_match: str,
    limit: int,
    seen_ids: set[str],
) -> List[Dict[str, Any]]:
    build_qdrant_tag_filter = _build_qdrant_tag_filter
    logger = _logger
    collection_name = _collection_name
    if build_qdrant_tag_filter is None or logger is None or not collection_name:
        raise RuntimeError("recall helpers are not configured")

    if qdrant_client is None or not tag_filters or limit <= 0:
        return []

    query_filter = build_qdrant_tag_filter(
        tag_filters,
        tag_mode,
        tag_match,
        excluded_types=RECALL_EXCLUDED_TYPES,
    )
    if query_filter is None:
        return []

    try:
        points, _ = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    except Exception:
        logger.exception("Qdrant tag-only scroll failed")
        return []

    results: List[Dict[str, Any]] = []
    for point in points or []:
        memory_id = str(point.id)
        if memory_id in seen_ids:
            continue

        payload = point.payload or {}
        if payload.get("archived"):
            continue

        seen_ids.add(memory_id)
        importance = payload.get("importance")
        try:
            score = float(importance)
        except (TypeError, ValueError):
            score = 0.0

        results.append(
            {
                "id": memory_id,
                "score": score,
                "match_score": score,
                "match_type": "tag",
                "source": "qdrant",
                "memory": payload,
                "relations": [],
            }
        )

    return results


def _vector_search(
    qdrant_client: Optional[QdrantClient],
    graph: Any,
    query_text: str,
    embedding_param: Optional[str],
    limit: int,
    seen_ids: set[str],
    tag_filters: Optional[List[str]] = None,
    tag_mode: str = "any",
    tag_match: str = "prefix",
) -> List[Dict[str, Any]]:
    build_qdrant_tag_filter = _build_qdrant_tag_filter
    coerce_embedding = _coerce_embedding
    generate_real_embedding = _generate_real_embedding
    logger = _logger
    collection_name = _collection_name
    if (
        build_qdrant_tag_filter is None
        or coerce_embedding is None
        or generate_real_embedding is None
        or logger is None
        or not collection_name
    ):
        raise RuntimeError("recall helpers are not configured")

    if qdrant_client is None:
        return []

    normalized = (query_text or "").strip()
    if not embedding_param and normalized in {"", "*"}:
        return []

    embedding: Optional[List[float]] = None

    if embedding_param:
        try:
            embedding = coerce_embedding(embedding_param)
        except ValueError as exc:
            abort(400, description=str(exc))
    elif normalized:
        logger.debug("Generating embedding for recall query")
        with timing.measure("query_embedding"):
            embedding = _embed_query(generate_real_embedding, normalized)

    if not embedding:
        return []

    query_filter = build_qdrant_tag_filter(
        tag_filters,
        tag_mode,
        tag_match,
        excluded_types=RECALL_EXCLUDED_TYPES,
    )

    try:
        with timing.measure("qdrant_search"):
            vector_results = qdrant_client.search(
                collection_name=collection_name,
                query_vector=embedding,
                limit=limit,
                with_payload=True,
                query_filter=query_filter,
            )
    except Exception:
        if (trace := timing.active()) is not None:
            trace.increment("qdrant_search_errors")
        logger.exception("Qdrant search failed")
        return []

    matches: List[Dict[str, Any]] = []
    for hit in vector_results:
        memory_id = str(hit.id)
        if memory_id in seen_ids:
            continue

        payload = hit.payload or {}
        if payload.get("archived"):
            continue

        seen_ids.add(memory_id)
        score = float(hit.score) if hit.score is not None else 0.0

        matches.append(
            {
                "id": memory_id,
                "score": score,
                "match_score": score,
                "match_type": "vector",
                "source": "qdrant",
                "memory": payload,
                "relations": [],
            }
        )

    return matches


def _hydrate_vector_relations(
    graph: Any,
    results: List[Dict[str, Any]],
    logger: Any = None,
    batch_relations: Optional[Callable[..., Any]] = None,
) -> None:
    fetch_relations = _fetch_relations
    pending = []
    for result in results:
        original_text_match = result.pop("_hydrate_original_text_relations", False)
        vector_match = result.get("source") == "qdrant" and result.get("match_type") == "vector"
        if not original_text_match and not vector_match:
            continue
        if graph is None or fetch_relations is None:
            continue
        if result.get("relations"):
            continue

        memory = result.get("memory") or {}
        memory_id = str(
            result.get("id") or memory.get("id") or memory.get("memory_id") or ""
        ).strip()
        if not memory_id:
            continue

        pending.append((memory_id, result))

    _hydrate_pending_relations(graph, pending, logger, batch_relations, "final_relations")


def _hydrate_pending_relations(
    graph: Any,
    pending: List[tuple[str, Dict[str, Any]]],
    logger: Any,
    batch_relations: Optional[Callable[..., Any]],
    metric: str,
) -> None:
    fetch_relations = _fetch_relations
    if not pending or fetch_relations is None:
        return
    if len(pending) > 1 and batch_relations is not None:
        try:
            with timing.measure(metric):
                grouped = batch_relations(graph, list(dict.fromkeys(key for key, _ in pending)))
            for key, result in pending:
                result["relations"] = grouped[key]
            return
        except Exception as exc:
            timing.graph_failure(metric, exc)
            if logger is not None:
                logger.warning("Batched relation read failed, retrying individually")

    for memory_id, result in pending:
        try:
            with timing.measure(metric):
                result["relations"] = fetch_relations(graph, memory_id)
        except Exception:
            if logger is not None:
                logger.exception("Failed to hydrate recall relations for %s", memory_id)
            result.setdefault("relations", [])
