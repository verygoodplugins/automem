"""Canonical vector payload used by every memory writer and repair path."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional

from automem.utils.tags import _compute_tag_prefixes, _normalize_tag_list


def content_fingerprint(content: Any) -> str:
    """Bounded, keyword-indexable revision of the text derived metadata came from."""
    text = content if isinstance(content, str) else ("" if content is None else str(content))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def point_has_text(point: Any, content: str) -> bool:
    """False when a Qdrant point was written for another text than `content`."""
    payload = getattr(point, "payload", None)
    if not isinstance(payload, dict):
        return True
    stored_hash = payload.get("content_hash")
    if not stored_hash and "content" in payload:  # written before `content_hash` existed
        stored_hash = content_fingerprint(payload["content"])
    return not stored_hash or stored_hash == content_fingerprint(content)


def point_revision_filter(memory_id: str, content_hash: Optional[str]) -> Any:
    """Select a memory's point only while it has this `content_hash`, or none if None.

    It uses indexed fields only, because Qdrant's strict mode refuses others.
    """
    from qdrant_client import models

    if content_hash:
        revision = models.FieldCondition(
            key="content_hash", match=models.MatchValue(value=content_hash)
        )
    else:
        revision = models.IsEmptyCondition(is_empty=models.PayloadField(key="content_hash"))
    return models.Filter(must=[models.HasIdCondition(has_id=[memory_id]), revision])


def build_qdrant_payload(properties: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve graph state when an upsert replaces an entire vector payload."""
    metadata = properties.get("metadata", {})
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (ValueError, TypeError):
            metadata = {}
    tags = _normalize_tag_list(properties.get("tags"))
    timestamp = properties.get("timestamp")
    return {
        "content": properties.get("content", ""),
        "content_hash": content_fingerprint(properties.get("content", "")),
        "tags": tags,
        "tag_prefixes": _compute_tag_prefixes(tags),
        "importance": properties.get("importance", 0.5),
        "timestamp": timestamp,
        "type": properties.get("type", "Memory"),
        "confidence": properties.get("confidence", 0.5),
        "t_valid": properties.get("t_valid") or timestamp,
        "t_invalid": properties.get("t_invalid"),
        "archived": bool(properties.get("archived", False)),
        "updated_at": properties.get("updated_at"),
        "last_accessed": properties.get("last_accessed"),
        "metadata": metadata if isinstance(metadata, dict) else {},
        "relevance_score": properties.get("relevance_score"),
    }
