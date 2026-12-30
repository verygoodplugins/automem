"""Plan a single FalkorDB write for a new memory and its explicit links."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any, Collection

from flask import abort

LIFECYCLE = {"INVALIDATED_BY", "EVOLVED_INTO"}


def _uuid(value: Any, field: str) -> str:
    if isinstance(value, str):
        try:
            canonical = str(uuid.UUID(value))
            if canonical == value.lower():
                return canonical
        except ValueError:
            pass
    abort(400, description=f"{field} must be a hyphenated UUID")


@dataclass
class InlineStore:
    memory_id: str
    outcomes: list[dict]
    params: dict
    targets: str
    guard: str
    edges: str
    replay_query: str

    def replay(self, graph: Any, get_qdrant: Any, collection: str) -> dict | None:
        """Check the graph receipt without repeating any writes or inference."""
        if "digest" not in self.params:
            return None
        try:
            rows = graph.query(self.replay_query, self.params).result_set
        except Exception:
            abort(503, description="Failed to check the original graph write")
        if not rows:
            return None
        if not rows[0][0]:
            abort(409, description="idempotency_key already used for a different request")
        if not rows[0][1]:
            abort(409, description="Original associations have changed")

        if rows[0][2]:
            abort(409, description="Original vector write in progress. Retry with the same key.")

        # Indexing can fail after commit. Report current presence without
        # ever upserting the old request's vector over later edits.
        status = "unknown"
        try:
            client = get_qdrant()
            if client is not None:
                points = client.retrieve(
                    collection_name=collection,
                    ids=[self.memory_id],
                    with_payload=False,
                    with_vectors=False,
                )
                status = "present" if points else "missing"
        except Exception:
            status = "unknown"
        return dict(
            status="success",
            memory_id=self.memory_id,
            replayed=True,
            associations=self.outcomes,
            qdrant=status,
        )


def plan_inline_store(payload: dict, authorable: Collection[str]) -> InlineStore | None:
    if "associations" not in payload:
        if "idempotency_key" in payload:
            abort(400, description="idempotency_key requires associations")
        return None
    if {
        "memories",
        "supersedes_memory_id",
        "supersede_relation",
        "supersede_reason",
    } & payload.keys():
        abort(400, description="Inline associations require a single, non-superseding store")
    items = payload["associations"]
    if not isinstance(items, list) or not 1 <= len(items) <= 10:
        abort(400, description="associations must contain 1 to 10 links")

    params: dict[str, Any] = {}
    memory_id = str(uuid.uuid4())
    if "idempotency_key" in payload:
        key = _uuid(payload["idempotency_key"], "idempotency_key")
        memory_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"automem:store:{key}"))
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        params["digest"] = hashlib.sha256(body.encode()).hexdigest()
    params["id"] = memory_id
    targets, edges, outcomes, checks, aliases = [], [], [], [], []
    seen = set()
    for i, item in enumerate(items):
        field = f"associations[{i}]"
        if not isinstance(item, dict) or item.keys() - {
            "target_id",
            "type",
            "direction",
            "strength",
        }:
            abort(400, description=f"Invalid object or unknown fields in {field}")
        target = _uuid(item.get("target_id"), f"{field}.target_id")
        kind = item.get("type")
        kind = kind.upper() if isinstance(kind, str) else ""
        direction = item.get("direction", "out")
        strength = item.get("strength", 0.5)
        if kind not in authorable or kind in LIFECYCLE:
            abort(400, description=f"Invalid inline relationship type in {field}")
        if direction not in ("in", "out"):
            abort(400, description=f"{field}.direction must be in or out")
        if type(strength) not in (int, float) or not 0 <= strength <= 1:
            abort(400, description=f"{field}.strength must be a number from 0 to 1")
        link = (target, kind, direction)
        if target == memory_id or link in seen:
            abort(400, description=f"Self or duplicate link in {field}")
        seen.add(link)

        # Only allowlisted types and internally generated aliases enter Cypher.
        alias = f"t{i}"
        aliases.append(alias)
        params[f"target{i}"] = target
        params[f"strength{i}"] = float(strength)
        targets.append(f"MATCH ({alias}:Memory {{id: $target{i}}})")
        source, dest = ("m", alias) if direction == "out" else (alias, "m")
        pattern = f"({source})-[r{i}:{kind}]->({dest})"
        edges.append(
            f"CREATE {pattern} SET r{i}.strength = $strength{i}, r{i}.updated_at = $edge_time"
        )
        checks.append(
            f"OPTIONAL MATCH {pattern} WHERE {alias}.id = $target{i} AND r{i}.strength = $strength{i}"
        )
        outcomes.append(
            dict(
                index=i,
                memory1_id=memory_id if source == "m" else target,
                memory2_id=memory_id if dest == "m" else target,
                relation_type=kind,
                strength=strength,
            )
        )

    # Only the creator may reach SET, label changes or edge creation. Replays
    # must leave later edits, timestamps and enrichment untouched.
    guard = ""
    if "digest" in params:
        params["attempt"] = str(uuid.uuid4())
        # Do not expose a replay ID while the creator can still overwrite a
        # subsequent PATCH with its supplied vector. Bound the wait on a crash.
        pending = ", m.inline_pending = timestamp()" if payload.get("embedding") else ""
        guard = (
            f", m.inline_digest = $digest, m.inline_attempt = $attempt{pending} "
            f"WITH m, {', '.join(aliases)} WHERE m.inline_attempt = $attempt "
        )
    present = " AND ".join(f"r{i} IS NOT NULL" for i in range(len(items)))
    replay_query = (
        "MATCH (m:Memory {id:$id}) "
        + " ".join(checks)
        + f" RETURN coalesce(m.inline_digest = $digest, false), {present}, "
        "coalesce(m.inline_pending > timestamp() - 120000, false)"
    )
    return InlineStore(
        memory_id, outcomes, params, " ".join(targets), guard, " ".join(edges), replay_query
    )
