# AutoMem API Reference

This document lists the primary API endpoints and examples. JSON responses include `status` and primary payload fields for LLM-friendliness unless an endpoint explicitly returns a binary payload.

Authentication

- All endpoints except `/health` require authentication via one of:
  - `Authorization: Bearer <AUTOMEM_API_TOKEN>` header (recommended)
  - `X-API-Key: <AUTOMEM_API_TOKEN>` header
  - `?api_key=<AUTOMEM_API_TOKEN>` query parameter
- Admin endpoints additionally require `X-Admin-Token: <ADMIN_API_TOKEN>` or `X-Admin-Api-Key: <ADMIN_API_TOKEN>`. Both headers are allowed by browser CORS preflight; configured `VIEWER_ALLOWED_ORIGINS` restrictions and admin authorization still apply.
- `GET /backup` is admin-only and does not accept the regular API token by itself.

Health

- GET `/health`
  - Returns overall status and service connectivity.
  - Includes `mcp_url`, the public address of the MCP bridge, only when `AUTOMEM_MCP_URL` is set to a usable value. Like the rest of `/health`, it is readable without authentication. See [Environment Variables](ENVIRONMENT_VARIABLES.md#mcp-bridge-address).

Memory

Explicit `type` values on POST, PATCH and batch writes must be non-empty strings.
Known aliases normalize to canonical types (for example, `insight` → `Insight`,
`decision` → `Decision`, `analysis` → `Insight`). Unknown custom strings remain
unchanged for compatibility and produce a warning. Omit `type` to classify a new
memory automatically or preserve an existing type on PATCH. Existing stored types
are not migrated by this change.

- POST `/memory`
  - Body: `{ "content": "...", "tags": ["tag"], "importance": 0.7, "metadata": {} }`
  - Response: `{ "status": "success", "memory_id": "...", ... }`

  - To link an explicitly stated relationship in the same graph write, include
    `associations` on a single store. For example, an existing bug led to this fix.

    ```json
    {
      "content": "The parser fix rejects empty keys.",
      "associations": [
        {"target_id": "b032490b-13f1-41e6-a349-2c2d7bdabe4d", "type": "LEADS_TO", "direction": "in"}
      ],
      "idempotency_key": "432adeae-7ddc-4c48-b66b-bfbf47040261"
    }
    ```

    Each of 1–10 links requires an existing memory UUID and an authorable
    `type`. Direction defaults to `out` (new → existing). Use `in` for existing
    → new. Optional `strength` ranges from 0 to 1 and defaults to 0.5.
    Use the separate supersede workflow for `INVALIDATED_BY` and `EVOLVED_INTO`.
    Use `/associate` for additional edge properties or links between existing memories.
    Batch stores do not accept inline links.

    A 201 response includes `associations` in request order with zero-based
    `index`, `memory1_id` (source), `memory2_id` (destination), `relation_type`
    and `strength`. Invalid or duplicate links (400) and missing targets (404)
    leave the graph unchanged. Vector indexing and enrichment follow the graph write.

    To retry after losing a response, supply a fresh UUID `idempotency_key` on
    the first linked store and resend the same body. While the memory exists,
    replay returns 200 with its ID, confirmed links and `replayed: true`, leaving
    later edits intact. On replay, `qdrant` reports current point availability
    (`present`, `missing` or `unknown`). Indexing may still be pending.
    Replays never write vectors. Changed requests, missing links and changed strengths
    return 409. Additional edge metadata is outside this check. While a supplied vector
    is being written, replay returns 409 and can be retried with the same key. This
    guard expires after two minutes if the writer crashes. Without
    a key, each successful POST creates a memory. Older servers can ignore
    `associations`, so check for the link results before assuming success.

- POST `/memory/batch`
  - Body: `{ "memories": [{ "content": "...", "tags": ["tag"], "importance": 0.7, "metadata": {}, "timestamp": "...", "type": "...", "confidence": 0.9, "t_valid": "...", "t_invalid": "..." }], "sync_embeddings": false }` (max 500; items do not accept `embedding`)
  - Response: `{ "status": "success", "stored": N, "memory_ids": [...], "qdrant": "queued", "enrichment": "queued", "query_time_ms": 12.3 }`
  - All memories are written to FalkorDB first. By default their vectors are then queued for the background embedding worker, like `POST /memory`, so the response does not wait on the embedding provider and `qdrant` is `"queued"` (`"unconfigured"` without Qdrant). Until the worker is done, semantic recall cannot find the new memories and `/health` reports `drift_detected`. A server without that worker, such as a WSGI server that imports `app:app`, embeds before it responds, as with `"sync_embeddings": true`.
  - `"sync_embeddings": true` generates and upserts vectors before responding (still after the graph write). Benchmark ingestion uses it because it snapshots or evaluates immediately afterwards. `qdrant` is then `"stored (N)"`, `"stored (N), queued (M)"`, `"queued"` or `"queued (fallback)"`.
  - Ordering: in the default path, enrichment is enqueued at the same time as the embedding queue, and waits up to `ENRICHMENT_EMBEDDING_WAIT_SECONDS` for a memory's pending vector. If that wait times out or is disabled, semantic neighbor links (`SIMILAR_TO`) may be missing. With `sync_embeddings: true`, enrichment is queued after vectors are stored, except for any `queued (fallback)` vectors. Sync mode also embeds without re-checking content after the upsert, so it assumes a single writer; a concurrent `PATCH` to the same memory during embedding can leave a stale vector until the next sync check. A `DELETE` during embedding can leave the vector of the deleted memory behind.

- GET `/memory/{id}`
  - Response: `{ "status": "success", "memory": { ... } }`
  - Errors: `404` if memory is missing, `500` on query failure, `503` if graph database is unavailable.

- PATCH `/memory/{id}`
  - `content`, when provided, must be a non-empty string no longer than `MEMORY_CONTENT_HARD_LIMIT`. Invalid content returns `400` and leaves the memory unchanged.
  - Body: any subset of fields (`content`, `tags`, `importance`, `type`, `confidence`, `timestamp`, `metadata`)
  - `importance` and `confidence` must be numbers between 0 and 1. Numeric strings are converted to numbers, as in POST.
  - `updated_at` is set to the current time unless the body sends one (`400` if it is invalid); `timestamp` and `last_accessed` keep their values.
  - Response: `{ "status": "success", "memory_id": "..." }`

- DELETE `/memory/{id}`
  - Response: `{ "status": "success", "memory_id": "..." }`

- GET `/memory/by-tag?tags=foo&tags=bar&limit=20&offset=0`
  - Response: `{ "status": "success", "tags": ["foo","bar"], "count": N, "limit": 20, "offset": 0, "has_more": false, "memories": [...] }`

- DELETE `/memory/by-tag?tags=foo&tags=bar`
  - Response: `{ "status": "success", "tags": ["foo","bar"], "deleted_count": N }`

- POST `/associate`
  - Body: `{ "memory1_id": "...", "memory2_id": "...", "type": "RELATES_TO", "strength": 0.9 }`
  - Batch body: `{ "associations": [{ "memory1_id": "...", "memory2_id": "...", "type": "RELATES_TO", "strength": 0.9 }] }` (max 500)
  - Single response: `{ "status": "success", ... }`
  - Batch response: `{ "status": "success"|"partial_success", "created_count": C, "failed_count": F, "succeeded": [...], "failed": [...], "summary": "C/M associations created successfully" }`
  - Batch requests return `201` when every item succeeds and `207` when one or more items fail validation or reference missing memories.
  - `type` accepts only the 11 authorable semantic relationship types. System-generated labels such as `SIMILAR_TO`, `PRECEDED_BY`, and `DISCOVERED` are readable/filterable but cannot be created via this endpoint.

Recall

- GET `/recall`
  - **Basic parameters**: `query`, `limit`, `tags`, `exclude_tags`, `tag_mode` (any|all), `tag_match` (prefix|exact, default prefix), `time_query` (e.g. "last week"), `start`, `end`, `embedding`
    - `limit` - Maximum total results returned, including expanded memories. Eligible expansions compete with seeds under the requested ordering and priority rules.
    - `exclude_tags` - Comma-separated list or multiple params to exclude memories containing ANY of these tags. Supports both exact and prefix matching (independent of `tag_match`). Example: `exclude_tags=conversation_5` or `exclude_tags=temp,draft`
  - **Tag semantics** (per retrieval path):
    - `tags` is a **hard scope filter** on the vector, keyword, metadata-sidecar, and tag-only fallback paths: memories without a matching tag are excluded *before* scoring.
    - Graph/entity **expansion bypasses the tag scope by default**; pass `expand_respect_tags=true` to keep expanded results inside the scope. With a tag or exclusion filter, this also checks inline related-memory payloads against the authoritative target: out-of-scope or unverifiable targets retain only their ID and edge provenance. Inline payload checks apply even when expansion is off.
    - `context_tags` is the **soft-boost** channel: it raises matching results' scores without excluding anything.
    - Within the tag-scoped pool, query-independent score components (importance, confidence, recency, tag overlap) can be ramped down for results with little topical evidence via the `RECALL_RELEVANCE_GATE` env var (default `0.0` = off; see ENVIRONMENT_VARIABLES.md).
    - `scope_fallback` (boolean, default `false`) - When tag-scoped results come up short of `limit` and a text/semantic query is present, fill the remaining slots from an *unscoped* vector search. Fills are appended after all scoped results (never interleaved with or displacing them) and each carries `"outside_tag_scope": true`. Fills get filter parity with the scoped path: `exclude_tags`, time filters, `min_score`, and current-state filtering (payload-level reasons plus graph-edge supersession) all still apply — only the tags scope is lifted. Candidates whose tags match the request's `tags` are never returned as fills: they are in-scope by definition (already returned, or dropped by a score filter) and are not resurrected.
  - **Ordering**: `sort` (or `order_by`) supports:
    - `score` (default) - hybrid relevance/importance ranking; exact score ties order newest-first
    - `time_desc` / `time_asc` - chronological ordering by `updated_at`/`timestamp` within the filter window (use for "what happened since X")
    - `updated_desc` / `updated_asc` - explicit alias (same ordering key as time\_\*)
  - **Recency bias**: `recency_bias=auto|on|off` (default from `RECALL_RECENCY_BIAS` env, ships `off`) - relative-recency re-rank for score ordering: candidate timestamps are min-max normalized across the result set and `SEARCH_WEIGHT_TEMPORAL × relative_recency` is added to each final score, so the newest version of a conflicting fact can outrank an older, heavier one. `auto` activates only when the query expresses temporal intent ("latest", "current", "what changed", ...). The response echoes `"recency_bias": "on"` whenever the mode activated for the request (`on`, or `auto` with temporal intent on a score-sorted, non-empty result set) — even if the re-rank was a no-op; results carry a `temporal` score component only when the re-rank actually adjusted scores (zero timestamp spread or zero `SEARCH_WEIGHT_TEMPORAL` echoes the flag without adding the component).
  - **State filtering**:
    - `state_mode=current|history` controls whether recall returns only currently valid state or full state history. Default: `current`.
    - `current` is equivalent to `current_only=true`: suppresses memories that are expired, not yet valid, archived, or invalidated/evolved by active replacements. Supersession chains (`INVALIDATED_BY`/`EVOLVED_INTO`) are resolved to their *head* — A→B→C surfaces C — bounded at 5 hops and cycle-safe; the surfaced head's `state_replaces`/`relations[].from` provenance still points at the originally suppressed memory.
    - `history` is equivalent to `current_only=false`: returns stale and future state when it matches the query/filter.
    - In `current` mode, inline `relations[].memory` payloads follow the same lifecycle rules. Obsolete or unverifiable targets retain only their `id`; edge type, strength, and provenance remain available. Use `history` mode to retrieve historical inline content.
    - `current_only` remains supported for backward compatibility and wins over `state_mode` when both resolve to a value. A malformed `state_mode` is still rejected with `400` even when `current_only` is supplied — the value is validated before precedence is applied.
    - `state_debug=true` includes suppression/replacement details in `state_filter`.
  - **Context hints** include `context`, `language`, `active_path`, `context_tags`, `context_types` and `priority_ids`. Free-text searches do not activate coding-style priority. For a coding task, send `language=go` or `active_path=src/main.go` to prioritize relevant coding preferences. Explicit language takes precedence over a language in `context`, then the file extension. A question like “Where should I go?” runs as an ordinary search.
  - **Metadata sidecar search**: Text queries can admit bounded metadata candidates when the query strongly matches whitelisted metadata values. This is enabled by default and controlled by `RECALL_METADATA_SEARCH_ENABLED`; no extra request parameter is required.
  - **Graph expansion**:
    - `expand_relations` - Follow graph edges from seed results to related memories
    - `expand_entities` - Multi-hop reasoning via entity tags (finds "Amanda → Rachel" then "Rachel's job")
    - `relation_limit` - Max relations per seed (default: 5)
    - `expansion_limit` - Total max expanded memories (default: 25)
  - **Expansion filtering** (reduce noise in expanded results):
    - `expand_min_importance` - Minimum importance (0-1) for expanded memories. Seed results are never filtered, only expanded ones. Recommended: 0.3-0.5 for broad context, 0.6+ for focused results.
    - `expand_min_strength` - Minimum relation strength (0-1) to traverse during graph expansion. Only edges above this threshold are followed. Recommended: 0.3 for exploratory, 0.6+ for high-confidence connections.
  - Response: `{ "status": "success", "results": [...], "count": M, "state_mode": "current", "context_priority": {...} }`
  - Echoed filters (for debugging): `tags`, `exclude_tags`, `tag_mode`, `tag_match`
  - `score_weights` lists the weights in effect on this server (the `SEARCH_WEIGHT_*` settings), under the same keys as `score_components`. A result's `final_score` is the sum of `weight × component` over these keys, plus the `context` and `entity_expansion` components, which are already in score units. `temporal` is only present in a result's components when recency bias adjusted its score. Other components, such as `evidence` and `relevance_gated`, are not part of the sum.
  - When `tags` were passed, the response includes scope diagnostics: `tag_scope: { "filtered": true, "pool_size_hint": <int|null>, "gated_low_evidence": <int> }` — `pool_size_hint` is the post-tag-filter, pre-limit vector candidate count (null when no semantic query ran, e.g. tag-only recall), and `gated_low_evidence` counts returned results whose score components were ramped down by `RECALL_RELEVANCE_GATE`. Note the hint is capped by the vector fetch limit and sums per-query counts when the request decomposes into multiple queries (`queries[]`/`auto_decompose`), so the same memory can be counted more than once — treat it as a rough pool-size signal, not an exact count. `scope_fallback: true` is echoed when the fallback ran.
  - Echoed state: `state_mode` always reflects the resolved mode after `current_only` precedence. When current-state filtering runs, `state_filter` may include suppressed and replacement IDs, including `INVALIDATED_BY`, `EVOLVED_INTO`, and `CONTRADICTS` handling details when `state_debug=true`.
  - When `expand_entities=true`: includes `entity_expansion: { enabled, expanded_count, candidate_count, entities_found }`
  - When `expand_relations=true`: includes `expansion: { enabled, seed_count, expanded_count, candidate_count, relation_limit }`
  - `expanded_count` counts expansion results returned after filtering and the total limit; `candidate_count` counts generated expansion candidates before those steps.

**Expansion Filtering Example:**

```bash
# Get architecture decisions with related context, but filter out low-importance noise
GET /recall?query=database%20architecture&expand_relations=true&expand_min_importance=0.5&expand_min_strength=0.3
```

**Exclude Tags Example:**

```bash
# Get long-term memories from all conversations EXCEPT the current one
GET /recall?tags=user_1&exclude_tags=conversation_5&limit=3

# Exclude multiple conversations
GET /recall?tags=user_1&exclude_tags=conversation_5,conversation_6&limit=5

# Exclude temporary/draft memories
GET /recall?query=project%20plan&exclude_tags=temp,draft&limit=10
```

**Current-State Recall Examples:**

```bash
# Default: return active/current state only
GET /recall?query=current%20project%20plan

# Historical audit: include expired, future, invalidated, and evolved facts
GET /recall?query=project%20plan&state_mode=history
```

- GET `/memories/{id}/related`
  - Query: `relationship_types`, `max_depth` (1..3), `limit` (<=200)
  - Default traversal uses the 11 authorable semantic relationship types.
  - Explicit opt-ins may include `SIMILAR_TO`, `PRECEDED_BY`, and `DISCOVERED`.
  - Response: `{ "status": "success", "related_memories": [...] }`

- GET `/startup-recall`
  - Returns critical lessons and system rules.

- GET `/analyze`
  - Returns analytics (type counts, preferences, temporal insights, entities, confidence distribution).

Enrichment

Background and JIT enrichment merge derived tags and metadata into the latest stored
memory using an atomic graph comparison, so a concurrent PATCH does not lose caller
fields. A content edit during extraction cancels the stale result; background
enrichment reports a retryable conflict and JIT skips that write. Qdrant updates
touch only derived metadata keys and guard tag replacement against the source tags.
Background relationship mutations are planned before the content/timestamp comparison. The
source guard, relationship mutations, derived graph fields and completion flag then
commit in one graph query, so a PATCH cannot interleave between them. A planned
neighbor disappearing before commit is skipped without dropping the source row.
Temporal counts and pattern observation/confidence
increments represent unique per-memory evidence, so retries and forced reprocessing
do not inflate them. A content or timestamp edit before commit rejects the obsolete plan.
Graph and vector writes remain separate: a content edit after the graph commit can
leave derived entity/enrichment metadata stale in Qdrant until payload repair or
re-embedding, but does not replace the caller's content, tags or unrelated metadata
keys.
The remaining cross-store consistency work is tracked in [#270](https://github.com/verygoodplugins/automem/issues/270).

- GET `/enrichment/status`
  - Response: queue size, inflight/pending, stats, plus a `classification` block with type-classification counters (`llm_attempts`, `llm_successes`, `fallbacks`, `pattern_classifications`, `last_error`, `last_error_at`) for monitoring LLM-classification fallback rate, and a `circuit` block with `open`, `circuit_open_skips`, and `recoveries` for monitoring quota-circuit state.

- POST `/enrichment/reprocess`
  - Body: `{ "ids": ["..."] }` or query `?ids=a,b,c`
  - Response: `{ "status": "queued", "count": N }`

Admin

- GET `/backup`
  - Headers: requires `X-Admin-Token: <ADMIN_API_TOKEN>` or `X-Admin-Api-Key: <ADMIN_API_TOKEN>`.
  - Query: optional `include=falkordb,qdrant`; defaults to both. Use `include=falkordb` or `include=qdrant` for a partial export.
  - Response: binary `application/gzip` attachment named `automem-backup-<timestamp>.tar.gz`.
  - Archive contents are restore-compatible: `falkordb/falkordb_<timestamp>.json.gz` and/or `qdrant/qdrant_<timestamp>.json.gz`.
  - Example: `curl -H "X-Admin-Token: $ADMIN_API_TOKEN" "$AUTOMEM_API_URL/backup" -o snapshot.tar.gz`

- POST `/admin/reembed`
  - Headers: requires both API and Admin tokens.
  - Body: `{ "batch_size": 32, "limit": 100, "force": false }`
  - Embeds the memories again, the newest first, and replaces their points. `limit` stops after that many of the newest ones; leave it out to cover all of them. This includes memories whose vector is already right, so each one costs an embedding, with or without `force`.
  - Response: `{ "status": "complete", "processed": N, "failed": K, "total": T }`, sent when the last batch is done. For a large collection that can take many minutes. `failed_ids` lists up to 10 memories that failed.

Consolidation

The decay step in `decay` and `full` runs reads eligible memories in pages, including collections above FalkorDB's result limit. It checks the number read against the initial count before writing scores. If the count changes during the scan, `consolidation.success` can be `false` with an incomplete scan error. Retry when the collection is stable. Use `dry_run` to check `consolidation.steps.decay.processed` without updating scores.

Decay scores all eligible memories in FalkorDB. It skips Qdrant updates for types in `RECALL_EXCLUDED_TYPES` (by default, `MetaPattern`). These skips do not count as failures.

The decay result also includes `vector_sync_failures`, the number of Qdrant score updates that raised an error. Graph updates continue if a vector write fails. A zero count does not verify that every point exists, and a dry run makes no vector writes.

The creative step in `creative` and `full` runs infers only `DISCOVERED` relationships. It skips pairs of decisions and pairs without comparable embeddings. To record a known conflict, supply `CONTRADICTS` explicitly when associating the memories. Existing relationships are unaffected by this change.

- POST `/consolidate`
  - Body: `{ "mode": "full"|"decay"|"creative"|"cluster"|"forget", "dry_run": true }`
  - Response: `{ "status": "success", "consolidation": {...} }`
  - Returns `409` with `{ "error": ..., "active_run": {...} }` if a run started through this endpoint is still in flight, instead of starting a second run.

- GET `/consolidate/status`
  - Response: `{ "status": "success", "next_runs": {...}, "history": [...], "active_run": null | {"run_id", "mode", "dry_run", "started_at"} }`

Stream

- GET `/stream`
  - Authenticated SSE feed of in-process memory operations. Each event is `data: {json}` with `{ "type", "timestamp", "data" }`. Keepalive comments (`: keepalive`) are sent every 30 seconds.
  - Event types:
    - `memory.store` — single store (`id`, `content_preview`, `type`, `importance`, `tags`, `size_bytes`, `elapsed_ms`, `count: 1`) or batch store (`count`, `ids`, `content_preview`, `elapsed_ms`)
    - `memory.recall` — ranked recall (`query`, `limit`, `result_count`, `result_ids`, `elapsed_ms`, `tags`). `result_ids` lists the returned memories in rank order, up to 25; `result_count` is always the full total
    - `memory.update` — patch (`id`, `content_preview`, `type`, `importance`, `tags`, `fields`)
    - `memory.delete` — single delete (`id`, `count: 1`) or bulk-by-tag (`count`, `tags`)
    - `memory.associate` — single edge (`memory1_id`, `memory2_id`, `relation_type`, `strength`, `count: 1`) or batch (`count`, `failed_count`, `relation_types`)
    - `enrichment.start` / `enrichment.complete` / `enrichment.failed`
    - `consolidation.run`
  - Failed validation (`4xx`) does not emit. Watch with `python scripts/automem_watch.py --url … --token …`; see the [scripts catalog](../scripts/README.md#operations-and-maintenance) for its usage and safety notes.

- GET `/stream/status`
  - Response: `{ "subscribers": N }`

Notes

- Inclusion tag matching (`tags`) supports exact and prefix semantics; vector searches are filtered by tag conditions when provided. Inclusion prefix matching follows hierarchy segments separated by `:` or `/`: `auth/login` matches `auth:login:password`, while `auth` does not match `auth-login`. Exact matching retains delimiter spelling (`auth/login` and `auth:login` are distinct exact tags).
- Legacy graph nodes without `tag_prefixes` retain a hierarchy-aware fallback. Legacy Qdrant points require their prefix payload to be backfilled for vector prefix filtering: run `python scripts/backfill_tag_prefixes.py --dry-run`, review the changes, then run without `--dry-run` against the intended graph and Qdrant collection. Use `--force-qdrant` if graph prefixes already exist but vector payloads need repair. No backfill runs automatically.
- Exclusion filtering (`exclude_tags`) removes any memory containing ANY of the excluded tags. Exclusions retain raw string-prefix matching regardless of `tag_match`: `exclude_tags=auth` removes both `auth:login` and `auth-login`, and slash/colon spelling is not normalized for exclusions.
- Time filtering accepts ISO timestamps (`start`, `end`) or a natural expression via `time_query`.
- Context hints boost matching preferences (e.g., Python coding style) and guarantee at least one anchor memory when applicable; responses echo what was applied via `context_priority`.

Operational logging

- Application events such as `memory_stored`, `batch_stored` and `recall_complete`
  append JSON fields to the existing timestamp/level/logger/message format.
  Fields include counts, latency and storage status; recall query text is omitted.
- Werkzeug access logs redact URL query strings while retaining request methods,
  paths, protocols and response statuses. Vector-search debug logs omit query text.
- Records without extra fields keep the plain format. Unsupported extra values
  use placeholders, and exception logs retain their tracebacks.
