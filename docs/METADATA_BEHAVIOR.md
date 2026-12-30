# Metadata Behavior

This document describes the current end-to-end behavior of the `metadata` object
on memories. It is intentionally a product/runtime spec, not an experiment note.

## Storage

- `POST /memory` accepts `metadata` only when it is a JSON object. Missing
  metadata is stored as `{}`; non-object metadata is rejected with `400`.
- FalkorDB stores metadata as a JSON string on `m.metadata`.
- Qdrant stores metadata as a parsed object in the point payload.
- If server-side content summarization runs, the original content audit fields
  are added to metadata: `original_content`, `was_summarized`, and
  `original_length`.
- Metadata is not included in the primary content embedding. The stored vector
  remains an embedding of the memory content.

## Recall Response Shape

- Recall results include parsed `memory.metadata` when the graph or Qdrant
  payload provides it, along with `updated_at` and `last_accessed` timestamps;
  malformed graph metadata is treated as an empty or raw parsed value depending
  on the caller path.
- The MCP server's `json` recall format passes the raw response through, so it
  exposes the full metadata object. The MCP `detailed` format renders a
  full `Metadata:` line as single-line JSON plus an `Updated:` line when
  present, and omits the metadata line entirely for empty or missing metadata.
  The `text` and `items` formats do not include metadata.
- Final scoring can use metadata terms as weak evidence for candidates that are
  already present from another channel.

## Search

- Metadata search is an additive `/recall` candidate channel. It does not change
  the HTTP API and does not require a user-visible metadata mode.
- The sidecar channel is enabled by default with
  `RECALL_METADATA_SEARCH_ENABLED=true`. Set it to `false`, `0`, or `no` to
  restore baseline behavior without metadata-sidecar candidates.
- Metadata search runs only for text queries and is bounded to a small candidate
  budget. Results are deduplicated against vector and keyword candidates before
  final ranking.
- Candidate admission requires value evidence against whitelisted metadata
  fields. Field words such as `repo` or `source agent` are scoring context, not a
  hard trigger.
- Searchable metadata fields are `source`, `source_agent`, `source_agents`,
  `repo`, `project`, `tool`, `surface`, `applies_to`, `trigger`, `provider`,
  `model`, and structured `entities`.
- Structured `entities` are searched only when the query has entity-field
  context. Enrichment-generated entities are often derived from content, so they
  are not used as a general hidden-metadata sidecar signal.
- Entity people are excluded from metadata sidecar search by default to avoid
  noisy personal-name matching even when entity-field context is present.
- The sidecar skips `original_content`, `enrichment`, `semantic_neighbors`,
  `patterns_detected`, dict-valued non-entity fields, long strings, large arrays,
  and unstructured entity lists.
- Tag filters, exclude-tag filters, time windows, archive state, and current
  state suppression still apply to metadata candidates.
- Metadata candidates expose `match_type: "metadata"` and populate
  `score_components.metadata`.

When a metadata scan runs alongside vector search, AutoMem scores the
prefetched metadata before loading full records. It rechecks every candidate
in one read, including misses that could have changed during vector search.
If a candidate disappeared, changed identity or metadata, was updated or
archived, or the read failed, AutoMem repeats the search on current data.

## Update

- `PATCH /memory/{id}` preserves existing metadata when the request omits the
  `metadata` field.
- When a patch includes `metadata`, the provided object replaces the previous
  metadata object. There is no deep merge for arbitrary user metadata today.
- If content changes, the vector is regenerated from the new content only. If
  content is unchanged, the existing vector is preserved while Qdrant payload
  metadata is refreshed.

## Enrichment

- Async and just-in-time enrichment parse existing metadata and merge generated
  entity data into `metadata.entities`.
- Enrichment also writes operational details under `metadata.enrichment`,
  including `content_hash`, the fingerprint of the content it was derived from.
- Every full Qdrant payload carries an indexed `content_hash`
  (`sha256:` + hex digest of `content`). Enrichment's Qdrant writes filter on it,
  so if a content PATCH lands while enrichment runs, the derived metadata is
  skipped instead of attached to the newer content.
- A PATCH that changes `content` drops `metadata.entities`, `metadata.enrichment`,
  the `entity:` tags derived from those entities (unless the PATCH sends `tags`),
  and the graph `summary`, `enriched`, `enriched_at` and `processed` fields, then
  queues enrichment once for the new text. PATCHes that leave `content` unchanged
  keep all of these.
- Enrichment can add entity tags and tag prefixes, but metadata sidecar search
  does not depend on those generated tags.

## Consolidation

- Decay updates `relevance_score`; forget may archive or delete memories and
  sync those state changes to Qdrant.
- Creative consolidation adds graph relationships. Identity consolidation
  deduplicates Entity nodes and can synthesize entity identity summaries.
- Cluster consolidation may create `MetaMemory` nodes and `SUMMARIZES`
  relationships.
- Current consolidation does not merge two ordinary memory records into one
  replacement record, so there is no general-purpose memory-metadata merge policy
  yet. If future consolidation introduces memory merging, provenance fields such
  as `source_agents` should be merged intentionally rather than overwritten.

## Optional metadata index

Set `RECALL_METADATA_INDEX=shadow` and restart the API to evaluate indexed
lookup while the scan still supplies all answers. Keep metadata search enabled.
The default is `off`. Unrecognized values also use the scan.
For the Compose development stack, put the setting in `.env.bench` and
recreate the API container with `docker compose up -d --force-recreate flask-api`.
Compose reads these overrides from the service's `env_file`.

The index stores normalized whole words from the same metadata values that
the scorer accepts. It skips keys, arbitrary fields, original content,
enrichment, semantic neighbors and people extracted from content. Other entity
values still require an explicit entity query to score. For example, searching
for “semantic” can find a project named “semantic” without pulling every record
that has a `semantic_neighbors` key into the candidate pool.

The graph still checks substrings against the original JSON and applies the
same filters, ordering and limit. The index can free up slots in the bounded
pool for matches previously crowded out by ignored fields. It looks up all
eligible query terms, including terms beyond the 12 used for substring
checks. The scorer can use those later terms. Records over 32,768 characters
or 2,048 distinct indexed words are always rechecked.

### Rollout

1. For a rolling upgrade, first set `RECALL_METADATA_INDEX=off`. Deploy v2
   to all readers and writers and drain older processes before starting
   `shadow`. A v1 reader does not hide the v2 property. In `shadow` and
   `on`, the API starts a background backfill in batches of 64. Each batch
   checks the source metadata again before committing. A restart picks up
   missing fields. The backfill uses a range index on
   `Memory.id` and creates it if needed. The full-text index uses the
   dedicated `MemoryMetadataValuesV2` label. The backfill replaces derived
   `metadata_grams_v1` data with `metadata_values_v2` and leaves the original
   JSON intact. The old index definition remains available for rollback.
   A compatibility marker in the old field makes v1 readers recheck these
   records. If a v1 API writer replaces or clears that marker, v2 scans until
   the next backfill. Finish upgrading all writers before switching to `on`.
2. Watch for `metadata_index backfilled` or `backfill_error`. Compare graph
   memory, write latency and recall latency before and after the build.
   The derived property adds memory and write overhead. Size depends on
   metadata variety and length.
3. In `shadow`, each worker samples 10% of metadata searches and admits one
   comparison at a time. Busy workers drop samples. Logs identify the path,
   read mode, scan and index lookup times in milliseconds, and match counts.
   `stage=ranked` compares ordered metadata IDs and scores after filtering,
   vector upgrades and limits, before fusion with other recall sources.
   `path=different` with `lost=0` means the index retained every scan hit.
   `added` counts new IDs. Both counts can be zero if order or scores change.
   Logs omit queries, IDs and metadata. A write between reads can cause a
   difference. Reproduce unexplained differences on an unchanged graph.
4. Only consider `on` after measuring representative traffic, including broad
   searches, and resolving any unexplained mismatches. The lookup checks index
   status and missing fields on every attempt. A build in progress, an
   unavailable or incomplete index, an error, more than 64 value terms,
   a term outside 3–64 ASCII alphanumeric characters or a tie in the ordered
   pool uses the scan.
   Eligibility checks add latency. Selective searches benefit most.
5. Roll back indexed reads by setting `off` and restarting the current binary. The existing graph index and
   stored projections remain in place. Writes while disabled clear the affected
   projection. Restart in `shadow` to fill gaps after a restore or a failed build.

API saves, patches, batch writes and enrichment update the internal
`metadata_values_v2` property with the metadata. Backups and public memory
objects omit both versions. Run restore, recovery and repair tools with the same setting.
Direct database writers and older binaries must clear both properties in
the same transaction as a metadata edit. Before rolling back to a v1 binary,
stop v2 writers and remove the v2 property and marker from all memories
before serving traffic on v1. Rebuild in shadow after upgrading again. The missing-field check cannot detect an
out-of-band change that leaves an old nonempty projection intact.
