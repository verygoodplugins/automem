# Environment Variables Reference

Complete reference for all AutoMem environment variables.

## Quick Start

```bash
# Copy example and customize
cp .env.example .env
nano .env
```

---

## Required Variables

### Core Services

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `FALKORDB_HOST` | FalkorDB hostname | `localhost` | `falkordb.railway.internal` |
| `FALKORDB_PORT` | FalkorDB port | `6379` | `6379` |
| `FALKORDB_PASSWORD` | FalkorDB password (optional). With Docker Compose, setting it also makes the bundled FalkorDB require it. It can't contain spaces. | - | `yourSecurePassword123` |
| `FALKORDB_GRAPH` | Graph database name | `memories` | `memories` |

### Local Docker Compose host ports

These variables affect host-side port publishing in `docker-compose.yml`, not
connections between the Compose services.

| Variable | Description | Default |
|----------|-------------|---------|
| `AUTOMEM_API_BIND_ADDRESS` | Host address for the API | `127.0.0.1` |
| `AUTOMEM_API_HOST_PORT` | Port number only, mapped to container port 8001 | `8001` |
| `AUTOMEM_DB_BIND_ADDRESS` | Host address for FalkorDB, its browser, and Qdrant | `127.0.0.1` |
| `FALKORDB_HOST_PORT` | FalkorDB host port | `6379` |
| `FALKORDB_BROWSER_HOST_PORT` | FalkorDB browser host port | `3000` |
| `QDRANT_HOST_PORT` | Qdrant HTTP host port | `6333` |
| `QDRANT_GRPC_HOST_PORT` | Qdrant gRPC host port | `6334` |

Unset or empty values use the defaults above. If you previously included an IP
address in `AUTOMEM_API_HOST_PORT`, [split the address and port before upgrading](../INSTALLATION.md#docker-compose-local).

To serve other machines, set
`AUTOMEM_API_BIND_ADDRESS` to a specific host IP and keep the databases on
loopback. For IPv6, use brackets around the address, such as `[::1]`.
`0.0.0.0` publishes the selected service group on all IPv4 interfaces.

Before publishing the API beyond localhost, configure network access controls
and replace both development credentials. When `AUTOMEM_API_TOKEN` or
`ADMIN_API_TOKEN` is missing or empty, local Compose uses `test-token` or
`test-admin-token`, respectively.
See [Docker Compose setup](../INSTALLATION.md#docker-compose-local) for how to
apply a changed binding to an existing installation.

### Authentication

| Variable | Description | Required | Example |
|----------|-------------|----------|---------|
| `AUTOMEM_API_TOKEN` | API authentication token | ✅ Yes | Generate: `openssl rand -hex 32` |
| `ADMIN_API_TOKEN` | Admin endpoint token | ✅ Yes | Generate: `openssl rand -hex 32` |

**⚠️ Important: Admin Endpoints Require BOTH Tokens**

Admin endpoints (like `/enrichment/reprocess`, `/admin/reembed`) require **two-level authentication**:

1. **`Authorization: Bearer <AUTOMEM_API_TOKEN>`** - For general API access
2. **`X-Admin-Token: <ADMIN_API_TOKEN>`** - For admin-level operations

Example:
```bash
curl -X POST \
  -H "Authorization: Bearer ${AUTOMEM_API_TOKEN}" \
  -H "X-Admin-Token: ${ADMIN_API_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"ids": ["memory-id"]}' \
  https://automem.up.railway.app/enrichment/reprocess
```

### Embedding Providers

AutoMem supports five embedding backends with automatic fallback.

| Variable | Description | Default | Options |
|----------|-------------|---------|---------|
| `EMBEDDING_PROVIDER` | Embedding backend selection | `auto` | `auto`, `voyage`, `openai`, `local`, `ollama`, `placeholder` |
| `VOYAGE_API_KEY` | Voyage API key (for Voyage provider) | - | `pa-...` |
| `VOYAGE_MODEL` | Voyage embedding model | `voyage-4` | `voyage-4`, `voyage-4-large`, `voyage-4-lite` |
| `VOYAGE_NANO_QUERIES` | Opt into local Voyage 4 Nano query embeddings at Docker build time and runtime. See the deployment notes below. | `0` | `0`, `1` |
| `VOYAGE_INPUT_TYPES` | Voyage `input_type` roles. `query` (default) sends `input_type=query` on recall only and works on existing stores with no re-embed. `off` sends no `input_type`. `both` also embeds stored memories as `document`; switching an existing store to or from `both` requires a full re-embed (`scripts/reembed_embeddings.py`) | `query` | `query`, `off`, `both` |
| `VOYAGE_MAX_RETRIES` | Retries after the first Voyage request for 429, 5xx, and network errors | `2` | `0`, `2`, `4` |
| `VOYAGE_RETRY_MAX_DELAY_SECONDS` | Cap on any single Voyage wait: a `Retry-After` value, a backoff step, or the shared 429 cooldown | `30` | `10`, `30`, `60` |
| `VOYAGE_MAX_RETRY_WAIT_SECONDS` | Seconds each Voyage batch request (up to 128 texts per request) may spend waiting on cooldown, pacing, and backoff before it fails (background embedding, re-embedding, batch store). Larger inputs get one budget per request (a 500-memory `sync_embeddings` store makes four); keep it above `VOYAGE_RETRY_MAX_DELAY_SECONDS`, otherwise bulk re-embedding fails batch after batch during a long cooldown | `35` | `20`, `35`, `60` |
| `VOYAGE_QUERY_MAX_RETRY_WAIT_SECONDS` | Wait budget for single-text calls (recall queries, `PATCH /memory/<id>`, and the one-by-one fallback for a failed batch), so they fail fast instead of blocking a request thread | `3` | `0`, `3`, `10` |
| `VOYAGE_REQUESTS_PER_MINUTE` | Optional process-wide pacing for all Voyage requests; `0` disables it. The gap between requests is `60 / value` seconds, and a call that would wait longer than its budget for its turn fails. With the default budgets use at least `20`: below that, recall queries can fail, and one text that Voyage refuses can leave the rest of its background batch without vectors, because the one-by-one fallback cannot wait for its turn | `0` | `0`, `60`, `300` |
| `OPENAI_API_KEY` | API key (OpenAI or compatible provider) | - | `sk-proj-...` |
| `OPENAI_BASE_URL` | Custom base URL for OpenAI-compatible APIs (embeddings and classification/enrichment LLM calls) | - | `https://openrouter.ai/api/v1` |
| `OLLAMA_BASE_URL` | Ollama API base URL | `http://localhost:11434` | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama embedding model | `nomic-embed-text` | `nomic-embed-text` |
| `OLLAMA_TIMEOUT` | Ollama request timeout (seconds) | `30` | `10`, `30`, `60` |
| `OLLAMA_MAX_RETRIES` | Ollama retry count | `2` | `0`, `1`, `2` |

**Provider Options:**
- `auto` (default): Try Voyage → OpenAI → Ollama (if configured) → FastEmbed local model → Placeholder
- `voyage`: Use Voyage API only (requires `VOYAGE_API_KEY`)
- `openai`: Use OpenAI API only (requires `OPENAI_API_KEY`)
- `local`: Use FastEmbed local model only
- `ollama`: Use Ollama only (requires `OLLAMA_BASE_URL` and a pulled model)
- `placeholder`: Use hash-based embeddings (no semantic search)

For new cloud deployments, configure Voyage and leave automatic fallback enabled:

```bash
EMBEDDING_PROVIDER=auto
VOYAGE_API_KEY=pa-...
VOYAGE_MODEL=voyage-4
VECTOR_SIZE=1024
```

With `auto`, Ollama is attempted only when `OLLAMA_BASE_URL` or `OLLAMA_MODEL` is explicitly configured. FastEmbed is the final usable embedding fallback; do not rely on it as a cloud default.

**FastEmbed (local/self-hosted only):**
- Models: `BAAI/bge-small-en-v1.5` (384d), `BAAI/bge-base-en-v1.5` (768d), `BAAI/bge-large-en-v1.5` (1024d)
- Size: ~67MB / ~210MB / ~1.2GB (cached to `~/.config/automem/models/`)
- No API key or internet required after first download
- Good semantic quality, faster than API calls
- Recommended: pin `onnxruntime<1.20` with `fastembed` 0.4.x to avoid runtime issues
- Docker: persist model cache with a volume (see docker-compose.yml)
- Ensure `VECTOR_SIZE` equals the selected model's dimension (default 768)
- The 1024d fallback can add roughly 4 GB RSS in a cloud container. On Railway or another managed host, that materially raises the hosting bill; use Voyage instead unless you are intentionally self-hosting FastEmbed.

**Ollama Details:**
- Requires a running Ollama server (default `http://localhost:11434`)
- Pull the embedding model before use: `ollama pull nomic-embed-text`
- Embedding dimensions vary by model; set `VECTOR_SIZE` to match the model output
- For `auto` mode, Ollama is only attempted if `OLLAMA_BASE_URL` or `OLLAMA_MODEL` is set

For a local/self-hosted multilingual option, run [BGE-M3 on Ollama](https://ollama.com/library/bge-m3):

```bash
ollama pull bge-m3

EMBEDDING_PROVIDER=ollama
OLLAMA_MODEL=bge-m3
VECTOR_SIZE=1024
```

Set `OLLAMA_BASE_URL` when the Ollama server is not at `http://localhost:11434`. BGE-M3 is documented through Ollama; it is not a FastEmbed option in this project.

**Voyage Details:**
- Requires `VOYAGE_API_KEY`
- Optional model override via `VOYAGE_MODEL` (default `voyage-4`)
- Recall queries are embedded with `input_type=query` by default (`VOYAGE_INPUT_TYPES=query`); stored memories stay untyped, so existing stores need no re-embed. Set `VOYAGE_INPUT_TYPES=off` to restore untyped queries
- For an existing 1,024-dimensional Voyage 4 collection, set `VOYAGE_NANO_QUERIES=1` both as a Docker build argument and as an environment variable. On Railway, set the service variable and rebuild. Keep `VOYAGE_MODEL=voyage-4`, `VOYAGE_INPUT_TYPES=query`, and the API key. Writes and backfills still use the hosted API and existing vectors stay in place. Local queries can change result order. Only enable this for an index known to use Voyage 4.
- The opt-in image downloads about 1.4 GB of pinned [ONNX files](https://huggingface.co/onnx-community/voyage-4-nano-ONNX/tree/fb6f32cceb63b6eac92e1fdc08e00d03c41cdf5a), verifies their digests, and runs an inference check. Budget memory per worker process. No Hugging Face code or model download runs at request time.
- The API logs local query duration and hosted fallback. Unavailable models, inference errors, inputs above 2,048 characters or 512 tokens including the [query prompt](https://huggingface.co/MongoDB/voyage-4-nano), and requests beyond three concurrent inferences use hosted Voyage. This setting does not guarantee offline operation. Set it to `0` and restart to restore hosted queries. Rebuild without the flag to remove the model from the image.
- Voyage 4 family supports output dimensions `256`, `512`, `1024`, or `2048`
- Set `VECTOR_SIZE` to one of the supported Voyage dimensions
- Voyage's free tier covers typical AutoMem usage. See the maintained [Voyage pricing page](https://docs.voyageai.com/docs/pricing) for current limits and rates.
- Rate limits: every Voyage call in the process shares one limiter. A 429 starts a cooldown that all callers wait out, using `Retry-After` (seconds or HTTP date) when present and jittered exponential backoff otherwise. A `Retry-After` of `0` or a past date is treated as missing, so the backoff applies. 5xx responses back off per call. A call that would wait longer than its budget fails immediately. HTTP request time does not count toward the budget. Batch requests (background embedding, re-embedding, batch store) use `VOYAGE_MAX_RETRY_WAIT_SECONDS` for each request of up to 128 texts, not for a whole store or run; single-text calls (recall queries, `PATCH /memory/<id>`, and the one-by-one fallback for a failed batch) use `VOYAGE_QUERY_MAX_RETRY_WAIT_SECONDS`. A recall whose query embedding fails this way still returns, but it searches with a placeholder vector, so its semantic matches are not meaningful until the cooldown ends. Set `VOYAGE_REQUESTS_PER_MINUTE` below your Voyage account limit to pace requests before Voyage rejects them.

**OpenAI-Compatible Providers (OpenRouter, LiteLLM, Azure, vLLM, etc.):**

The `openai` provider works with any service that exposes an OpenAI-compatible `/v1/embeddings` endpoint. Set `OPENAI_BASE_URL` to point at the provider and `OPENAI_API_KEY` to your provider's key:

```bash
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-or-v1-your-openrouter-key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL=openai/text-embedding-3-small   # model name varies by provider
VECTOR_SIZE=768                                  # must match the model's output dimension
```

**Important notes for non-OpenAI providers:**
- The `dimensions` parameter (which lets OpenAI truncate embeddings) is **only sent to OpenAI's own API** (`api.openai.com`). For all other base URLs it is omitted because most compatible providers don't support it.
- You **must** set `VECTOR_SIZE` to match the model's native output dimension since dimension truncation is unavailable.
- Model names may differ per provider (e.g. `openai/text-embedding-3-small` on OpenRouter vs `text-embedding-3-small` on OpenAI).

**Additional Configuration:**
| Variable | Description | Default | Notes |
|----------|-------------|---------|-------|
| `AUTOMEM_MODELS_DIR` | Override model cache directory | `~/.config/automem/models/` | Useful in containers |

---

## Embedding Provider Tradeoffs

| Provider | Cost | Pros | Cons | Best for |
|----------|------|------|------|----------|
| Voyage | Free tier for typical usage, then API usage | Recommended default, strong multilingual quality, no model hosting | Requires outbound network and matching `VECTOR_SIZE` | New cloud deployments |
| OpenAI | API usage | OpenAI-compatible API fallback, zero model hosting | Requires outbound network | When Voyage is unavailable or an OpenAI-compatible endpoint is required |
| FastEmbed (local) | Hardware and memory | Offline after first download, consistent latency | 1024d fallback can add roughly 4 GB RSS in cloud containers | Intentional local/self-hosted deployments only |
| Ollama | Hardware-only (CPU/GPU) | Fully local, easy model swapping | Requires running Ollama service, model dims vary | Self-hosted deployments with Ollama already in stack |
| Placeholder | Free | Always available, deterministic | No semantic search quality | Development/testing without vectors |

See [Voyage pricing](https://docs.voyageai.com/docs/pricing) for current free-tier limits and rates rather than relying on fixed pricing in this table.

**Dimension matching tip:** If embeddings fail with a size mismatch, confirm your model's output length and set `VECTOR_SIZE` accordingly. `VECTOR_SIZE_AUTODETECT=true` can adopt an existing collection's dimension for compatibility, but it does not make vectors from different models compatible.

## Hosting Considerations (Railway vs Self-Hosted)

- **Railway / managed PaaS:** Configure Voyage (`VOYAGE_MODEL=voyage-4`, `VECTOR_SIZE=1024`) for new deployments. OpenAI is the API fallback. Do not use FastEmbed as the default fallback: its 1024d model can add roughly 4 GB RSS and materially increase hosting cost. Ollama requires a separately operated service; Railway does not ship it by default.
- **Self-hosted Docker/VPS:** FastEmbed and Ollama are deliberate local options that avoid embedding API usage. Ollama benefits from GPU acceleration if available; otherwise expect higher CPU latency. Ensure the Ollama base URL is reachable from the AutoMem container (`OLLAMA_BASE_URL=http://ollama:11434` in Docker Compose setups).
- **Model-space consistency:** Regardless of host, make sure `VECTOR_SIZE` matches the embedding model output. Changing a provider or model requires a full re-embed even when both models use the same dimension.

## Optional Variables

### Qdrant (Vector Database)

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `QDRANT_URL` | Qdrant endpoint URL (takes precedence over `QDRANT_HOST`) | - | `https://xyz.qdrant.io` |
| `QDRANT_HOST` | Qdrant hostname; auto-constructs `http://<host>:<port>` | - | `qdrant` (Railway) or `localhost` |
| `QDRANT_PORT` | Qdrant port (used with `QDRANT_HOST`) | `6333` | `6333` |
| `QDRANT_API_KEY` | Qdrant API key | - | `your-qdrant-key` |
| `QDRANT_COLLECTION` | Collection used by the API, background workers and consolidation | `memories` | `memories` |
| `QDRANT_ENSURE_PAYLOAD_INDEXES` | Create payload indexes on startup for faster filtered search | `true` | set `false` for read-only Qdrant credentials |
| `VECTOR_SIZE` | Embedding dimension | `1024` | `1024` (voyage-4 or Ollama bge-m3), `3072` (OpenAI large), `768` (truncated OpenAI small) |
| `VECTOR_SIZE_AUTODETECT` | Adopt existing collection dimension instead of failing on mismatch | `true` | `false` to enforce strict matching |

👉 **New to Qdrant?** See the [Qdrant Setup Guide](QDRANT_SETUP.md) for step-by-step instructions on creating a collection with the right settings.

**Connection priority**: `QDRANT_URL` > `QDRANT_HOST`+`QDRANT_PORT`. Use `QDRANT_URL` for Qdrant Cloud (includes `https://`), use `QDRANT_HOST` for self-hosted/Railway internal (simpler, auto-constructs `http://host:port`).

**Notes**:
- Without Qdrant, AutoMem uses deterministic placeholder embeddings (for testing only).
- **Existing deployments on 3072d or 768d**: `VECTOR_SIZE_AUTODETECT=true` (default) automatically adopts the existing collection dimension on startup. This avoids a dimension-startup failure; it does **not** migrate vectors to a new model.
- If Qdrant answers only after startup and its collection has another size than `VECTOR_SIZE`, AutoMem adopts that size then and chooses the embedding provider again in the background, without a restart. Recall and updates wait up to 5 seconds for it. If that takes longer, for example because a local model must be downloaded, recall answers without a useful semantic ranking until the provider is ready. `/health` reports `degraded` in the meantime, and a failed choice is repeated every minute. Memories stored or edited before the provider was ready get their vectors afterwards, unless `SYNC_AUTO_REPAIR=false`.
- To enforce strict matching (fail on mismatch), set `VECTOR_SIZE_AUTODETECT=false`. The default `python app.py` server exits with a clear error message and fix instructions. WSGI servers importing `app:app` validate lazily and return an error when a request first initializes Qdrant.
- When creating a new collection, the configured `VECTOR_SIZE` (default 1024 for voyage-4) is used.
- Changing embedding provider or model always requires a clean collection and a full re-embed, even when the old and new outputs are both 1024d.

#### Self-Hosted Qdrant on Railway

When running Qdrant as a Railway service (instead of Qdrant Cloud), set `QDRANT_HOST=qdrant` on the AutoMem API service. Railway's internal DNS resolves service names automatically.

**Critical**: You must also set `QDRANT__SERVICE__HOST=::` on the **Qdrant service itself**. Railway's internal networking uses IPv6, but Qdrant defaults to binding `0.0.0.0` (IPv4 only). Without this, connections from other Railway services will be refused even though DNS resolves correctly. See [Railway Deployment Guide — Self-Hosted Qdrant](RAILWAY_DEPLOYMENT.md#option-b-self-hosted-qdrant-on-railway) for full setup.

### API Server

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `PORT` | Flask server port | `8001` | ✅ **Yes** (Railway) |

**⚠️ Railway Deployment**: `PORT` **must** be explicitly set to `8001` in Railway. The server falls back to `8001` only when `PORT` is unset, and Railway injects its own `PORT` when you don't set one. The server then listens on that port while other services still call `8001`, so their connections fail.

### Viewer Compatibility

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `ENABLE_GRAPH_VIEWER` | Enable `/viewer/*` compatibility routes | `true` | `true` |
| `GRAPH_VIEWER_URL` | Standalone viewer URL target for redirects/bootstrap | - | `https://automem-graph-viewer.up.railway.app` |
| `VIEWER_ALLOWED_ORIGINS` | Comma-separated CORS allowlist for browser clients | `*` (when unset) | `https://automem-graph-viewer.up.railway.app,https://staging-viewer.example.com` |

**Behavior**:
- AutoMem no longer serves built viewer assets in-process.
- `/viewer` now redirects/bootstraps to `GRAPH_VIEWER_URL` and forwards `server=<automem-origin>`.
- URL hash tokens (for example `#token=...`) stay client-side and are preserved during redirect.
- In production, set `VIEWER_ALLOWED_ORIGINS` explicitly to the standalone viewer domain instead of relying on the unset `*` default.
- The standalone viewer Railway service normally needs no variables; do not set dev-only `VITE_API_TARGET`, unsupported `VITE_BASE`, or obsolete `VITE_ENABLE_HAND_CONTROLS`.
- Local Docker graph inspection uses FalkorDB's built-in browser at `http://localhost:3000` (not `/viewer`).

### MCP Bridge Address

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `AUTOMEM_MCP_URL` | Full public URL of the MCP bridge, reported as `mcp_url` by `GET /health` | - (unset) | `https://your-mcp-bridge.up.railway.app/mcp` |

**Behavior**:
- Set it on the AutoMem API service, not on the bridge. The bridge's own `MCP_PUBLIC_URL` is a different setting: an origin without `/mcp`.
- `/health` needs no authentication, so anyone who can reach the API can read this address. It is unset by default, and `/health` then has no `mcp_url` field.
- The value must use `https`, name a plain host (letters, digits, dots and hyphens, with an optional port) and end in `/mcp`, with no credentials, query or fragment. A trailing slash is removed and the host is reported in lower case. Any other value, including an unfilled placeholder such as `https://<your-mcp-domain>/mcp`, is left out of the response.
- Clients treat the address as a hint. It does not turn the bridge on or change how the bridge authenticates.

### Scripts Only

See the [scripts catalog](../scripts/README.md) for when and how to run the
operational tools that consume these values.

| Variable | Description | Default | Used By |
|----------|-------------|---------|---------|
| `AUTOMEM_API_URL` | AutoMem API endpoint | `http://localhost:8001` | `health_monitor.py` |

**Backward Compatibility**: `MCP_MEMORY_HTTP_ENDPOINT` is deprecated but still supported (falls back to this if `AUTOMEM_API_URL` not set).

### Qdrant Restore Tuning

These options apply only to `scripts/restore_from_backup.py`; they do not reconfigure an existing collection during normal API startup.

| Variable | Description | Default |
|----------|-------------|---------|
| `QDRANT_RESTORE_HNSW_ON_DISK` | Optional boolean that stores the HNSW index on disk when the restore creates the collection | unset |

Use this with `QDRANT_RESTORE_VECTOR_ON_DISK=true` and `QDRANT_RESTORE_ON_DISK_PAYLOAD=true` for a full disk-backed Qdrant migration. The restore process deletes and recreates the selected collection unless run in import mode; see [Monitoring & Backups](MONITORING_AND_BACKUPS.md#api-backup-export) before using it against production.

### Health Monitor

| Variable | Description | Default |
|----------|-------------|---------|
| `HEALTH_MONITOR_WEBHOOK` | Webhook URL for alerts (e.g., Slack) | - |
| `HEALTH_MONITOR_EMAIL` | Email address for alerts | - |
| `HEALTH_MONITOR_DRIFT_THRESHOLD` | Warning threshold (%) | `5` |
| `HEALTH_MONITOR_CRITICAL_THRESHOLD` | Critical threshold (%) for recovery | `50` |

Threshold precedence is explicit CLI flag, then environment variable, then the defaults above. Zero is a valid explicit threshold.

**Note**: Auto-recovery is **disabled by default**. `--auto-recover` enables missing-memory salvage only when FalkorDB has fewer memories than Qdrant. It preserves existing graph data and cannot recover lost relationships; prefer a FalkorDB backup for a full restore.

---

## Advanced Configuration

### Consolidation Engine

Controls memory merging, pattern detection, and decay.

| Variable | Description | Default | Unit |
|----------|-------------|---------|------|
| `CONSOLIDATION_TICK_SECONDS` | Check interval | `60` | seconds |
| `CONSOLIDATION_DECAY_INTERVAL_SECONDS` | Decay check interval | `86400` | seconds |
| `CONSOLIDATION_CREATIVE_INTERVAL_SECONDS` | Pattern detection interval | `604800` | seconds |
| `CONSOLIDATION_CLUSTER_INTERVAL_SECONDS` | Clustering interval | `2592000` | seconds |
| `IDENTITY_SYNTHESIS_ENABLED` | Enable scheduled identity synthesis | `false` | boolean |
| `CONSOLIDATION_IDENTITY_INTERVAL_SECONDS` | Identity synthesis interval (`0` disables) | `0` (`604800` when enabled) | seconds |
| `IDENTITY_SYNTHESIS_MODEL` | LLM for entity identity synthesis | `CLASSIFICATION_MODEL` | model |
| `CONSOLIDATION_CLUSTER_SIMILARITY_THRESHOLD` | Min similarity for cluster membership | `0.75` | 0-1 |
| `CONSOLIDATION_MIN_CLUSTER_SIZE` | Min memories required to form a cluster | `3` | count |
| `CONSOLIDATION_FORGET_INTERVAL_SECONDS` | Forget interval (`0` disables) | `0` | seconds |
| `CONSOLIDATION_DECAY_IMPORTANCE_THRESHOLD` | Min importance to keep | `0.3` | 0-1 |
| `CONSOLIDATION_HISTORY_LIMIT` | Max consolidation history | `20` | count |
| `CONSOLIDATION_CONTROL_NODE_ID` | Control node identifier | `global` | string |
| `CONSOLIDATION_BASE_DECAY_RATE` | Daily exponential decay rate | `0.01` | float |
| `CONSOLIDATION_IMPORTANCE_FLOOR_FACTOR` | Minimum relevance as fraction of importance | `0.3` | 0-1 |
| `CONSOLIDATION_DELETE_THRESHOLD` | Delete threshold (`0` disables) | `0.0` | 0-1 |
| `CONSOLIDATION_ARCHIVE_THRESHOLD` | Archive threshold (`0` disables) | `0.0` | 0-1 |
| `CONSOLIDATION_GRACE_PERIOD_DAYS` | Protect recent memories | `90` | days |
| `CONSOLIDATION_IMPORTANCE_PROTECTION_THRESHOLD` | Protect high-importance memories | `0.7` | 0-1 |
| `CONSOLIDATION_PROTECTED_TYPES` | Comma-separated protected types | `Decision,Insight` | string |

### Model Configuration

Controls embedding provider and classification model settings.

| Variable | Description | Default | Options |
|----------|-------------|---------|---------|
| `EMBEDDING_MODEL` | OpenAI embedding model (used when provider is `openai`) | `text-embedding-3-small` | `text-embedding-3-small`, `text-embedding-3-large` |
| `VECTOR_SIZE` | Embedding dimension | `1024` | Must match embedding provider (1024=voyage-4 or Ollama bge-m3; 1536=text-embedding-3-small native; choose ≤1536 when truncating; 3072=text-embedding-3-large native) |
| `VECTOR_SIZE_AUTODETECT` | Adopt existing collection dimension instead of failing on mismatch | `true` | Dimension compatibility only; `false` enforces strict matching |
| `CLASSIFICATION_MODEL` | LLM for memory type classification | `gpt-6-luna` | `gpt-6-luna`, `gpt-5.1` |
| `CLASSIFICATION_BASE_URL` | Optional OpenAI-compatible endpoint for `scripts/reclassify_with_llm.py` | _(unset → OpenAI)_ | e.g. `https://openrouter.ai/api/v1` |
| `CLASSIFICATION_API_KEY` | API key paired with `CLASSIFICATION_BASE_URL` (never falls back across providers) | _(unset)_ | provider key |
| `OPENROUTER_API_KEY` | API key consumed when `scripts/reclassify_with_llm.py --provider openrouter` is selected | _(unset)_ | OpenRouter key |

**Embedding Provider Comparison:**

| Provider / Model | Dimensions | Cost/1M tokens | Quality | Use Case |
|------------------|-----------|----------------|---------|----------|
| `voyage-4` | 1024 by default | [Current Voyage pricing](https://docs.voyageai.com/docs/pricing) | Excellent, multilingual | **Recommended default** |
| `text-embedding-3-small` | 1536 native (truncatable) | OpenAI API usage | Good | OpenAI fallback (truncated to `VECTOR_SIZE` via Matryoshka) |
| `text-embedding-3-large` | 3072 native | OpenAI API usage | Excellent | Explicit OpenAI precision option |
| `bge-m3` via Ollama | 1024 | Local hardware | Multilingual | Intentional local/self-hosted deployment |

Recommended setup (Voyage):
```bash
EMBEDDING_PROVIDER=auto  # or voyage
VOYAGE_API_KEY=pa-...
VOYAGE_MODEL=voyage-4
VECTOR_SIZE=1024
```

To use OpenAI small explicitly:
```bash
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_SIZE=768
```

To use local/self-hosted BGE-M3 through Ollama:

```bash
ollama pull bge-m3
EMBEDDING_PROVIDER=ollama
OLLAMA_MODEL=bge-m3
VECTOR_SIZE=1024
```

**Upgrade safety**: Changing an embedding provider, model, or dimension requires a full re-embed. This is true even when both models output 1024 dimensions: the vectors occupy different model spaces. `VECTOR_SIZE_AUTODETECT=true` only adopts the current Qdrant collection dimension to avoid a startup mismatch; it is not a model migration. To enforce strict dimension matching, set `VECTOR_SIZE_AUTODETECT=false`.

**Classification Model Pricing (Dec 2025):**
| Model | Input | Output | Notes |
|-------|-------|--------|-------|
| `gpt-6-luna` | $0.10/1M | $0.50/1M | **Default** - Good enough for classification |
| `gpt-4o-mini` | $0.15/1M | $0.60/1M | Shuts down 2027-01-14 |
| `gpt-4.1` | ~$2/1M | ~$8/1M | Better reasoning |
| `gpt-5.1` | $1.25/1M | $10/1M | Higher reasoning; benchmark judge defaults are documented in `docs/BENCHMARK_JUDGE_POLICY.md` |

**⚠️ Changing embedding models requires re-embedding all memories.** See [Re-embedding Guide](#re-embedding-memories) below.

### Enrichment Engine

Controls entity extraction and relationship linking.

| Variable | Description | Default |
|----------|-------------|---------|
| `ENRICHMENT_MAX_ATTEMPTS` | Total attempts per enrichment job, including the first attempt | `3` |
| `ENRICHMENT_SIMILARITY_LIMIT` | Max similar memories to link | `5` |
| `ENRICHMENT_SIMILARITY_THRESHOLD` | Min similarity for linking | `0.8` |
| `ENRICHMENT_IDLE_SLEEP_SECONDS` | Sleep when queue empty | `2` |
| `ENRICHMENT_FAILURE_BACKOFF_SECONDS` | Backoff on failure | `5` |
| `ENRICHMENT_EMBEDDING_WAIT_SECONDS` | Max seconds an enrichment job waits for that memory's pending embedding before enriching anyway (so semantic `SIMILAR_TO` links can see the vector). A timeout suppresses further waiting for one timeout window, so a slow embedding provider stalls enrichment about once per window rather than once per job; `0` disables waiting | `30` |
| `ENRICHMENT_ENABLE_SUMMARIES` | Enable summarization | `true` |
| `ENRICHMENT_CIRCUIT_COOLDOWN_SECONDS` | Cooldown after LLM quota exhaustion before one recovery probe is allowed | `300` |
| `ENRICHMENT_SPACY_MODEL` | spaCy model name | `en_core_web_sm` |
| `JIT_ENRICHMENT_ENABLED` | Inline enrichment during recall | `true` |

**Note**: Enrichment requires spaCy: `pip install spacy && python -m spacy download en_core_web_sm`

**JIT Enrichment**: When enabled, memories that haven't been processed by the async worker yet receive lightweight inline enrichment (entity extraction + summary) during recall. This adds ~50ms per unenriched result but ensures entity tags and summaries are available immediately. The async worker still runs expensive operations (temporal links, patterns, semantic neighbors) later.

### Search Weights

Controls how different factors are weighted in memory recall scoring.

| Variable | Description | Default | Notes |
|----------|-------------|---------|-------|
| `SEARCH_WEIGHT_VECTOR` | Semantic similarity | `0.35` | Vector search via Qdrant |
| `SEARCH_WEIGHT_KEYWORD` | Keyword matching | `0.35` | Graph keyword hits plus content-token fallback for vector-sourced results |
| `SEARCH_WEIGHT_METADATA` | Metadata sidecar match | `0.35` | Candidates admitted via the metadata sidecar channel (see `RECALL_METADATA_SEARCH_ENABLED`) |
| `SEARCH_WEIGHT_RELATION` | Graph relationship boost | `0.25` | Memories connected via edges |
| `SEARCH_WEIGHT_TAG` | Tag matching | `0.20` | Tag overlap scoring |
| `SEARCH_TAG_SCORE_TOKEN_CAP` | Tag-score denominator cap | `0` (opt-in) | When > 0, tag score divides token hits by `min(query tokens, cap)`; `0` (default) keeps the legacy full-query-length denominator. Production-corpus A/B (2026-06-11, 200 queries, 10k-memory clone) showed cap values 2/3/4 regress Recall@5 by 14/7/4pp on ungated queries; enable only for tag-scoped retrieval experiments. Not a weight |
| `SEARCH_WEIGHT_EXACT` | Exact phrase match | `0.20` | Full query in metadata |
| `SEARCH_WEIGHT_IMPORTANCE` | Memory importance | `0.10` | User/system defined |
| `SEARCH_WEIGHT_RECENCY` | Recent memories | `0.10` | Decay shaped by `SEARCH_RECENCY_WINDOW_DAYS` and `SEARCH_RECENCY_CURVE` |
| `SEARCH_RECENCY_WINDOW_DAYS` | Recency decay window in days | `180` | Used by the recency score, not a weight |
| `SEARCH_RECENCY_CURVE` | Recency decay curve | `linear` | `linear` (score reaches 0 at the window) or `exp` (window acts as half-life); invalid values fall back to `linear` |
| `SEARCH_WEIGHT_CONFIDENCE` | Confidence score | `0.05` | Memory reliability |
| `SEARCH_WEIGHT_RELEVANCE` | Consolidation relevance | `0.0` (experimental) | Decay-derived score; `0.0` is a no-op (off). See note below before enabling |
| `SEARCH_WEIGHT_TEMPORAL` | Relative-recency re-rank bonus | `0.1` | Only applied when the `recency_bias` re-rank runs (see `RECALL_RECENCY_BIAS`); candidate timestamps are min-max normalized across the result set. Negative values clamp to `0.0`. Inert by default |

The `SEARCH_WEIGHT_*` variables act as **relative weights** in the scoring formula. Keeping them roughly normalized (summing to ~1.0) is recommended for interpretability, but the service does not auto-normalize them.

**`SEARCH_WEIGHT_RELEVANCE` (experimental):** This weight incorporates `relevance_score`, a value maintained by the consolidation decay engine that reflects access patterns and age. It's synced to both FalkorDB and Qdrant payloads. Default is `0.0` (disabled) — set to e.g. `0.15` to boost frequently-accessed memories. Use the Recall Quality Lab to test different values before changing production.

### Memory Content Limits

Controls auto-summarization and content size validation on store.

| Variable | Description | Default | Notes |
|----------|-------------|---------|-------|
| `MEMORY_CONTENT_SOFT_LIMIT` | Char limit before auto-summarization triggers | `500` | Content above this is summarized |
| `MEMORY_CONTENT_HARD_LIMIT` | Char limit before rejection | `2000` | Content above this is rejected |
| `MEMORY_AUTO_SUMMARIZE` | Enable/disable auto-summarization | `true` | `false` stores as-is |
| `MEMORY_SUMMARY_TARGET_LENGTH` | Target length for summarized content | `300` | Characters |

### Sync Configuration

Background worker that checks FalkorDB ↔ Qdrant consistency.

| Variable | Description | Default | Notes |
|----------|-------------|---------|-------|
| `SYNC_CHECK_INTERVAL_SECONDS` | How often to check for drift | `3600` | 1 hour |
| `SYNC_AUTO_REPAIR` | Auto-fix inconsistencies | `true` | Set `false` for dry-run mode |

The check queues two kinds of memories for the embedding worker: those without a point in
Qdrant, and those whose point was written for an older text. For the second kind it compares
the text in FalkorDB with the `content_hash` of the point, or with its `content` when the
point is older than that field. Each check reads all texts from FalkorDB and the `content`
and `content_hash` of all points, in pages of 1,000. For 15,000 memories that took about
0.3 seconds on a laptop, and about 1.3 seconds for 60,000.

The first check after an upgrade can queue more memories than before, because older versions
looked at no more than the first 10,000 (`RESULTSET_SIZE` of FalkorDB).
`POST /admin/sync` with `{"dry_run": true}` shows the numbers without changing anything.

The check cannot tell whether a vector itself is right. It does not see a placeholder or
other wrong vector that was saved with the present text, nor other fields of a point that
differ from the graph, such as tags after Qdrant refused an update that left the text as it
was. `POST /admin/reembed` with `{"force": true}` repairs both, for all memories.

### Recall Settings

| Variable | Description | Default |
|----------|-------------|---------|
| `RECALL_RELATION_LIMIT` | Max related memories per seed in graph expansion | `5` |
| `RECALL_EXPANSION_LIMIT` | Total max expansion results (relations + entities) | `25` |
| `RECALL_QUERY_WORKERS` | Worker pool size per process and batch size for explicit and decomposed multi-query recall (1–3). Set to 1 for serial execution. With 2–3 workers, one separate background slot per process can overlap the metadata scan for a single text query with vector search. Busy requests fall back to serial reads. | `3` |
| `RECALL_METADATA_SEARCH_ENABLED` | Enable bounded metadata sidecar recall candidates | `true` |
| `RECALL_METADATA_INDEX` | [Metadata candidate lookup](METADATA_BEHAVIOR.md#optional-metadata-index) with `off`, `shadow` or `on`. Shadow samples 10% of scans and preserves their results. | `off` |
| `RECALL_VECTOR_OVERFETCH` | Multiplier for semantic vector candidate fetch size before final recall re-ranking | `4` |
| `RECALL_VECTOR_FETCH_CAP` | Absolute cap for over-fetched vector candidates, separate from response `RECALL_MAX_LIMIT` | `200` |
| `RECALL_EXCLUDED_TYPES` | Comma-separated internal artifact memory types excluded from user-facing recall, vector sync accounting and Qdrant score updates during decay | `MetaPattern` |
| `RECALL_MIN_SCORE` | Drop results scoring below this final score (per-request `min_score` overrides) | `0.0` (disabled) |
| `RECALL_ADAPTIVE_FLOOR` | Drop weak tail results when there is a clear score gap between strong and weak candidates (per-request `adaptive_floor` overrides) | `true` |
| `RECALL_RELEVANCE_GATE` | Within-pool relevance gate: when a query is present and a result's best topical evidence (max of vector/keyword/metadata/exact components) is below this threshold, its query-independent components (importance, confidence, recency, tag overlap) are scaled by `evidence / gate` — a linear ramp. Stops high-importance off-topic memories from dominating tag-scoped recall (issue #130). Negative values clamp to `0.0`, values above `1.0` clamp to `1.0`. | `0.0` (disabled) |
| `RECALL_RECENCY_BIAS` | Default mode for the relative-recency re-rank (issues #158/#159): `off` (never), `on` (always), or `auto` (only when the query expresses temporal intent — "latest", "current", "what changed", ...). When active, `SEARCH_WEIGHT_TEMPORAL × relative_recency` is added to each candidate's final score after dedup/expansion, so the newest version of a conflicting fact can outrank an older, heavier one. Per-request override via the `recency_bias` query param; the response echoes `"recency_bias": "on"` when the re-rank ran. Invalid values fall back to `off`. | `off` |

---

## Railway Auto-Populated

Railway automatically injects these variables in production. **Do not set manually.**

| Variable | Description | Example |
|----------|-------------|---------|
| `RAILWAY_PUBLIC_DOMAIN` | Public app URL | `automem.up.railway.app` |
| `RAILWAY_PRIVATE_DOMAIN` | Internal service URL | `automem.railway.internal` |
| `RAILWAY_ENVIRONMENT` | Environment name | `production` |
| `RAILWAY_PROJECT_ID` | Project UUID | `abc123...` |
| `RAILWAY_SERVICE_ID` | Service UUID | `def456...` |

**Usage in AutoMem**: `app.py` falls back to `RAILWAY_PRIVATE_DOMAIN` if `FALKORDB_HOST` not set.

**Railway Networking Notes**:
- Railway's internal networking uses **IPv6**. AutoMem binds to `::` (IPv6 dual-stack) to accept connections from other services.
- `RAILWAY_PRIVATE_DOMAIN` resolves to IPv6 addresses (e.g., `fd12:ca03:42be:0:1000:50:1079:5b6c`).
- This is handled automatically - no configuration needed.

---

## Testing Only

These variables are only used by test suites.

| Variable | Description | Default |
|----------|-------------|---------|
| `AUTOMEM_RUN_INTEGRATION_TESTS` | Enable integration tests | `0` |
| `AUTOMEM_START_DOCKER` | Auto-start Docker in tests | `0` |
| `AUTOMEM_TEST_BASE_URL` | Base URL for Recall Quality Lab | `http://localhost:8001` |

### Recall Quality Lab

The `scripts/lab/` directory provides a data-driven framework for testing and optimizing recall scoring. It uses IR metrics (Recall@K, MRR, NDCG) and statistical comparison to evaluate config changes.

For prerequisites, safe clone workflow, and exact commands, see the [scripts
catalog](../scripts/README.md).

**Makefile targets:**

| Target | Description | Example |
|--------|-------------|---------|
| `make lab-clone` | Clone production data to local Docker | `make lab-clone` |
| `make lab-queries` | Generate test queries from local data | `make lab-queries` |
| `make lab-test` | Run recall test with a config | `make lab-test CONFIG=baseline` |
| `make lab-compare` | A/B compare two configs | `make lab-compare CONFIG=fix_v1 BASELINE=baseline` |
| `make lab-sweep` | Sweep a parameter across values | `make lab-sweep PARAM=SEARCH_WEIGHT_VECTOR VALUES=0.20,0.30,0.40,0.50` |

**Config files** live in `scripts/lab/configs/` as JSON. Each config maps env var names to values that override the server's search weights for that test run. See `baseline.json` for an example.

---

## Variable Priority & Fallbacks

AutoMem loads environment variables from multiple sources with this priority:

1. **Process environment** (highest priority)
2. **`.env` in project root**
3. **`~/.config/automem/.env`** (global config)
4. **Defaults in code** (lowest priority)

### Example Fallback Chain

```python
# FalkorDB host resolution
FALKORDB_HOST = (
    os.getenv("FALKORDB_HOST")                  # 1. Explicit setting
    or os.getenv("RAILWAY_PRIVATE_DOMAIN")      # 2. Railway internal domain
    or os.getenv("RAILWAY_PUBLIC_DOMAIN")       # 3. Railway public domain
    or "localhost"                              # 4. Default
)
```

---

## Security Best Practices

### ✅ Do

- Use Railway's secret generation for tokens
- Rotate `AUTOMEM_API_TOKEN` and `ADMIN_API_TOKEN` regularly
- Keep `.env` out of version control (already in `.gitignore`)
- Use Railway's private domains for service-to-service communication
- Set `FALKORDB_PASSWORD` in production

### ❌ Don't

- Commit `.env` to Git
- Share API tokens in public channels
- Use weak passwords for `FALKORDB_PASSWORD`
- Expose FalkorDB publicly (use `RAILWAY_PRIVATE_DOMAIN`)
- Hardcode credentials in code

---

## Troubleshooting

### "FalkorDB connection failed"

**Check**:
1. `FALKORDB_HOST` is correct (Railway: use `${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}`)
2. `FALKORDB_PORT` matches service port
3. `FALKORDB_PASSWORD` matches the password FalkorDB requires (`--requirepass` in its `REDIS_ARGS`)
4. FalkorDB service is running and healthy

### "Qdrant is not available"

**Check**:
1. `QDRANT_URL` is reachable
2. `QDRANT_API_KEY` is correct (if using Qdrant Cloud)
3. Collection exists: `curl $QDRANT_URL/collections/memories`

**Note**: AutoMem works without Qdrant (graph-only mode) but semantic search is disabled.

### "401 Unauthorized"

**Check**:
1. `AUTOMEM_API_TOKEN` is set and matches request token
2. Token is passed correctly: `Authorization: Bearer $TOKEN`
3. For admin endpoints: `X-Admin-Token` header also required

---

## Migration Guide

### From Old Variable Names

| Old Name | New Name | Status |
|----------|----------|--------|
| `AUTOMEM_ENDPOINT` | `AUTOMEM_API_URL` | Deprecated, use new name |
| `MCP_MEMORY_HTTP_ENDPOINT` | `AUTOMEM_API_URL` | Deprecated, use new name |
| `MCP_MEMORY_AUTO_DISCOVER` | - | Removed (unused) |
| `DEVELOPMENT` | - | Removed (unused) |

**Backward compatibility**: Old names still work as fallbacks.

---

## Re-embedding Memories

When changing the embedding provider, model, or `VECTOR_SIZE`, you must re-embed all existing memories. This includes swaps between two 1024d models, such as `voyage-4` and `bge-m3`: equal dimensions do not make their vector spaces compatible.

### 1. Backup First
```bash
python scripts/backup_automem.py
```

### 2. Set New Environment Variables

Configure the provider that should create the replacement vectors. For the recommended Voyage configuration:

```bash
export EMBEDDING_PROVIDER=voyage
export VOYAGE_API_KEY=pa-...
export VOYAGE_MODEL=voyage-4
export VECTOR_SIZE=1024
```

For OpenAI, set `EMBEDDING_PROVIDER=openai`, `OPENAI_API_KEY`, `EMBEDDING_MODEL`, and its matching `VECTOR_SIZE`. For local/self-hosted multilingual BGE-M3, run `ollama pull bge-m3` and set `EMBEDDING_PROVIDER=ollama`, `OLLAMA_MODEL=bge-m3`, and `VECTOR_SIZE=1024`.

### 3. Recreate Qdrant Collection
Pause memory writes, then recreate the collection before re-embedding. This prevents old and new model spaces from being mixed. The re-embed script upserts vectors; it does **not** delete or create the Qdrant collection for you.

```bash
# Delete old collection
curl -X DELETE "$QDRANT_URL/collections/memories" \
  -H "api-key: $QDRANT_API_KEY"

# Create new collection with correct dimension
curl -X PUT "$QDRANT_URL/collections/memories" \
  -H "api-key: $QDRANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"vectors": {"size": 1024, "distance": "Cosine"}}'
```

Replace `memories` with your `QDRANT_COLLECTION` name and `1024` with the selected model's output dimension.

### 4. Re-embed All Memories
```bash
python scripts/reembed_embeddings.py --batch-size 32
```

The script reads from FalkorDB (which retains all memory data) and re-creates the vector embeddings in Qdrant. It requires `QDRANT_URL`; unlike the API service, it does not construct a URL from `QDRANT_HOST` and `QDRANT_PORT`.

After the full run, verify the service health and run a representative recall. `VECTOR_SIZE_AUTODETECT` is not a substitute for this procedure: it only accepts an existing collection dimension and never converts old vectors to a new model space.

---

## See Also

- [Railway Deployment Guide](./RAILWAY_DEPLOYMENT.md)
- [Post-Deploy Checklist](./RAILWAY_DEPLOYMENT.md#post-deploy-checklist)
- [Installation Guide](../INSTALLATION.md)

### Background embedding retries

`EMBEDDING_MAX_ATTEMPTS` defaults to `3`, including the initial attempt.
`EMBEDDING_RETRY_BACKOFF_SECONDS` defaults to `1`; failed items wait 1, then
2 seconds before subsequent attempts. While Voyage is rate limited, or has asked for a
longer wait than one call may take, the next attempt waits that out instead when it
is longer. Generated vectors are reused when only
Qdrant storage fails, and successful items are not replayed. When the provider
fails on a batch, the worker embeds its texts one by one, stores those that work
and retries only the others, so a text that the provider always refuses does not
hold back the rest. When a text fails, a short test text shows whether the
provider works at all. If it does not, the remaining texts wait for the next
attempt without a call for each of them. `POST /memory/batch` with
`"sync_embeddings": true` does the same, and leaves the memories without a vector
to the worker. Failed items stay
inflight until success or exhaustion, so duplicate API enqueues do not create
concurrent retries. `/health.embedding` exposes successes, failed attempts,
retries, exhausted memories, skipped deleted memories, last error and queue counts.
A process restart resets these counters. Exhausted jobs remain eligible for the
existing sync repair or an explicit `/admin/sync`.

All vector writers preserve graph temporal bounds, archive state, relevance and
hierarchical tag prefixes. Existing incomplete vector payloads are not repaired
just by upgrading: run `POST /admin/reembed` with `{"force": true}` or
`scripts/reembed_embeddings.py` against the intended deployment after taking a
backup. `/admin/sync` only repairs missing points and points of an older text, so it
cannot backfill payload fields on other points. Reembedding preserves archived/expired state and
recomputes prefixes from graph tags.

Background retries suppress automatic placeholder fallback after a real provider
fails, allowing the failure to be retried and counted. An explicitly configured
`EMBEDDING_PROVIDER=placeholder` continues to work for local/dev installations.

`PATCH /memory/<id>` and `POST /memory/batch` with `"sync_embeddings": true` embed by
themselves, and they do not save such a placeholder either. When the provider fails or returns another size than the
collection has, they leave the memory to the background worker. A PATCH that changed the
text also removes the vector of the old text. Until the memory has its new vector, semantic
recall cannot find it, and `/health` reports `degraded` with `sync_status: drift_detected`.
Recall with one of its tags does find it. Keyword search only fills the places that vector
search leaves free, so a plain text query may not. When Qdrant refuses the new vector, the
PATCH succeeds too and leaves the memory to the worker. Older versions saved a placeholder,
which `/health` and the sync repair cannot see. If memories were edited or stored in a batch
during a provider failure then, run `POST /admin/reembed` with `{"force": true}` once.

The background worker checks graph content before storage and again after Qdrant
confirms the write. A content change invalidates that vector and retries with the
current text. These refreshes share the configured attempt limit; repeated edits
or a concurrent edit on the final attempt can exhaust the job. Such a write is
counted as failed/exhausted, never successful. An exhausted job removes the point if it
was written for another text than the memory has now. If Qdrant refuses that too, the old
point stays, and recall uses it until the next sync check or `POST /admin/sync` finds it.
