# Floo Deployment Guide

Complete guide to deploying AutoMem on [Floo](https://getfloo.com) with persistent storage for FalkorDB and Qdrant.

Floo is a platform for shipping and running production web apps with your agent: hosting, Postgres, auth, scheduled jobs, and storage, all managed through the Floo MCP server and API. Instead of clicking through a hosting dashboard, you connect your agent to Floo and ask it to create and configure the apps below. Floo offers a 7-day free trial; after that, pricing is usage-based.

## Quick Start

Connect your agent to the Floo MCP server first:

- **Server URL:** `https://api.getfloo.com/mcp` (Streamable HTTP)
- **Auth:** OAuth, or `Authorization: Bearer <your Floo API key>` (the key is also conventionally stored in the `FLOO_KEY` environment variable)

See the [Floo MCP guide](https://getfloo.com/docs/guides/mcp) for client-specific setup.

Then ask your agent to set up AutoMem as a small group of Floo apps, one per service:

- ✅ **automem** — AutoMem Flask API with health checks (this repo's `Dockerfile`, or the pre-built `ghcr.io/verygoodplugins/automem:stable` image)
- ✅ **mcp-automem** — MCP bridge for cloud AI platforms (ChatGPT, Claude.ai, ElevenLabs), from `mcp-sse-server/Dockerfile` or `ghcr.io/verygoodplugins/mcp-automem:stable`
- ✅ **qdrant** — Vector database for semantic search (with persistent storage)
- ✅ **falkordb** — Graph database with persistent storage and password protection
- ✅ Secrets and environment variables set per service (see [Post-Deploy Checklist](#post-deploy-checklist))

```mermaid
flowchart TB
    subgraph internet [Public Internet]
        Users[AI Clients<br/>Direct API]
        CloudAI[Cloud AI Platforms<br/>ChatGPT, Claude.ai, ElevenLabs]
        Local[Local Tools<br/>Cursor, Claude Desktop, Claude Code]
    end

    subgraph floo [Floo Apps]
        subgraph mcpbridge [mcp-automem App]
            MCPServer[MCP Bridge<br/>Streamable HTTP<br/>Port 8080]
        end

        subgraph api [automem App]
            FlaskAPI[Flask API<br/>Port 8001]
            Enrichment[Enrichment Pipeline]
            Consolidation[Consolidation Engine]
        end

        subgraph db [falkordb App]
            FalkorDB[(FalkorDB<br/>Port 6379)]
            Volume[Persistent Storage<br/>/var/lib/falkordb/data]
        end

        subgraph qdrantsvc [qdrant App]
            Qdrant[(Qdrant<br/>Port 6333)]
            QdrantVolume[Persistent Storage<br/>/qdrant/storage]
        end

        subgraph external [External Services]
            QdrantCloud[(Qdrant Cloud<br/>Optional managed alternative)]
            Voyage[Voyage API<br/>Recommended embeddings]
            OpenAI[OpenAI API<br/>Fallback embeddings]
        end
    end

    Users -->|HTTPS| FlaskAPI
    CloudAI -->|Streamable HTTP| MCPServer
    Local -->|HTTPS| FlaskAPI

    MCPServer -->|Internal| FlaskAPI
    FlaskAPI -->|Internal| FalkorDB
    FlaskAPI -->|Internal| Qdrant
    FlaskAPI -.->|Optional alternative| QdrantCloud
    FlaskAPI --> Voyage
    FlaskAPI -.-> OpenAI

    Enrichment --> FalkorDB
    Enrichment -.-> Qdrant
    Consolidation --> FalkorDB

    FalkorDB --> Volume
    Qdrant --> QdrantVolume
```

### How updates work

Floo apps track the same published images as the Railway template:

| App | Image | Update cadence |
|---|---|---|
| `automem` | `ghcr.io/verygoodplugins/automem:stable` | Redeploy on new release |
| `mcp-automem` | `ghcr.io/verygoodplugins/mcp-automem:stable` | Redeploy on new release |
| `qdrant` | `qdrant/qdrant:v1.11.3` | Pinned; upgrade deliberately |
| `falkordb` | `falkordb/falkordb:v4.20.7` | Pinned; upgrade deliberately |

> **Production recommendation:** For stateful services such as Qdrant and FalkorDB, prefer pinned image versions over mutable tags like `:latest` so redeploys do not unexpectedly roll your database to a new release.
>
> **FalkorDB 6.0:** the `latest` tag moved to the 6.0 Rust engine on 2026-09-29, and a volume written by 4.x does not load on it. Stay on a `v4.x` tag until you have a backup and have tested the move on a copy of your data.

Ask your agent to redeploy an app on the `:stable` image to pick up a new AutoMem release, or to change the image tag to a specific `:vX.Y.Z` to pin or roll back. Persistent storage (FalkorDB and Qdrant data) is unaffected by redeploys.

---

## Post-Deploy Checklist

After deploying, complete these steps to fully configure AutoMem:

### Required: Add Your API Keys

Set these variables on the **automem** app (your agent can set them as Floo env vars/secrets):

| Variable         | Required    | How to Get                                                           |
| ---------------- | ----------- | -------------------------------------------------------------------- |
| `VOYAGE_API_KEY` | Recommended | [Voyage API key](https://dash.voyageai.com/) for `voyage-4`          |
| `OPENAI_API_KEY` | Optional fallback | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `QDRANT_URL`     | Option A    | Qdrant Cloud URL — see [Qdrant Setup Guide](QDRANT_SETUP.md)         |
| `QDRANT_API_KEY` | Option A    | Qdrant Cloud API key                                                  |
| `QDRANT_HOST`    | Option B    | `qdrant` (self-hosted as a Floo app — see [Step 1b](#step-1b-qdrant-vector-database)) |

Set `EMBEDDING_PROVIDER=auto`, `VOYAGE_MODEL=voyage-4`, and `VECTOR_SIZE=1024` with the Voyage key. In auto mode, OpenAI is the API fallback. Do not rely on FastEmbed on Floo: its 1024d fallback can add roughly 4 GB RSS and materially increase the service cost. See [Voyage pricing](https://docs.voyageai.com/docs/pricing) for the current free-tier limits and rates.

👉 **Qdrant Cloud?** Follow the [Qdrant Setup Guide](QDRANT_SETUP.md) for step-by-step collection setup.
👉 **Self-hosted Qdrant?** See [Step 1b](#step-1b-qdrant-vector-database).

Then redeploy the automem app so it picks up the new variables.

### Verify Deployment

```bash
# Check health (should show falkordb: connected)
curl https://<your-automem-app-url>/health

# Store a test memory
curl -X POST "https://<your-automem-app-url>/memory" \
  -H "Authorization: Bearer YOUR_AUTOMEM_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content": "Test memory from Floo", "tags": ["test"]}'
```

Replace `<your-automem-app-url>` with the public URL Floo assigns to the automem app.

### MCP Bridge (Included)

The setup includes **mcp-automem**, which exposes AutoMem as an MCP server over HTTPS. This enables cloud AI platforms to access your memories:

| Platform          | How to Connect                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------- |
| **ChatGPT**       | Settings → Connectors → Add Server → `https://<your-mcp-automem-app-url>/mcp?api_token=TOKEN` |
| **Claude.ai**     | Settings → MCP → `https://<your-mcp-automem-app-url>/mcp?api_token=TOKEN`                     |
| **Claude Mobile** | Settings → MCP Servers → same URL as above                                                   |
| **Claude Desktop** | Prefer the same remote MCP URL if you want connector state shared with Claude.ai/iOS        |
| **ElevenLabs**    | Agent config → MCP → same URL (or use Authorization header)                                  |

👉 **See [MCP_SSE.md](MCP_SSE.md)** for detailed setup per platform.

**Don't need the MCP bridge?** If you only use Cursor, Claude Code, or direct API access, delete the mcp-automem app. This has no impact on the core memory API.

### Get Your API Tokens

Generate values for `AUTOMEM_API_TOKEN` and `ADMIN_API_TOKEN` before the first deploy and set them as secrets on the automem app (and `AUTOMEM_API_TOKEN` on mcp-automem). Keep them somewhere safe; AutoMem does not display them again.

---

## Manual Setup (Recommended for Production)

Ask your agent to create the four apps below through the Floo MCP server, or create them with the same settings yourself. The variable names and values are identical to the Railway setup; only the hostnames change.

### Step 1: Create FalkorDB App with Persistence

1. **Create a new Floo app** from the Docker image `falkordb/falkordb:v4.20.7`.

2. **Attach persistent storage** (CRITICAL!)

   - Mount path: `/var/lib/falkordb/data`
   - This ensures data survives restarts and redeploys

3. **Configure environment variables**:

   ```bash
   PORT=6379
   FALKOR_PASSWORD=<generated-secret>  # Set the same value on automem as FALKORDB_PASSWORD
   FALKOR_USERNAME=default
   REDIS_ARGS=--save 60 1 --appendonly yes --appendfsync everysec
   ```

   **Note**: FalkorDB handles authentication via `FALKOR_PASSWORD` - don't add `--requirepass` to `REDIS_ARGS`.

4. **Health check**: Leave blank/disabled (FalkorDB doesn't have HTTP endpoints). Keep the app internal-only; do not give it a public URL.

### Step 1b: Qdrant Vector Database

Choose **one** of these options:

#### Option A: Qdrant Cloud (Managed)

Use [Qdrant Cloud](https://cloud.qdrant.io) for a fully managed vector database. See the [Qdrant Setup Guide](QDRANT_SETUP.md) for step-by-step instructions. Set `QDRANT_URL` and `QDRANT_API_KEY` on automem.

#### Option B: Self-Hosted Qdrant on Floo

Run Qdrant as its own Floo app for lower latency (internal networking, no HTTPS overhead) and simpler architecture.

1. **Create a new Floo app** from the Docker image `qdrant/qdrant:v1.11.3`.

2. **Attach persistent storage** (CRITICAL!)

   - Mount path: `/qdrant/storage`
   - This ensures vectors survive restarts and redeploys

3. **Configure environment variables**:

   ```bash
   PORT=6333
   ```

4. **No health check needed**: Qdrant doesn't expose an HTTP health path suitable for deploy gating. App status monitoring handles restarts.

5. **On automem**, set:

   ```bash
   QDRANT_HOST=qdrant   # Must match the name of your Qdrant app on Floo
   ```

   AutoMem constructs `http://qdrant:6333` automatically. No `QDRANT_URL` or `QDRANT_API_KEY` needed for internal networking.

   > **Note:** The hostname must match your Floo app name for Qdrant. If you named the app something other than "qdrant", use that name instead (e.g. `QDRANT_HOST=my-vector-db`).

### Step 2: Deploy AutoMem API

1. **Create the automem app** from this repo's `Dockerfile` or the pre-built image `ghcr.io/verygoodplugins/automem:stable`.

2. **Configure environment variables**:

   ```bash
   # Database connections - use the internal hostnames of your Floo apps
   FALKORDB_HOST=falkordb
   FALKORDB_PORT=6379
   FALKORDB_PASSWORD=<same-value-as-falkordb-FALKOR_PASSWORD>
   FALKORDB_GRAPH=memories

   # API authentication - generate strong random values
   AUTOMEM_API_TOKEN=<your-generated-token>
   ADMIN_API_TOKEN=<your-generated-token>

   # Recommended cloud embeddings: Voyage first, OpenAI fallback
   EMBEDDING_PROVIDER=auto
   VOYAGE_API_KEY=<your-voyage-key>
   VOYAGE_MODEL=voyage-4
   VECTOR_SIZE=1024
   # Optional: OpenAI-compatible API fallback when Voyage is unavailable
   # OPENAI_API_KEY=<your-openai-key>

   # Vector search — pick ONE:
   # Option A: Qdrant Cloud
   QDRANT_URL=<your-qdrant-cloud-url>
   QDRANT_API_KEY=<your-qdrant-api-key>
   # Option B: Self-hosted Qdrant on Floo (see Step 1b)
   # QDRANT_HOST=qdrant
   QDRANT_COLLECTION=memories

   # Port (REQUIRED - Flask needs explicit port)
   PORT=8001
   ```

   **⚠️ Important**: `PORT=8001` is **required** for the automem app. Without it, Flask defaults to port 5000, causing connection failures from other apps.

3. **Set health check**:

   - Path: `/health`
   - Timeout: 100s

4. **Note the public URL** Floo assigns to the automem app; that is your AutoMem API base URL.

### Step 3: Deploy the MCP Bridge

1. **Create the mcp-automem app** from `mcp-sse-server/Dockerfile` or the pre-built image `ghcr.io/verygoodplugins/mcp-automem:stable`.

2. **Configure environment variables**:

   ```bash
   AUTOMEM_API_URL=http://automem:8001   # Internal URL of the automem app
   AUTOMEM_API_TOKEN=<same-value-as-automem>
   PORT=8080
   ```

3. **Note the public URL** Floo assigns to the mcp-automem app; use it as the remote MCP endpoint from the [MCP Bridge](#mcp-bridge-included) table above.

### Step 4: Verify Deployment

```bash
# Check health
curl https://<your-automem-app-url>/health

# Expected response:
{
  "status": "healthy",
  "falkordb": "connected",
  "qdrant": "connected",
  "memory_count": 1234,
  "enrichment": {
    "status": "running",
    "queue_depth": 0,
    "pending": 0,
    "inflight": 0,
    "processed": 0,
    "failed": 0
  },
  "graph": "memories",
  "timestamp": "2025-10-20T03:47:39+00:00"
}
```

If you get `503`:

- Check the FalkorDB app is running and healthy
- Verify `FALKORDB_HOST` matches the FalkorDB app name (use `falkordb`, not a public URL)
- Confirm `FALKORDB_PASSWORD` matches `FALKOR_PASSWORD` on the FalkorDB app
- Check the automem app logs for FalkorDB connection errors (ask your agent to fetch them via Floo, or open the app in the Floo dashboard)

### Step 5: Store First Memory

```bash
export AUTOMEM_URL="https://<your-automem-app-url>"
export AUTOMEM_TOKEN="your-api-token"

curl -X POST "$AUTOMEM_URL/memory" \
  -H "Authorization: Bearer $AUTOMEM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "First memory from Floo!",
    "tags": ["test", "deployment"],
    "importance": 0.8
  }'
```

---

## Data Persistence & Backups

### Persistent Storage (Required)

FalkorDB and Qdrant data must live on persistent storage attached to their apps so it survives:

- App restarts
- Redeployments
- Platform maintenance

**Storage configuration**:

- FalkorDB mount path: `/var/lib/falkordb/data`
- Qdrant mount path: `/qdrant/storage`
- Minimum size: 1GB each (adjust based on needs)

### Backups

For comprehensive backups covering both FalkorDB and Qdrant with S3 upload:

👉 **See [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md)** for the backup scripts, which work the same way regardless of where the services run.

### Disaster Recovery

If FalkorDB data is lost but Qdrant is intact:

```bash
# Run the recovery script against the automem app
python scripts/recover_from_qdrant.py

# This will:
# - Read all memories from Qdrant
# - Rebuild FalkorDB graph structure
# - Restore all relationships
```

---

## Monitoring & Health Checks

### Built-in Health Endpoint

```bash
# Check system health
curl https://<your-automem-app-url>/health

# Response includes:
# - FalkorDB connection status
# - Qdrant connection status
# - Memory count
# - Timestamp
```

Floo also surfaces per-app logs and deploy status; ask your agent to pull the automem app's logs when the health endpoint reports a disconnected store.

---

## Troubleshooting

### Connection Issues

**Problem**: API can't connect to FalkorDB

**Solution**:

- Check the automem app logs for FalkorDB errors
- Verify `FALKORDB_HOST` is the FalkorDB app's internal hostname (e.g. `falkordb`)
- Verify `FALKORDB_PASSWORD` matches `FALKOR_PASSWORD` on the FalkorDB app exactly

### Service Connection Refused

**Problem**: mcp-automem or other apps get "fetch failed" or "ECONNREFUSED" when connecting to automem

**Causes & Solutions**:

1. **Missing PORT variable** (most common):

   - Check automem variables: `PORT` must be set to `8001`
   - Without it, Flask defaults to port 5000
   - **Fix**: Add `PORT=8001` to the automem app's environment variables and redeploy

2. **Wrong internal hostname**:
   - Verify `AUTOMEM_API_URL` in mcp-automem matches the automem app's internal address
   - Should be: `http://automem:8001`

### Data Loss

**Problem**: FalkorDB restarted and lost data

**Cause**: No persistent storage attached to the FalkorDB app

**Solution**:

1. Attach persistent storage to the FalkorDB app (mount path `/var/lib/falkordb/data`)
2. Run recovery: `python scripts/recover_from_qdrant.py`
3. Redeploy the FalkorDB app

### High Memory Usage

**Problem**: FalkorDB using too much RAM

**Solution**:

```bash
# Optimize Redis memory
REDIS_ARGS=--maxmemory 512mb --maxmemory-policy allkeys-lru
```

---

## Security Best Practices

1. **Always set FALKOR_PASSWORD** and keep it only on the falkordb and automem apps
2. **Use internal networking** for service-to-service traffic; only automem and mcp-automem need public URLs
3. **Don't expose FalkorDB publicly** (no public URL on the falkordb app)
4. **Rotate API tokens** periodically by updating the app secrets and redeploying
5. **Keep your Floo API key (`FLOO_KEY`) private**; it can manage every app in your account

---

## Next Steps

- [ ] Set up monitoring alerts (see [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md))
- [ ] Configure automated backups (see [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md))
- [x] Add Remote MCP server integration — see docs/MCP_SSE.md
- [ ] Set up a staging group of apps alongside production

**Questions?** Open an issue: https://github.com/verygoodplugins/automem/issues
