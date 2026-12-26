# Railway Deployment Guide

For operational scripts used after deployment (health checks, backups, recovery,
and migrations), see the [scripts catalog](../scripts/README.md).

Complete guide to deploying AutoMem on Railway with persistent storage, backups, and zero data loss.

## Quick Start (One-Click Deploy)

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/deploy/automem-ai-memory-service?referralCode=VuFE6g&utm_medium=integration&utm_source=github&utm_campaign=generic)

This template automatically sets up:

- ✅ **automem** — AutoMem Flask API with health checks
- ✅ **mcp-automem** — MCP bridge for cloud AI platforms (ChatGPT, Claude.ai, ElevenLabs)
- ✅ **qdrant** — Vector database for semantic search (with persistent volume)
- ✅ **falkordb** — Graph database with **persistent volumes** and password protection
- ✅ Automatic secret generation and service networking

```mermaid
flowchart TB
    subgraph internet [Public Internet]
        Users[AI Clients<br/>Direct API]
        CloudAI[Cloud AI Platforms<br/>ChatGPT, Claude.ai, ElevenLabs]
        Local[Local Tools<br/>Cursor, Claude Desktop, Claude Code]
    end

    subgraph railway [Railway Project]
        subgraph mcpbridge [MCP Bridge Service]
            MCPServer[MCP Bridge<br/>Streamable HTTP<br/>Port 8080]
            MCPDomain[Public Domain<br/>mcp.up.railway.app]
        end

        subgraph api [automem Service]
            FlaskAPI[Flask API<br/>Port 8001]
            APIDomain[Public Domain<br/>automem.up.railway.app]

            Enrichment[Enrichment Pipeline]
            Consolidation[Consolidation Engine]
        end

        subgraph db [falkordb Service]
            FalkorDB[(FalkorDB<br/>Port 6379)]
            Volume[Persistent Volume<br/>/var/lib/falkordb/data]
            TCPProxy[TCP Proxy<br/>Optional admin access]
        end

        subgraph qdrantsvc [qdrant Service]
            Qdrant[(Qdrant<br/>Port 6333)]
            QdrantVolume[Persistent Volume<br/>/qdrant/storage]
        end

        subgraph external [External Services]
            QdrantCloud[(Qdrant Cloud<br/>Optional managed alternative)]
            Voyage[Voyage API<br/>Recommended embeddings]
            OpenAI[OpenAI API<br/>Fallback embeddings]
        end
    end

    Users -->|HTTPS| APIDomain
    CloudAI -->|Streamable HTTP| MCPDomain
    Local -->|HTTPS| APIDomain

    MCPDomain --> MCPServer
    APIDomain --> FlaskAPI

    MCPServer -->|Internal<br/>automem.railway.internal:8001| FlaskAPI

    FlaskAPI -->|Internal<br/>falkordb.railway.internal:6379| FalkorDB
    FlaskAPI -->|Internal<br/>qdrant.railway.internal:6333| Qdrant
    FlaskAPI -.->|Optional alternative| QdrantCloud
    FlaskAPI --> Voyage
    FlaskAPI -.-> OpenAI

    Enrichment --> FalkorDB
    Enrichment -.-> QdrantCloud
    Enrichment -.-> Qdrant
    Consolidation --> FalkorDB

    FalkorDB --> Volume
    Qdrant --> QdrantVolume

    TCPProxy -.->|Optional<br/>Admin-only TCP access| FalkorDB
```

---

## How Updates Work

Once your services are running, Railway pulls new images automatically — no `git push`, no source rebuild on every commit:

| Service | Image | Update cadence |
|---|---|---|
| `automem` | `ghcr.io/verygoodplugins/automem:stable` | Auto-redeploy nightly |
| `mcp-automem` | `ghcr.io/verygoodplugins/mcp-automem:stable` | Auto-redeploy nightly |
| `qdrant` | `qdrant/qdrant:v1.11.3` | Pinned; upgrade deliberately |
| `falkordb` | `falkordb/falkordb:v4.20.7` | Pinned; upgrade deliberately |

> **Production recommendation:** For stateful services such as Qdrant and FalkorDB, prefer pinned image versions over mutable tags like `:latest` so Railway redeploys do not unexpectedly roll your database to a new release.
>
> **FalkorDB 6.0:** the `latest` tag moved to the 6.0 Rust engine on 2026-09-29, and a volume written by 4.x does not load on it. Stay on a `v4.x` tag until you have a backup and have tested the move on a copy of your data.
>
> The template has pinned FalkorDB to `v4.20.7` since 2026-12-25. Projects deployed before that still run `falkordb/falkordb:latest`. On FalkorDB 6, AutoMem 0.17.0 can't create its original-text index and `/health` reports `degraded`. Later releases create it on 4.x and 6.x.
### How `:stable` is built

Two GitHub Actions workflows publish to GHCR:

- **[`.github/workflows/docker-build.yml`](../.github/workflows/docker-build.yml)** — builds the AutoMem API image from `Dockerfile`
- **[`.github/workflows/docker-build-mcp-automem.yml`](../.github/workflows/docker-build-mcp-automem.yml)** — builds the MCP bridge image from `mcp-sse-server/Dockerfile`

Both workflows publish on every `v*` tag push (cut by [release-please](https://github.com/googleapis/release-please) when a release PR merges to `main`). On every release the workflows publish:

- `:vX.Y.Z`, `:vX.Y`, `:vX` — semver pointers
- `:sha-abcdef0` — short commit SHA
- `:latest` — every released main commit (don't use this in production; it tracks every release)
- **`:stable`** — same as the latest `vX.Y.Z`, the conservative pointer Railway tracks

### Tag strategy

| Tag | What it points at | When to use |
|---|---|---|
| `:stable` | Latest released `vX.Y.Z` | **Recommended for production** — what the Railway template uses |
| `:vX.Y.Z` | A specific release | Pin a known-good version after a regression |
| `:vX.Y` | Latest patch in a minor line | Stay on a minor version, accept patches |
| `:latest` | Latest released main commit | Same as `:stable` today, but no contractual guarantee — avoid in prod |
| `:sha-xxxxxxx` | A specific commit | Reproduce a single CI run for debugging |

### Operating the deploy

**Deploy a new release immediately (don't wait for nightly):**
Railway → service → **Deployments** → **Deploy latest**.

**Pin to a specific version:**
Service → **Settings** → **Source** → **Image** → change `:stable` to `:v0.16.0`. Railway will pull and redeploy.

**Roll back:**
Same flow — change the image tag to the prior `vX.Y.Z`, redeploy. Persistent volumes (FalkorDB data) are unaffected.

**Use the legacy MCP image path:**
`ghcr.io/verygoodplugins/automem/mcp-sse-server:stable` is dual-published from the same workflow and tracks the same release tags — existing services that use the old path keep working without changes.

---

## Post-Deploy Checklist

After deploying, complete these steps to fully configure AutoMem:

### Required: Add Your API Keys

1. **Go to `automem` → Variables**
2. **Set these variables:**

| Variable         | Required    | How to Get                                                           |
| ---------------- | ----------- | -------------------------------------------------------------------- |
| `VOYAGE_API_KEY` | Recommended | [Voyage API key](https://dash.voyageai.com/) for `voyage-4`          |
| `OPENAI_API_KEY` | Optional fallback | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `QDRANT_URL`     | Option A    | Qdrant Cloud URL — see [Qdrant Setup Guide](QDRANT_SETUP.md)         |
| `QDRANT_API_KEY` | Option A    | Qdrant Cloud API key                                                  |
| `QDRANT_HOST`    | Option B    | `qdrant` (self-hosted on Railway — see [Step 1b](#step-1b-qdrant-vector-database)) |

Set `EMBEDDING_PROVIDER=auto`, `VOYAGE_MODEL=voyage-4`, and `VECTOR_SIZE=1024` with the Voyage key. In auto mode, OpenAI is the API fallback. Do not rely on FastEmbed for Railway: its 1024d fallback can add roughly 4 GB RSS and materially increase the service cost. See [Voyage pricing](https://docs.voyageai.com/docs/pricing) for the current free-tier limits and rates.

👉 **Qdrant Cloud?** Follow the [Qdrant Setup Guide](QDRANT_SETUP.md) for step-by-step collection setup.
👉 **Self-hosted Qdrant?** See [Step 1b](#step-1b-qdrant-vector-database) — remember to set `QDRANT__SERVICE__HOST=::` on the Qdrant service.

3. **Redeploy** the automem after adding variables.

### Verify Deployment

```bash
# Check health (should show falkordb: connected)
curl https://your-automem.up.railway.app/health

# Store a test memory
curl -X POST "https://your-automem.up.railway.app/memory" \
  -H "Authorization: Bearer YOUR_AUTOMEM_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content": "Test memory from Railway", "tags": ["test"]}'
```

### MCP Bridge (Included)

The template includes **mcp-automem**, which exposes AutoMem as an MCP server over HTTPS. This enables cloud AI platforms to access your memories:

| Platform          | How to Connect                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------- |
| **Claude** (web, Desktop, mobile) | Settings → Connectors → Add custom connector → `https://your-sse.up.railway.app/mcp`, then OAuth sign-in or an `Authorization: Bearer TOKEN` header |
| **ChatGPT**       | Add custom MCP server → same URL → OAuth sign-in (needs `MCP_OAUTH_SECRET` on the bridge)                    |
| **Grok**          | grok.com Connectors → New Connector → Custom → same URL → OAuth sign-in (needs `MCP_OAUTH_SECRET`)           |
| **ElevenLabs**    | Agent config → MCP → same URL with an `Authorization: Bearer TOKEN` header                                    |

OAuth sign-in is off until you set `MCP_OAUTH_SECRET` on the `mcp-automem` service to 32 or more random characters (`openssl rand -base64 48`). A token in the URL is never accepted.

Once the bridge has a public domain, you can set `AUTOMEM_MCP_URL=https://<your-mcp-domain>/mcp` on the AutoMem API service. `GET /health` then reports the address as `mcp_url`, so clients can find the bridge. `/health` needs no authentication, so anyone who can reach the API can read the address. Leave the variable unset if you don't want that.

👉 **See [MCP_SSE.md](MCP_SSE.md)** for detailed setup per platform.

**Don't need the MCP bridge?** If you only use Cursor, Claude Code, or direct API access:

1. Go to Railway Dashboard → `mcp-automem` service
2. Click the three dots menu → **Delete Service**
3. This saves ~$2-3/month and has no impact on the core memory API

Claude Desktop can still use the local MCP package, but Anthropic now syncs connector state across Desktop, Claude.ai, and iOS. If you want one shared Claude connector, keep the Railway MCP bridge enabled and use the remote URL everywhere.

### Optional: Standalone Graph Viewer Service

Deploy `automem-graph-viewer` as a separate Railway service, then configure these on `automem`:

| Variable | Value |
|----------|-------|
| `ENABLE_GRAPH_VIEWER` | `true` |
| `GRAPH_VIEWER_URL` | `https://<your-viewer-domain>` |
| `VIEWER_ALLOWED_ORIGINS` | `https://<your-viewer-domain>` |

AutoMem keeps `/viewer` for compatibility and redirects/bootstraps users to the standalone viewer.
Use `/viewer` on `automem` as the public entrypoint; the standalone viewer is the backing service behind that route. Keep FalkorDB internal and avoid using direct public DB access as a viewer transport.

### Get Your API Tokens

Your tokens were auto-generated during deployment. Find them in:

- Railway Dashboard → `automem` → Variables
- Look for `AUTOMEM_API_TOKEN` and `ADMIN_API_TOKEN`

---

## Manual Setup (Recommended for Production)

### Step 1: Create FalkorDB Service with Persistence

1. **Create new service in Railway**

   - Click "+ New Service"
   - Select "Docker Image"
   - Image: `falkordb/falkordb:v4.20.7`

2. **Add persistent volume** (CRITICAL!)

   - Go to service → Settings → Volumes
   - Click "Add Volume"
   - Mount path: `/var/lib/falkordb/data`
   - This ensures data survives restarts

3. **Configure environment variables**:

   First create a shared variable named `FALKOR_PASSWORD` (Project Settings → Shared Variables). Give it a long random value made of letters and digits only. FalkorDB won't start if it is empty, and spaces or quotes break `REDIS_ARGS`.

   ```bash
   PORT=6379
   FALKOR_PASSWORD=${{shared.FALKOR_PASSWORD}}  # The shared variable you just created
   FALKOR_USERNAME=default
   FALKOR_HOST=${{RAILWAY_PRIVATE_DOMAIN}}
   FALKOR_PORT=${{PORT}}
   FALKOR_PUBLIC_HOST=${{RAILWAY_TCP_PROXY_DOMAIN}}
   FALKOR_PUBLIC_PORT=${{RAILWAY_TCP_PROXY_PORT}}
   REDIS_ARGS=--save 60 1 --appendonly yes --appendfsync everysec --requirepass ${{FALKOR_PASSWORD}}
   ```

   **Note**: Keep `--requirepass` in `REDIS_ARGS`. The FalkorDB image passes `REDIS_ARGS` to `redis-server` and never reads `FALKOR_PASSWORD`, so that variable on its own doesn't protect the database. Without `--requirepass`, FalkorDB accepts any connection that can reach it.

4. **Health check**: Leave blank/disabled (FalkorDB doesn't have HTTP endpoints). Railway monitors container status automatically.

5. **Note the internal URL**: `${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}`

### Step 1b: Qdrant Vector Database

Choose **one** of these options:

#### Option A: Qdrant Cloud (Managed)

Use [Qdrant Cloud](https://cloud.qdrant.io) for a fully managed vector database. See the [Qdrant Setup Guide](QDRANT_SETUP.md) for step-by-step instructions. Set `QDRANT_URL` and `QDRANT_API_KEY` on automem.

#### Option B: Self-Hosted Qdrant on Railway

Run Qdrant inside your Railway project for lower latency (internal networking, no HTTPS overhead) and simpler architecture.

1. **Create new service in Railway**

   - Click "+ New Service"
   - Select "Docker Image"
   - Image: `qdrant/qdrant:v1.11.3`

2. **Add persistent volume** (CRITICAL!)

   - Go to service → Settings → Volumes
   - Click "Add Volume"
   - Mount path: `/qdrant/storage`
   - This ensures vectors survive restarts

3. **Configure environment variables**:

   ```bash
   PORT=6333
   QDRANT__SERVICE__HOST=::
   ```

   > **⚠️ `QDRANT__SERVICE__HOST=::` is required.** Railway's internal networking uses IPv6. Qdrant defaults to binding `0.0.0.0` (IPv4 only), which silently refuses all internal connections. Setting `::` enables dual-stack (IPv6 + IPv4) binding. Without this, you'll get "Connection refused" errors that are extremely difficult to diagnose — DNS resolves fine, Qdrant logs show it's running, but no connections arrive.

4. **No health check needed**: Qdrant doesn't expose an HTTP health path that Railway can use. Container monitoring handles restarts.

5. **On automem**, set:

   ```bash
   QDRANT_HOST=qdrant   # Must match your Qdrant service name in Railway
   ```

   AutoMem constructs `http://qdrant:6333` automatically. No `QDRANT_URL` or `QDRANT_API_KEY` needed for internal networking.

   > **Note:** The hostname must match your Railway service name. If you named the service something other than "qdrant", use that name instead (e.g. `QDRANT_HOST=my-vector-db`). You can also use Railway's reference variable: `QDRANT_HOST=${{Qdrant.RAILWAY_PRIVATE_DOMAIN}}`.

### Step 2: Deploy AutoMem API

1. **Connect GitHub repo** or **Deploy from Docker**

   - If using GitHub: Connect repository and set root directory
   - If using Docker: Use existing Dockerfile

   > **Note:** Railway detects the repo's `Dockerfile` and builds from it. The repo has no `railway.json` or `railway.toml`: Railway [deprecated Config as Code](https://docs.railway.com/config-as-code) and stops reading those files on 2027-01-01. The health check in step 3 is a service setting that you set yourself.

2. **Configure environment variables**:

   **Option A: Variable References (template style)**

   ```bash
   # Database connections
   FALKORDB_HOST=${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}
   FALKORDB_PORT=6379
   FALKORDB_PASSWORD=${{FalkorDB.FALKOR_PASSWORD}}
   FALKORDB_GRAPH=memories

   # API authentication (Railway auto-generates secrets)
   AUTOMEM_API_TOKEN=${{shared.AUTOMEM_API_TOKEN}}
   ADMIN_API_TOKEN=${{shared.ADMIN_API_TOKEN}}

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
   # Option B: Self-hosted Qdrant on Railway (see Step 1b)
   # QDRANT_HOST=qdrant
   QDRANT_COLLECTION=memories

   # Port (REQUIRED - Flask needs explicit port)
   PORT=8001
   ```

   **Option B: Hardcoded Values (recommended for stability)**

   ```bash
   # Database connections - use actual values from FalkorDB service
   FALKORDB_HOST=falkordb.railway.internal
   FALKORDB_PORT=6379
   FALKORDB_PASSWORD=<copy-from-falkordb-service>
   FALKORDB_GRAPH=memories

   # API authentication - generate or copy from shared variables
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
   # Option B: Self-hosted Qdrant on Railway (see Step 1b)
   # QDRANT_HOST=qdrant
   QDRANT_COLLECTION=memories

   # Port (REQUIRED - Flask needs explicit port)
   PORT=8001
   ```

   **Note**: Hardcoded values (Option B) are more stable and easier to debug, while variable references (Option A) update automatically but can be harder to troubleshoot.

   **⚠️ Important**: `PORT=8001` is **required** for the automem service. Without it, Railway injects its own `PORT` and the API listens there, so connections from other services to `8001` fail.

3. **Set health check**:

   - Path: `/health`
   - Timeout: 100s

4. **Generate public domain**:
   - Settings → Networking → Generate Domain
   - Save your URL: `https://your-automem.up.railway.app`

### Step 3: Verify Deployment

```bash
# Check health
curl https://your-automem.up.railway.app/health

# Expected response:
{
  "status": "healthy",
  "falkordb": "connected",
  "qdrant": "connected",
  "memory_count": 1234,  # Added in recent versions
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

**Note**: `memory_count` field requires AutoMem commit from Oct 20, 2025 or later. For detailed analytics, use `/analyze` endpoint.

```bash
# Check detailed memory analytics
curl "https://your-automem.up.railway.app/analyze?api_key=YOUR_API_TOKEN"

# Shows:
# - Total memories by type (Context, Decision, Insight, etc.)
# - Entity frequency (projects, tools)
# - Confidence distribution
# - Temporal insights (activity by hour)
```

If you get `503`:

- Check FalkorDB is running and healthy
- Verify `FALKORDB_HOST` is the private domain (`falkordb.railway.internal`, or a reference that resolves to it)
- Confirm `FALKORDB_PASSWORD` matches between services
- Test connection: `railway logs --service automem | grep -i falkordb`

### Step 4: Store First Memory

```bash
export AUTOMEM_URL="https://your-automem.up.railway.app"
export AUTOMEM_TOKEN="your-api-token"

curl -X POST "$AUTOMEM_URL/memory" \
  -H "Authorization: Bearer $AUTOMEM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "First memory from Railway!",
    "tags": ["test", "deployment"],
    "importance": 0.8
  }'
```

---

## Data Persistence & Backups

### Persistent Volumes (Required)

Railway volumes ensure data survives:

- Service restarts
- Deployments
- Platform maintenance

**Volume Configuration**:

- Mount path: `/var/lib/falkordb/data`
- Minimum size: 1GB (adjust based on needs)
- Backed up automatically by Railway

### Automated Backups

Railway provides built-in volume backups for FalkorDB (automatic, one-click restore).

For comprehensive backups covering both FalkorDB and Qdrant with S3 upload:

👉 **See [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md)** for complete backup setup including:

- Railway volume backups (built-in)
- GitHub Actions automated backups (recommended, free)
- Manual backup scripts

### Disaster Recovery

If FalkorDB data is lost but Qdrant is intact:

```bash
# SSH into AutoMem service
railway run

# Run recovery script
python scripts/recover_from_qdrant.py

# This will:
# - Read all 636+ memories from Qdrant
# - Rebuild FalkorDB graph structure
# - Restore all relationships
```

---

## Standalone Graph Viewer (Public UI)

The production graph UI should be a separate Railway service in the same project, not bundled into the AutoMem API container. AutoMem core owns API/auth/data and keeps `/viewer/*` as the canonical entrypoint; that route bootstraps users into the standalone viewer, preserves hash tokens, and passes `server=<automem-origin>`.

1. **Create the viewer service**:

   - Image: `ghcr.io/verygoodplugins/automem-graph-viewer:stable`
   - Public domain: enabled
   - No database credentials, no `RAILWAY_PRIVATE_DOMAIN`, no FalkorDB/Qdrant variables
   - No `VITE_API_TARGET`, `VITE_BASE`, or `VITE_ENABLE_HAND_CONTROLS` in production

2. **Configure the AutoMem API service**:

   ```bash
   GRAPH_VIEWER_URL=https://your-viewer.up.railway.app
   VIEWER_ALLOWED_ORIGINS=https://your-viewer.up.railway.app
   ```

3. **Use `/viewer` on the API domain as the user-facing link**:

   ```text
   https://your-automem.up.railway.app/viewer/#token=<AUTOMEM_API_TOKEN>
   ```

Browser traffic must use public domains. Railway private networking is only for service-to-service traffic, so the viewer cannot call `automem.railway.internal` from the user's browser.

The standalone viewer should be served at `/`. Only use `VITE_BASE_PATH=/viewer/` for a different deployment model where the built viewer assets are actually hosted under `/viewer/` on the API origin.

---

## Optional: FalkorDB Browser (Admin / Debug)

For low-level graph debugging by operators (separate from the public standalone graph-viewer):

1. **Create new service**:

   - Image: `falkordb/falkordb-browser:latest`
   - Port: 3000

2. **Configure connection**:

   ```bash
   FALKORDB_URL=redis://default:${{FalkorDB.FALKOR_PASSWORD}}@${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}:6379
   ```

3. **Access**:
   - Prefer private networking / access-controlled exposure (for example Cloudflare Access)
   - Avoid treating this as the public product viewer path
   - Visual query builder included

---

## Monitoring & Health Checks

### Built-in Health Endpoint

```bash
# Check system health
curl https://your-automem.up.railway.app/health

# Response includes:
# - FalkorDB connection status
# - Qdrant connection status
# - Memory count
# - Timestamp
```

### Automated Health Monitoring

Deploy health monitor as separate service:

```bash
# In new Railway service
docker run automem/health-monitor \
  -e AUTOMEM_API_URL=${{AutoMemAPI.RAILWAY_PUBLIC_DOMAIN}} \
  -e CHECK_INTERVAL=300
```

This will:

- Monitor FalkorDB/Qdrant health every 5min
- Check memory count consistency
- Auto-trigger recovery if >5% drift detected
- Send alerts via webhook (configure ALERT_WEBHOOK_URL)

---

## Cost Optimization

**Recommended Railway Plan**: Pro ($20/mo)

**Service Sizing**:

- **automem**: 512MB RAM, 0.5 vCPU (~$5/mo)
- **FalkorDB**: 1GB RAM, 1 vCPU + 2GB volume (~$10/mo)
- **mcp-automem**: 256MB RAM, 0.25 vCPU (~$2-3/mo)
- **Qdrant** (choose one):
  - *Cloud*: Free tier (1GB) or $25/mo (10GB)
  - *Self-hosted on Railway*: ~$3-5/mo (256MB RAM + 1GB volume)

**Total**: ~$17-40/month depending on usage

**Cost Saving Tips**:

- Self-host Qdrant on Railway to avoid Qdrant Cloud costs and reduce latency
- Or use Qdrant Cloud free tier initially
- Start with smaller FalkorDB volume (1GB)
- Use Railway's usage-based pricing (scales down when idle)
- **Remove mcp-automem** if you only use Cursor/Claude Desktop (saves ~$2-3/mo)

---

## Troubleshooting

### Connection Issues

**Problem**: API can't connect to FalkorDB

**Solution**:

```bash
# Check internal networking
railway logs --service automem | grep FalkorDB

# Verify private domain
echo $FALKORDB_HOST  # Should be: falkordb.railway.internal

# Test connection
railway run --service automem
> redis-cli -h $FALKORDB_HOST -p 6379 -a $FALKORDB_PASSWORD ping
```

### Service Connection Refused (ECONNREFUSED)

**Problem**: SSE or other services get "fetch failed" or "ECONNREFUSED" when connecting to automem

**Symptoms**:

```
Error: connect ECONNREFUSED fd12:ca03:42be:0:1000:50:1079:5b6c:8001
```

**Causes & Solutions**:

1. **Missing PORT variable** (most common):

   - Check automem variables: `PORT` must be set to `8001`
   - Without it, Railway injects its own `PORT` and the API listens there instead of on `8001`
   - **Fix**: Add `PORT=8001` to automem environment variables and redeploy

2. **IPv6 binding issue** (fixed in latest code):

   - Railway internal networking uses IPv6
   - Older AutoMem versions bound to IPv4 only (`0.0.0.0`)
   - **Fix**: Update to latest code (Flask now binds to `::` for IPv6 dual-stack)
   - Check startup logs should show: `* Running on http://[::1]:8001`

3. **Wrong internal hostname**:
   - Verify `AUTOMEM_API_URL` in SSE service matches automem's `RAILWAY_PRIVATE_DOMAIN`
   - Should be: `http://automem.railway.internal:8001`

### Qdrant "Connection Refused" on Internal Networking

**Problem**: automem can't connect to self-hosted Qdrant via internal networking. Health endpoint shows `qdrant: "disconnected"`, logs show `Connection refused (errno 111)`.

**Root cause**: Railway's internal networking uses **IPv6**, but Qdrant's Docker image binds to `0.0.0.0` (IPv4 only) by default. The internal hostname resolves to an IPv6 address, but Qdrant isn't listening on IPv6 — the kernel refuses the connection before it ever reaches the Qdrant process. This is why Qdrant logs show zero incoming connection attempts even though DNS resolves correctly.

**Fix**: Set this environment variable on the **Qdrant service** (not automem):

```bash
QDRANT__SERVICE__HOST=::
```

`::` is the IPv6 equivalent of `0.0.0.0` — it enables dual-stack binding (IPv6 + IPv4). Redeploy Qdrant after setting this.

**Also verify** on automem:
- `QDRANT_HOST=qdrant` (Railway resolves short service names internally)
- Or `QDRANT_URL=http://qdrant:6333` (explicit URL form)
- Do NOT use `https://` for internal connections

### Variable Reference Issues

**Problem**: Variables using `${{...}}` syntax not resolving (showing literal `${{...}}` in logs)

**Cause**: The reference doesn't match a service or variable in your project. References work in any service, whether it came from the template or you set it up by hand.

**Solution**: Check each reference against the real names. Write the service name the way it appears in your project. The template's service is `falkordb`.

```bash
# Another service's variable: <service name>.<variable>
FALKORDB_HOST=${{falkordb.RAILWAY_PRIVATE_DOMAIN}}
FALKORDB_PASSWORD=${{falkordb.FALKOR_PASSWORD}}

# A shared variable
FALKOR_PASSWORD=${{shared.FALKOR_PASSWORD}}

# A variable on the same service
FALKOR_PORT=${{PORT}}
```

A hardcoded value (`FALKORDB_HOST=falkordb.railway.internal`) works too, but you then have to change it by hand in every service that holds a copy. That matters most for `FALKORDB_PASSWORD`: a stale copy locks AutoMem out of FalkorDB.

### Data Loss

**Problem**: FalkorDB restarted and lost data

**Cause**: No persistent volume configured

**Solution**:

1. Add volume to FalkorDB service (Settings → Volumes)
2. Run recovery: `python scripts/recover_from_qdrant.py`
3. Redeploy FalkorDB service

### High Memory Usage

**Problem**: FalkorDB using too much RAM

**Solution**: Give the `falkordb` service more memory. FalkorDB holds the whole graph in memory, under a single key.

**Don't add an eviction policy.** With `--maxmemory` and `--maxmemory-policy allkeys-lru`, Redis evicts that one key at the limit and the whole graph is gone. Writes keep succeeding, so nothing tells you.

If you need a ceiling, set `--maxmemory` alone and keep the default `noeviction` policy. It is a threshold, not a hard cap: a write that is already running can take memory past it. After that FalkorDB refuses `GRAPH.QUERY` calls with an out-of-memory error, which fails AutoMem's graph reads and writes until you raise it, and the data stays. Leave headroom below the service's own memory limit.

```bash
# Add --maxmemory to the value you already have. Setting REDIS_ARGS to that
# flag alone drops --requirepass and the persistence flags.
REDIS_ARGS=--save 60 1 --appendonly yes --appendfsync everysec --requirepass ${{FALKOR_PASSWORD}} --maxmemory 512mb
```

---

## Security Best Practices

1. **Make FalkorDB require its password.** Set `FALKOR_PASSWORD` (Railway auto-generates) and pass it with `--requirepass ${{FALKOR_PASSWORD}}` in `REDIS_ARGS`.
2. **Use Railway's private networking** for service-to-service
3. **Don't expose FalkorDB publicly** (use private domain only)
4. **Rotate API tokens** periodically via Railway dashboard
5. **Enable Railway's Audit Logs** (Enterprise plan)

**Deployed from the template before 2026-12-25?** That template generated `FALKOR_PASSWORD` and never passed it to FalkorDB, so the database accepts connections without a password. It also gave the `falkordb` service a public domain. To fix an existing project:

1. Check that the `automem` service's `FALKORDB_PASSWORD` has the same value as the `falkordb` service's `FALKOR_PASSWORD`. The template sets it to `${{falkordb.FALKOR_PASSWORD}}`. A missing or different value only works today because FalkorDB isn't checking it. The same goes for anything else that connects to FalkorDB, such as the graph viewer or a backup job.
2. On the `falkordb` service, add ` --requirepass ${{FALKOR_PASSWORD}}` to the end of `REDIS_ARGS`.
3. Under Settings → Networking, remove the `falkordb` service's public domain and any TCP proxy.
4. Redeploy `falkordb`.

Then check both sides. `/health` on the API should still report `"falkordb": "connected"`. In a shell on the `falkordb` service, `redis-cli ping` should answer `NOAUTH Authentication required.` instead of `PONG`.

**Note on Service Naming**: Railway's internal DNS is based on the service name (e.g., `automem.railway.internal`). If you rename a service, its `RAILWAY_PRIVATE_DOMAIN` updates automatically, but you'll need to update any hardcoded hostnames in other services' environment variables.

---

## Next Steps

- [ ] Set up monitoring alerts (see [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md))
- [ ] Configure automated backups (see [MONITORING_AND_BACKUPS.md](MONITORING_AND_BACKUPS.md))
- [x] Add Remote MCP server integration — see docs/MCP_SSE.md
- [x] Add standalone graph-viewer companion-service setup
- [ ] Deploy FalkorDB Browser only for admin/debug workflows
- [ ] Set up staging environment

**Questions?** Open an issue: https://github.com/verygoodplugins/automem/issues
