# Installation & Deployment Guide

Complete setup instructions for AutoMem across all environments.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Deployment](#deployment)
  - [Railway (Recommended)](#railway-recommended)
  - [Floo](#floo)
  - [Docker Compose (Local)](#docker-compose-local)
  - [Bare API (Development)](#bare-api-development)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Migration](#migration)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

- **Python 3.10+** (the codebase supports 3.10 and newer; local bootstrap is standardized on 3.12)
- **Docker & Docker Compose** (for bundled stack)
- **Railway CLI** (optional, only needed if you prefer the terminal over the dashboard): `npm i -g @railway/cli`

---

## Quick Start

### Local Development (Recommended)

```bash
# Clone repository
git clone https://github.com/verygoodplugins/automem.git
cd automem

# Create virtual environment (standardized on Python 3.12 for local dev)
make install
source .venv/bin/activate  # On Windows (WSL or Git Bash): same command; native cmd: .venv\Scripts\activate.bat; PowerShell: .venv\Scripts\Activate.ps1

# Start all services (FalkorDB + Qdrant + API)
make dev
```

`make install` looks for `python3.12` first (and a few common install locations), then falls back to `python3` if it is already 3.12. It exits with an error only when no Python 3.12 interpreter can be found. Override the interpreter with the `AUTOMEM_PYTHON` environment variable (accepts a bare command name or an absolute path).

**Services:**

- API: `http://localhost:8001`
- FalkorDB: `localhost:6379`
- Qdrant: `localhost:6333`
- FalkorDB Browser (official local graph UI): `http://localhost:3000`

`/viewer` is not the local FalkorDB browser. It redirects/bootstraps to a standalone graph viewer only when `GRAPH_VIEWER_URL` is configured.

**Optional Enhancement:**

Install spaCy for richer entity extraction:

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

---

## Deployment

### Railway (Recommended)

**What is Railway?** Cloud hosting platform (like Heroku, but modern) where your AutoMem service runs 24/7 in containers.

**Cost breakdown:**

- ✅ **$5 free credits** for 30-day trial (no credit card required)
- ✅ **~$0.50/month** typical AutoMem usage after trial
- ✅ **$1/month minimum** if you use less than that
- ✅ **No image-build cost** — services pull pre-built Docker images from GitHub Container Registry, so you only pay Railway compute

---

#### Should You Deploy to Railway?

**✅ Deploy to Railway if you:**

- **Use multiple devices** - Access same memories from laptop, desktop, mobile
- **Collaborate with a team** - Share memories across team members
- **Want always-on availability** - Don't want to start Docker containers daily
- **Need remote access** - Use AI tools on tablet/phone without local services
- **Value simplicity** - Set it once, forget about it

**🏠 Stick with local if you:**

- **Work on one machine** - Don't need cross-device sync
- **Privacy first** - Keep all memories on your hardware
- **Have Docker skills** - Comfortable managing local services
- **Prefer zero cost** - No cloud bills, just local compute
- **Developing/testing** - Local is faster for iteration

<!-- Screenshot placeholder: docs/img/railway-services.png — Railway dashboard showing the production service group (automem, automem-graph-viewer, mcp-automem, qdrant, falkordb). Capture once and host in-repo so this stops depending on a fragile GitHub user-attachment URL. -->
_Screenshot pending: Railway services dashboard image will be added at `docs/img/railway-services.png` once captured._

---

#### Option A: One-Click Deploy ⭐ (Fastest)

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/deploy/automem-ai-memory-service?referralCode=VuFE6g&utm_medium=integration&utm_source=github&utm_campaign=generic)

**What this does:**

- Creates the core Railway services from pre-built Docker images:
  - `automem` ← `ghcr.io/verygoodplugins/automem:stable`
  - `mcp-automem` ← `ghcr.io/verygoodplugins/mcp-automem:stable`
  - `qdrant` ← `qdrant/qdrant:latest`
  - `falkordb` ← `falkordb/falkordb:v4.20.7`
- The standalone graph viewer is a companion service to add after the core deploy:
  - `automem-graph-viewer` ← `ghcr.io/verygoodplugins/automem-graph-viewer:stable`
- Sets up persistent storage and volumes
- Generates secure API tokens (`AUTOMEM_API_TOKEN`, `ADMIN_API_TOKEN`)
- Configures internal networking (`FALKORDB_HOST`, `FALKORDB_PORT`)
- Generates public domain automatically

**After clicking:**

1. Sign in with GitHub (if not logged in)
2. Review environment variables
3. Add `VOYAGE_API_KEY` for the recommended `voyage-4` embeddings (OpenAI is supported as the API fallback)
4. Click **"Deploy"**
5. Wait ~60 seconds for deployment to complete ✅

**Next:** Skip to [Get Your AutoMem URL](#get-your-automem-url) below to get your endpoint.

---

#### How Updates Work

Once deployed, your Railway services pull updates automatically — no `git push`, no rebuild on every commit:

| Service | Image | Update cadence |
|---|---|---|
| `automem` | `ghcr.io/verygoodplugins/automem:stable` | Auto-redeploy nightly |
| `automem-graph-viewer` | `ghcr.io/verygoodplugins/automem-graph-viewer:stable` | Auto-redeploy nightly |
| `mcp-automem` | `ghcr.io/verygoodplugins/mcp-automem:stable` | Auto-redeploy nightly |
| `qdrant` | `qdrant/qdrant:latest` | Auto-redeploy nightly |
| `falkordb` | `falkordb/falkordb:v4.20.7` | Pinned; upgrade deliberately |

The `:stable` tag always points at the most recent `vX.Y.Z` release tag. New releases ship through [release-please](https://github.com/googleapis/release-please) — when a release PR is merged to `main`, GitHub Actions builds the image, publishes the new version (`v0.16.0`, `v0.16`, `v0`), and re-points `:stable`. See [`CHANGELOG.md`](CHANGELOG.md) for the release history.

**Want to ship faster than nightly?** In Railway, click the service → **Deployments** → **Deploy latest** to pull `:stable` immediately.

**Want to pin a specific version?** Edit the service's image (Settings → Source → Image) from `:stable` to `:v0.16.0` (or any published `vX.Y.Z`). Roll back the same way.

**Using the legacy MCP image path?** `ghcr.io/verygoodplugins/automem/mcp-sse-server:stable` is dual-published from the same workflow and tracks the same release tags — existing deployments keep working without changes.

---

#### Option B: Manual Setup (Advanced)

<details>
<summary><b>Need more control? Click to expand manual deployment steps</b></summary>

#### Step 1: Prerequisites

```bash
# Install Railway CLI
npm i -g @railway/cli

# Log in
railway login

# (Optional) Initialize project
railway init
```

#### Step 2: Provision FalkorDB

1. Create new Railway service:

   - Image: `falkordb/falkordb:v4.20.7`
   - Add persistent volume (critical for data persistence)

2. Note the internal connection details (shown in service settings)

3. **Optional**: Set `REDIS_PASSWORD` for authentication

Railway automatically exposes:

- `REDIS_HOST`
- `REDIS_PORT`
- `REDIS_PASSWORD`

Reference these in AutoMem config via `${{service.<name>.internalHost}}`

#### Step 3: Deploy AutoMem from the published Docker image

1. **Create a new Railway service from the AutoMem image:**

   - In Railway → **+ New** → **Deploy from Docker image**
   - Image: `ghcr.io/verygoodplugins/automem:stable`
   - (Optional) pin a specific version with `:v0.16.0` instead of `:stable`
   - Add a public domain: **Settings → Networking → Generate Domain**

2. Configure environment variables:

   | Variable            | Description                           | Required        |
   | ------------------- | ------------------------------------- | --------------- |
   | `AUTOMEM_API_TOKEN` | Auth token for all client calls       | ✅ Yes          |
   | `ADMIN_API_TOKEN`   | Token for admin/enrichment endpoints  | ✅ Yes          |
   | `FALKORDB_HOST`     | Internal hostname of FalkorDB service | ✅ Yes          |
   | `FALKORDB_PORT`     | FalkorDB port (usually `6379`)        | ✅ Yes          |
   | `VOYAGE_API_KEY`    | Recommended API key for `voyage-4` embeddings | Recommended |
   | `OPENAI_API_KEY`    | OpenAI-compatible embedding fallback  | Optional        |
   | `EMBEDDING_PROVIDER` | Provider selection (`auto` prefers Voyage) | `auto`     |
   | `FALKORDB_PASSWORD` | Password if set on FalkorDB           | If enabled      |
   | `QDRANT_URL`        | Qdrant Cloud endpoint                 | Optional        |
   | `QDRANT_API_KEY`    | Qdrant API key                        | If using Qdrant |

3. Verify deployment:

   ```bash
   curl https://your-automem.up.railway.app/health
   ```

   Expected: `{"status": "healthy"}`
   `503` = FalkorDB connection issue (check host/port/password)

4. (Optional) Add the MCP bridge service the same way:

   - Image: `ghcr.io/verygoodplugins/mcp-automem:stable`
   - Set `AUTOMEM_API_URL` to the internal URL of `automem` (e.g. `http://automem.railway.internal:8001`)
   - Do not set `AUTOMEM_API_TOKEN` on the bridge. Callers send that token on each request (`Authorization: Bearer` or `X-API-Key`)
   - To let ChatGPT and grok.com connect, set `MCP_OAUTH_SECRET` to 32 or more random characters. They have no documented field for a request header, so they need OAuth. Grok Bot's own documentation describes both OAuth and request headers; neither has been verified with AutoMem. See [docs/MCP_SSE.md](docs/MCP_SSE.md#authentication)
   - Generate a public domain so cloud AI clients (ChatGPT, Claude.ai, ElevenLabs) can reach it

#### Step 4: Add the Graph Viewer companion service

1. **Create a new Railway service from the Graph Viewer image:**

   - In Railway → **+ New** → **Deploy from Docker image**
   - Image: `ghcr.io/verygoodplugins/automem-graph-viewer:stable`
   - Add a public domain: **Settings → Networking → Generate Domain**

2. **Wire the API service to the viewer domain:**

   Set these on the `automem` API service, then redeploy/restart the API:

   ```bash
   GRAPH_VIEWER_URL=https://your-viewer.up.railway.app
   VIEWER_ALLOWED_ORIGINS=https://your-viewer.up.railway.app
   ```

3. **Leave database and private-network credentials off the viewer service.**

   The viewer is browser-side UI. It calls the public AutoMem API URL supplied by `/viewer` bootstrap (`?server=<automem-origin>`) or by the token prompt. Railway private domains such as `*.railway.internal` only work for service-to-service traffic and cannot be reached by a user's browser.

   The standalone viewer service normally needs no Railway variables. Do not set `VITE_API_TARGET`, `VITE_BASE`, or `VITE_ENABLE_HAND_CONTROLS` in production. `VITE_API_TARGET` is only for the local Vite dev proxy, `VITE_BASE` is not a supported variable, and hand controls are controlled by the UI at runtime.

#### Get Your AutoMem URL

1. Click on your **automem** service (the API, not FalkorDB)
2. Go to **"Settings"** tab
3. Scroll to **"Networking"** → **"Public Networking"**
4. Click **"Generate Domain"** (if not already generated)
5. **Copy the URL** - looks like: `automem-production-abc123.up.railway.app`

**✅ Save this URL!** You'll need it for connecting your AI tools.

</details>

---

#### What You Just Built

```mermaid
flowchart TB
    subgraph devices [Your AI Tools]
        Laptop[💻 Laptop]
        Desktop[🖥️ Desktop]
        Mobile[📱 Mobile]
        Tablet[📱 Tablet]
    end

    subgraph railway [Railway Cloud - Your Free Tier]
        direction TB

        Domain[Public Domain<br/>your-url.up.railway.app<br/>HTTPS Port 443]
        ViewerDomain[Viewer Public Domain<br/>viewer-url.up.railway.app<br/>HTTPS Port 443]

        subgraph services [Services]
            API[AutoMem API<br/>Flask Service<br/>Internal Port 8001]
            Viewer[Graph Viewer<br/>React/Three.js<br/>Static Service]
            MCP[MCP Bridge<br/>Remote Clients]
            FalkorDB[(FalkorDB<br/>Graph Database<br/>Port 6379)]
            Qdrant[(Qdrant<br/>Vector Store<br/>Port 6333)]
            Volume[Persistent Volume<br/>Data Storage]
        end

        Domain -->|Routes to| API
        ViewerDomain -->|Routes to| Viewer
        API -->|/viewer bootstrap| ViewerDomain
        Viewer -->|Browser API calls public domain| Domain
        MCP -->|Internal API calls| API
        API -->|Internal networking| FalkorDB
        API -->|Internal networking| Qdrant
        FalkorDB -->|Mounts| Volume
    end

    Laptop -->|HTTPS| Domain
    Desktop -->|HTTPS| Domain
    Mobile -->|HTTPS| Domain
    Tablet -->|HTTPS| Domain

    Cloud[☁️ Access from anywhere<br/>Any device, anytime]

    devices -.->|Always available| Cloud
    railway -.->|24/7 uptime| Cloud
```

#### Verify Deployment

Test that everything works:

```bash
# Replace with YOUR Railway URL
curl https://automem-production-abc123.up.railway.app/health
```

**Expected response:**

```json
{ "status": "healthy", "falkordb": "connected" }
```

**Got an error?**

- `503 Service Unavailable` = FalkorDB can't connect. Check:
  - `FALKORDB_HOST` is set to `falkordb.railway.internal` or `${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}`
  - FalkorDB service is running (green dot in Railway dashboard)
  - Persistent volume is mounted at `/data`
- `401 Unauthorized` = You're trying a protected endpoint. `/health` should work without auth.

#### Next Steps

1. **Store first memory**:

```bash
curl -X POST https://your-automem.railway.app/memory \
  -H "Authorization: Bearer $AUTOMEM_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content":"First memory from Railway","importance":0.7}'
```

2. **Connect your AI tools** - Use your Railway URL in:

   - [AutoMem MCP Client](https://github.com/verygoodplugins/mcp-automem)
   - Remote MCP for ChatGPT/Claude.ai/ElevenLabs: see docs/MCP_SSE.md
   - Claude Desktop, Cursor, Claude Code, etc.

3. **Set up monitoring** (optional): See [Health Monitoring Guide](docs/HEALTH_MONITORING.md)

👉 **[Full Railway Guide](docs/RAILWAY_DEPLOYMENT.md)** - Advanced configuration, monitoring, troubleshooting
👉 **[Post-Deploy Checklist](docs/RAILWAY_DEPLOYMENT.md#post-deploy-checklist)** - Step-by-step verification

---

### Floo

**What is Floo?** A platform for shipping and running production web apps with your agent: hosting, Postgres, auth, scheduled jobs, and storage, managed through the Floo MCP server (`https://api.getfloo.com/mcp`) instead of a hosting dashboard. Floo offers a 7-day free trial; after that, pricing is usage-based.

On Floo, AutoMem runs as the same small group of apps as the Railway setup, using the same pre-built Docker images:

- `automem` — the API (`ghcr.io/verygoodplugins/automem:stable`, port 8001, health check `/health`)
- `mcp-automem` — the MCP bridge (`ghcr.io/verygoodplugins/mcp-automem:stable`, port 8080)
- `falkordb` — graph database (`falkordb/falkordb:v4.20.7`, persistent storage at `/var/lib/falkordb/data`)
- `qdrant` — vector database (`qdrant/qdrant:v1.11.3`, persistent storage at `/qdrant/storage`), or Qdrant Cloud via `QDRANT_URL`/`QDRANT_API_KEY`

Environment variables are identical to the Railway setup; only the internal hostnames change (`FALKORDB_HOST=falkordb`, `QDRANT_HOST=qdrant`, `AUTOMEM_API_URL=http://automem:8001`). `PORT=8001` is required on `automem`, as on Railway.

👉 **[Full Floo Guide](docs/FLOO_DEPLOYMENT.md)** - Service-by-service setup, post-deploy checklist, troubleshooting

---

### Docker Compose (Local)

**Before upgrading**, check your shell and project `.env` for
`AUTOMEM_API_HOST_PORT`. A port number alone still works. If it includes an
address, split the setting before running Compose, even for a local-only
installation. For example, replace `AUTOMEM_API_HOST_PORT=127.0.0.1:8011`
with these two lines in the same environment.

```dotenv
AUTOMEM_API_BIND_ADDRESS=127.0.0.1
AUTOMEM_API_HOST_PORT=8011
```

If other machines connect to your API, follow the upgrade steps below before
starting the stack.

For a new local installation, start the stack with either command.

```bash
# Start all services
make dev

# Or manually with docker compose
docker compose up -d
```

**docker-compose.yml** includes:

- AutoMem Flask API (port 8001)
- FalkorDB (port 6379)
- Qdrant HTTP and gRPC (ports 6333 and 6334)
- FalkorDB Browser via FalkorDB built-in UI (port 3000)

All five host ports bind to `127.0.0.1` by default. Containers still reach each
other over the Compose network. To use a different local API port, set
`AUTOMEM_API_HOST_PORT=8011` in the project's `.env` and connect to
`http://127.0.0.1:8011`. The API still listens on port 8001 inside the container.

**Upgrading an existing installation** — Older Compose files published the API
on all host interfaces. After the API container is recreated, clients on other
machines will lose access unless you explicitly choose a network address.
Updating the checkout alone leaves running containers unchanged.

If you need access from another machine, take these steps before recreating the API.

1. Set separate, random `AUTOMEM_API_TOKEN` and `ADMIN_API_TOKEN` values in the
   project's `.env`. Run `openssl rand -hex 32` once for each value. Give normal
   clients only the API token. Unset or empty values select the public
   development credentials `test-token` and `test-admin-token`.
2. Restrict access to trusted clients and use an encrypted connection. Set
   `AUTOMEM_API_BIND_ADDRESS` to the host IP those clients use. For example,
   `AUTOMEM_API_BIND_ADDRESS=192.168.1.10` works if the host owns that address.
   Use `0.0.0.0` only if you intend to publish on every IPv4 interface. Keep
   `AUTOMEM_API_HOST_PORT` as a port number alone.

Apply changes from the same project directory with the same Compose environment
you used to start the stack. The first command recreates the API when its
configuration changes. The second applies any pending database binding changes,
which briefly interrupts database connections. Both keep named data volumes.

```bash
docker compose up -d --no-deps flask-api
docker compose up -d --no-deps falkordb qdrant
docker compose ps
```

Check the published addresses in `docker compose ps` and request `/health` at
the configured API address. The guided installer's existing-server update
rebuilds the API only, so it leaves the database bindings unchanged.

`AUTOMEM_DB_BIND_ADDRESS` controls FalkorDB, its browser, and Qdrant separately.
Leave it on loopback for remote API access. Secure the database ports with
authentication and network controls before publishing them on another interface.
For either bind address, put IPv6 addresses in brackets, such as `[::1]`.
Localhost binding limits network exposure but does not authenticate local users.
Use Docker Engine 28 or newer because [older releases have a localhost-publishing
limitation](https://docs.docker.com/engine/network/port-publishing/).

Stop services:

```bash
make stop
# Or: docker compose down
```

---

### Bare API (Development)

Run API without Docker (requires external FalkorDB):

```bash
# Activate virtual environment
source .venv/bin/activate

# Set connection details
export FALKORDB_HOST=localhost
export FALKORDB_PORT=6379
export PORT=8001

# Optional: Qdrant configuration (pick one)
export QDRANT_URL=http://localhost:6333    # Full URL (Qdrant Cloud or explicit)
# export QDRANT_HOST=localhost             # OR just hostname (auto-constructs URL)
# export QDRANT_API_KEY=your_key           # Only needed for Qdrant Cloud

# Run API
python app.py
```

Without Qdrant, semantic vector storage is unavailable. With Qdrant and `EMBEDDING_PROVIDER=auto`, AutoMem tries configured Voyage, OpenAI, explicitly configured Ollama, and then local FastEmbed. For Railway, configure Voyage rather than depending on the FastEmbed fallback.

---

## Configuration

### Environment Variables

AutoMem loads configuration from:

1. Process environment
2. `.env` in project root
3. `~/.config/automem/.env`

#### Core Settings

| Variable            | Description                         | Default     |
| ------------------- | ----------------------------------- | ----------- |
| `PORT`              | API server port                     | `8001`      |
| `FALKORDB_HOST`     | FalkorDB hostname                   | `localhost` |
| `FALKORDB_PORT`     | FalkorDB port                       | `6379`      |
| `FALKORDB_PASSWORD` | FalkorDB password (if auth enabled) | _unset_     |
| `FALKORDB_GRAPH`    | Graph database name                 | `memories`  |

#### Authentication

| Variable            | Description                                     | Default            |
| ------------------- | ----------------------------------------------- | ------------------ |
| `AUTOMEM_API_TOKEN` | Required for all endpoints except `/health`. Outside the test suite, an unset token returns 503 instead of leaving the API open. | _unset_ (required) |
| `ADMIN_API_TOKEN`   | Required for `/admin/*` and enrichment controls | _unset_ (required) |

**Client authentication methods** (in order of preference):

1. `Authorization: Bearer <token>` header
2. `X-API-Key: <token>` header
3. `?api_key=<token>` query parameter

Admin operations additionally require `X-Admin-Token: <admin_token>` header.

#### Vector Search (Optional)

| Variable            | Description                           | Default    |
| ------------------- | ------------------------------------- | ---------- |
| `QDRANT_URL`        | Qdrant Cloud endpoint (takes precedence over `QDRANT_HOST`) | _unset_ |
| `QDRANT_HOST`       | Qdrant hostname for self-hosted (auto-constructs `http://host:port`) | _unset_ |
| `QDRANT_PORT`       | Qdrant port (used with `QDRANT_HOST`) | `6333`     |
| `QDRANT_API_KEY`    | Qdrant authentication (if API-key auth is enabled) | _optional_ |
| `QDRANT_COLLECTION` | Qdrant collection name                | `memories` |
| `VECTOR_SIZE`       | Embedding dimension                   | `1024`     |
| `EMBEDDING_PROVIDER`| Embedding provider selection          | `auto`     |
| `EMBEDDING_MODEL`   | OpenAI embedding model                | `text-embedding-3-small` |
| `VOYAGE_API_KEY`    | Voyage API key (Voyage provider)      | _unset_    |
| `VOYAGE_MODEL`      | Voyage model (Voyage provider)        | `voyage-4` |
| `VOYAGE_INPUT_TYPES`| Voyage `input_type` roles: `query` (recall only), `off`, or `both` (requires re-embed) | `query` |
| `OPENAI_API_KEY`    | API key (OpenAI or compatible provider) | _unset_  |
| `OPENAI_BASE_URL`   | Custom endpoint for OpenAI-compatible providers | _unset_ |
| `OLLAMA_BASE_URL`   | Ollama endpoint for intentional local/self-hosted use | `http://localhost:11434` |
| `OLLAMA_MODEL`      | Pulled Ollama embedding model         | `nomic-embed-text` |

👉 **New to Qdrant?** See the [Qdrant Setup Guide](docs/QDRANT_SETUP.md) for setup options (self-hosted on Railway or Qdrant Cloud).

> **Upgrade safety:** `VECTOR_SIZE_AUTODETECT=true` (default) adopts an existing collection dimension to avoid a startup mismatch. It does not migrate vectors: changing embedding provider or model requires recreating the collection and re-embedding, even when both models are 1024d.
>
> The recommended setup is Voyage (`voyage-4`) at 1024d. If Voyage is unavailable, an OpenAI-compatible provider is the API fallback. Use FastEmbed only for intentional local/self-hosted deployments; its 1024d cloud fallback can add roughly 4 GB RSS and materially increase hosting cost.

#### Enrichment Pipeline

| Variable                             | Description                        | Default          |
| ------------------------------------ | ---------------------------------- | ---------------- |
| `ENRICHMENT_MAX_ATTEMPTS`            | Retry limit for failed enrichments | `3`              |
| `ENRICHMENT_SIMILARITY_LIMIT`        | Number of semantic neighbors       | `5`              |
| `ENRICHMENT_SIMILARITY_THRESHOLD`    | Min cosine score for `SIMILAR_TO`  | `0.8`            |
| `ENRICHMENT_IDLE_SLEEP_SECONDS`      | Sleep when queue empty             | `2`              |
| `ENRICHMENT_FAILURE_BACKOFF_SECONDS` | Backoff between retries            | `5`              |
| `ENRICHMENT_ENABLE_SUMMARIES`        | Auto-generate summaries            | `true`           |
| `ENRICHMENT_SPACY_MODEL`             | spaCy model for entities           | `en_core_web_sm` |

#### Consolidation Engine

| Variable                                   | Description                             | Default           |
| ------------------------------------------ | --------------------------------------- | ----------------- |
| `CONSOLIDATION_DECAY_INTERVAL_SECONDS`     | Decay cycle frequency                   | `3600` (1 hour)   |
| `CONSOLIDATION_DECAY_IMPORTANCE_THRESHOLD` | Min importance to process (empty = all) | `0.3`             |
| `CONSOLIDATION_CREATIVE_INTERVAL_SECONDS`  | Creative association cycle              | `3600` (1 hour)   |
| `CONSOLIDATION_CLUSTER_INTERVAL_SECONDS`   | Clustering cycle                        | `21600` (6 hours) |
| `CONSOLIDATION_FORGET_INTERVAL_SECONDS`    | Forgetting cycle                        | `86400` (1 day)   |

#### Search Scoring (Advanced)

| Variable                | Description                     | Default             |
| ----------------------- | ------------------------------- | ------------------- |
| `RECALL_RELATION_LIMIT` | Max related memories per result | `5`                 |
| `SEARCH_WEIGHT_*`       | Custom scoring weights          | See app.py defaults |

---

## API Reference

### Authentication

All endpoints except `/health` require authentication via:

- `Authorization: Bearer <AUTOMEM_API_TOKEN>` (recommended)
- `X-API-Key: <AUTOMEM_API_TOKEN>`
- `?api_key=<AUTOMEM_API_TOKEN>`

Admin endpoints additionally require:

- `X-Admin-Token: <ADMIN_API_TOKEN>`

---

### Endpoints

#### `GET /health`

Check service health.

**Response:**

```json
{
  "status": "healthy",
  "falkordb": "connected",
  "qdrant": "connected"
}
```

---

#### `POST /memory`

Store a new memory.

**Request Parameters:**

| Field           | Type   | Required | Description                                                                           |
| --------------- | ------ | -------- | ------------------------------------------------------------------------------------- |
| `content`       | string | ✅ Yes   | Memory content (min 1 char)                                                           |
| `tags`          | array  | No       | Tags for categorization (e.g., `["decision", "database"]`)                            |
| `importance`    | float  | No       | Importance score 0.0-1.0 (default: `0.5`)                                             |
| `type`          | string | No       | Memory classification (default: auto-classified)                                      |
| `confidence`    | float  | No       | Confidence in type 0.0-1.0 (default: `0.9` if type provided, auto-computed otherwise) |
| `metadata`      | object | No       | Custom metadata (any JSON object)                                                     |
| `timestamp`     | string | No       | ISO 8601 timestamp (default: current time)                                            |
| `embedding`     | array  | No       | Vector embedding (auto-generated if omitted; default 1024d with voyage-4)  |
| `t_valid`       | string | No       | ISO timestamp when memory becomes valid                                               |
| `t_invalid`     | string | No       | ISO timestamp when memory expires                                                     |
| `updated_at`    | string | No       | ISO timestamp of last update (default: `timestamp`)                                   |
| `last_accessed` | string | No       | ISO timestamp of last access (default: `updated_at`)                                  |

**Valid Memory Types:**

- `Decision` - Strategic or technical decisions
- `Pattern` - Recurring approaches or best practices
- `Preference` - User/team preferences
- `Style` - Code style or formatting preferences
- `Habit` - Regular behaviors or workflows
- `Insight` - Key learnings or realizations
- `Context` - General contextual information (default)

**Request Example:**

```json
{
  "content": "Chose PostgreSQL over MongoDB for ACID compliance",
  "type": "Decision",
  "confidence": 0.95,
  "tags": ["database", "architecture"],
  "importance": 0.9,
  "metadata": {
    "source": "architecture-meeting",
    "alternatives": ["MongoDB", "MySQL"],
    "deciding_factors": ["ACID", "team_expertise"]
  },
  "timestamp": "2025-09-16T12:37:21Z"
}
```

**Response:** `201 Created`

```json
{
  "status": "success",
  "memory_id": "uuid-generated-id",
  "stored_at": "2025-09-16T12:37:21Z",
  "type": "Decision",
  "confidence": 0.95,
  "qdrant": "stored",
  "embedding_status": "generated",
  "enrichment": "queued",
  "metadata": {...},
  "timestamp": "2025-09-16T12:37:21Z",
  "updated_at": "2025-09-16T12:37:21Z",
  "last_accessed": "2025-09-16T12:37:21Z"
}
```

**Notes:**

- **Explicit `type` preferred**: Send `type` when you know the classification for immediate, accurate categorization
- **Auto-classification fallback**: Omit `type` to let enrichment pipeline classify based on content
- **Embedding auto-generation**: Service generates vectors through the configured provider; `auto` prefers Voyage, then OpenAI, configured Ollama, FastEmbed, and finally placeholders
- **Timestamp defaults**: All time fields default to current UTC time if not provided
- **Background enrichment**: Entity extraction and relationship building queued automatically
- **Type validation**: Invalid types return `400 Bad Request` with list of valid options
- **IDs are server-generated**: Clients cannot set `id`; AutoMem always assigns a UUID to prevent collisions/overwrites.

---

#### `GET /recall`

Retrieve memories using hybrid search.

**Query Parameters:**

| Parameter      | Description                                                | Example                             |
| -------------- | ---------------------------------------------------------- | ----------------------------------- |
| `query`        | Full-text search string                                    | `database migration`                |
| `embedding`    | Vector (comma-separated, dimension matches `VECTOR_SIZE`)  | `0.12,0.56,...`                     |
| `limit`        | Max results (1-50)                                         | `10`                                |
| `time_query`   | Natural time phrases                                       | `today`, `last week`, `last 7 days` |
| `start`        | ISO timestamp (lower bound)                                | `2025-09-01T00:00:00Z`              |
| `end`          | ISO timestamp (upper bound)                                | `2025-09-30T23:59:59Z`              |
| `tags`         | Tag filters (multiple allowed)                             | `slack`, `decision`                 |
| `tag_mode`     | `any` or `all`                                             | `any` (default)                     |
| `tag_match`    | `prefix` or `exact`                                        | `prefix` (default)                  |
| `context`      | High-level context label                                   | `coding-style`, `preference`        |
| `language`     | Explicit language hint                                     | `python`, `typescript`              |
| `active_path`  | Active file path (used to infer language/context)          | `/Users/jack/project/app.py`        |
| `context_tags` | Comma or list of tags to prioritize                        | `coding-style,python`               |
| `context_types`| Memory types to prioritize                                 | `Style,Preference`                  |
| `priority_ids` | Specific memory IDs to treat as anchors                    | `uuid-1,uuid-2`                     |

**Examples:**

```bash
# Hybrid query with tags
GET /recall?query=handoff&tags=slack&tag_mode=any

# Semantic search only
GET /recall?embedding=0.12,0.56,...&limit=10

# Time-based recall
GET /recall?query=database&time_query=last%20month

# Tag prefix matching (matches slack:*, slack:U123:*, etc.)
GET /recall?tags=slack&tag_match=prefix

# Require all tags
GET /recall?tags=deployment&tags=success&tag_mode=all
```

**Response:**

```json
{
  "status": "success",
  "results": [
    {
      "id": "memory-uuid",
      "match_type": "vector",
      "final_score": 0.82,
      "score_components": {
        "vector": 0.64,
        "tag": 0.5,
        "recency": 0.9,
        "exact": 1.0
      },
      "memory": {
        "content": "...",
        "tags": ["deployment"],
        "importance": 0.9,
        "timestamp": "2025-09-16T12:37:21Z"
      }
    }
  ],
  "time_window": {
    "start": "2025-09-01T00:00:00+00:00",
    "end": "2025-09-30T23:59:59+00:00"
  },
  "tags": ["slack"],
  "count": 5,
  "context_priority": {
    "language": "python",
    "context": "coding-style",
    "priority_tags": ["coding-style","python"],
    "priority_types": ["Style","Preference"],
    "injected": false
  }
}
```

When no context hints are provided, recall behaves exactly as before (hybrid vector/keyword/tags/time). Context hints simply boost and, if needed, inject style/preference memories relevant to the active file; see `docs/API.md` for full details.

---

#### `PATCH /memory/<id>`

Update an existing memory.

**Request:** (all fields optional)

```json
{
  "content": "Updated content",
  "tags": ["new-tag"],
  "importance": 0.95,
  "metadata": { "updated": true }
}
```

**Notes:**

- Changing content triggers automatic re-embedding
- Partial updates supported (only send fields to change)

---

#### `DELETE /memory/<id>`

Delete a memory from both FalkorDB and Qdrant.

**Response:**

```json
{
  "status": "success",
  "message": "Memory deleted successfully"
}
```

---

#### `GET /memory/by-tag`

Filter memories by tags.

**Query Parameters:**

- `tags` - One or more tags (multiple `tags` params or comma-separated)
- `limit` - Max results per page (default 20, max 200)
- `offset` - Zero-based page offset (default 0)

**Example:**

```bash
GET /memory/by-tag?tags=deployment&tags=success&limit=20&offset=0
```

Returns the current page of most important/recent memories matching any requested tag, plus
pagination metadata (`limit`, `offset`, `has_more`).

---

#### `DELETE /memory/by-tag`

Delete all memories matching any requested tag.

**Query Parameters:**

- `tags` - One or more tags (multiple `tags` params or comma-separated)

**Example:**

```bash
DELETE /memory/by-tag?tags=deployment&tags=success
```

Returns a success payload with `deleted_count`.

---

#### `POST /associate`

Create a relationship between two memories.

**Request:**

```json
{
  "memory1_id": "uuid-source",
  "memory2_id": "uuid-target",
  "type": "RELATES_TO",
  "strength": 0.8
}
```

**Authorable Relationship Types:**

- `RELATES_TO` - General connection
- `LEADS_TO` - Causal (bug→solution)
- `OCCURRED_BEFORE` - Temporal sequence
- `PREFERS_OVER` - User/team preferences
- `EXEMPLIFIES` - Pattern examples
- `CONTRADICTS` - Conflicting approaches
- `REINFORCES` - Supporting evidence
- `INVALIDATED_BY` - Outdated information
- `EVOLVED_INTO` - Knowledge evolution
- `DERIVED_FROM` - Source relationships
- `PART_OF` - Hierarchical structure

**System-generated / internal relationship types:**

- `SIMILAR_TO` - Semantic neighbors created automatically
- `PRECEDED_BY` - Temporal links created automatically
- `DISCOVERED` - Internal consolidation edge with `kind=explains|shares_theme|parallel_context`

**Response:**

```json
{
  "status": "success",
  "message": "Association created successfully"
}
```

---

#### `GET /enrichment/status`

Check enrichment pipeline health.

**Response:**

```json
{
  "status": "healthy",
  "pending": 5,
  "in_flight": 2,
  "last_success": "2025-10-01T12:34:56Z",
  "last_error": null,
  "workers": 1
}
```

---

#### `POST /enrichment/reprocess`

Re-queue memories for enrichment (requires admin token).

**Request:**

```json
{
  "ids": ["memory-id-1", "memory-id-2"],
  "force": true
}
```

**Headers Required:**

- `Authorization: Bearer <AUTOMEM_API_TOKEN>`
- `X-Admin-Token: <ADMIN_API_TOKEN>`

---

#### `POST /admin/reembed`

Regenerate embeddings in batches (requires admin token).

**Request:**

```json
{
  "batch_size": 32,
  "limit": 100
}
```

**Example:**

```bash
curl -X POST https://your-automem.railway.app/admin/reembed \
  -H "Authorization: Bearer $AUTOMEM_API_TOKEN" \
  -H "X-Admin-Token: $ADMIN_API_TOKEN" \
  -d '{"batch_size": 32, "limit": 100}'
```

Perfect for migrations or after updating embedding model.

---

## Migration

For the current migration-script catalog, safety classification, and CLI flags,
see [scripts/README.md](scripts/README.md). Follow the migration runbook below
for the required backup and validation sequence.

### From MCP SQLite Memory Service

Use the migration helper to transfer memories from legacy MCP SQLite:

```bash
# Preview migration (dry-run)
python scripts/migrate_mcp_sqlite.py --dry-run

# Run migration with custom settings
python scripts/migrate_mcp_sqlite.py \
  --db /path/to/sqlite_vec.db \
  --automem-url https://your-automem.railway.app \
  --api-token "$AUTOMEM_API_TOKEN" \
  --limit 1000 \
  --sleep 0.1
```

**Options:**

- `--db` - SQLite database path (auto-detected on macOS/Linux/Windows if omitted)
- `--automem-url` - AutoMem endpoint (default: `http://localhost:8001`)
- `--api-token` - API token (uses `AUTOMEM_API_TOKEN` env var if not specified)
- `--limit` - Max memories to migrate
- `--offset` - Skip first N memories
- `--sleep` - Delay between batches (seconds)
- `--dry-run` - Preview payloads without sending

**What Gets Migrated:**

- ✅ Content, tags, importance, metadata
- ✅ Timestamps preserved
- ✅ Legacy metadata stored under `metadata.legacy`
- ✅ Batch processing with progress tracking

Start with `--dry-run` to inspect, then rerun without it to execute.

---

## Testing

AutoMem includes comprehensive test coverage across three modes:

### Unit Tests (Default)

```bash
make test
```

- No external services required
- Uses in-memory stubs
- Fast execution
- Filtered warnings (see `pytest.ini`)

### Integration Tests (Local Docker)

```bash
make test-integration
```

- Automatically starts Docker services
- Runs full integration suite
- Creates/updates/deletes with unique UUIDs
- Cleans up after itself
- Requires Docker and Railway CLI

### Live Server Tests (Railway)

```bash
make test-live
```

- Tests against live Railway deployment
- Requires Railway CLI and project linkage
- Interactive confirmation before running
- Use `./test-live-server-auto.sh` for CI

**Manual Integration Testing:**

```bash
# Custom endpoint
AUTOMEM_RUN_INTEGRATION_TESTS=1 \
  AUTOMEM_TEST_BASE_URL=https://your-automem.railway.app \
  AUTOMEM_ALLOW_LIVE=1 \
  AUTOMEM_TEST_API_TOKEN=$AUTOMEM_API_TOKEN \
  AUTOMEM_TEST_ADMIN_TOKEN=$ADMIN_API_TOKEN \
  make test

# Local with auto Docker management
AUTOMEM_RUN_INTEGRATION_TESTS=1 \
  AUTOMEM_START_DOCKER=1 \
  AUTOMEM_STOP_DOCKER=1 \
  make test
```

**Environment Variables:**

- `AUTOMEM_TEST_BASE_URL` - Override default `http://localhost:8001`
- `AUTOMEM_ALLOW_LIVE=1` - Required for non-localhost endpoints
- `AUTOMEM_TEST_API_TOKEN` / `AUTOMEM_TEST_ADMIN_TOKEN` - Auth tokens

See **[TESTING.md](docs/TESTING.md)** for complete testing documentation.

---

## Troubleshooting

### Common Issues

#### `401 Unauthorized`

- **Cause:** Missing or incorrect API token
- **Fix:** Ensure `AUTOMEM_API_TOKEN` matches client's header/query param
- **Check:** Look for `Authorization: Bearer <token>` in request

#### `503 Service Unavailable` / `FalkorDB is unavailable`

- **Cause:** Cannot connect to FalkorDB
- **Fix:** Verify `FALKORDB_HOST` and `FALKORDB_PORT` are correct
- **Check:** Test connection: `redis-cli -h $FALKORDB_HOST -p $FALKORDB_PORT ping`
- **Railway:** Ensure FalkorDB service is running and internal hostname is correct

#### `Embedding dimension mismatch`

- **Cause:** Incorrect embedding dimension
- **Fix:** Supply a vector matching `VECTOR_SIZE` or omit field entirely
- **Note:** Service generates placeholder if embedding omitted

#### Qdrant Errors (Logged but Non-Blocking)

- **Behavior:** API continues working; vector search disabled
- **Fix:** Check `QDRANT_URL` and `QDRANT_API_KEY` configuration
- **Logs:** Inspect application logs for specific Qdrant error messages
- **Fallback:** FalkorDB operations continue normally

#### Enrichment Not Processing

- **Check:** `GET /enrichment/status` for queue health
- **Causes:**
  - Worker thread crashed (check logs)
  - spaCy model not installed (`pip install spacy`)
  - Memory already enriched (check `metadata.enriched_at`)
- **Fix:** Force reprocess: `POST /enrichment/reprocess` with memory IDs

#### Consolidation Not Running

- **Check:** Application logs for scheduler errors
- **Verify:** Interval environment variables are valid integers
- **Test:** Manually trigger (requires code modification for testing)

### Debug Mode

Enable detailed logging:

```bash
# Development
export FLASK_ENV=development
export LOG_LEVEL=DEBUG
python app.py

# Production (Railway)
# Set LOG_LEVEL=DEBUG in environment variables
```

### Health Checks

```bash
# Basic health
curl https://your-automem.railway.app/health

# Enrichment status
curl https://your-automem.railway.app/enrichment/status \
  -H "Authorization: Bearer $AUTOMEM_API_TOKEN"

# Test memory storage
curl -X POST https://your-automem.railway.app/memory \
  -H "Authorization: Bearer $AUTOMEM_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content":"Test memory","importance":0.5}'
```

---

## Support

- **Documentation:** [automem.ai](https://automem.ai)
- **Issues:** [GitHub Issues](https://github.com/verygoodplugins/automem/issues)
- **MCP Integration:** [@verygoodplugins/mcp-automem](https://www.npmjs.com/package/@verygoodplugins/mcp-automem)

---

## License

MIT License - See [LICENSE](LICENSE) file for details.
