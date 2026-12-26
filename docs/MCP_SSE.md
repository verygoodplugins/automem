# Remote MCP

The Remote MCP server exposes AutoMem over HTTPS, enabling cloud-based AI platforms to access your memories without local installation. It is also the recommended default for Anthropic surfaces when you want one shared MCP connection across Claude Desktop, Claude.ai, and iOS, because connector state now syncs between those clients.

## Transport Options

AutoMem supports two MCP transport protocols:

| Transport                | Protocol Version | Status         | Endpoint   |
| ------------------------ | ---------------- | -------------- | ---------- |
| **Streamable HTTP**      | 2025-03-26       | ✅ Recommended | `/mcp`     |
| SSE (Server-Sent Events) | 2024-11-05       | ⚠️ Deprecated  | `/mcp/sse` |

**Streamable HTTP** is the newer, recommended transport. AutoMem serves `/mcp` in stateless mode for broad client compatibility, so clients can treat each request independently and don't need long-lived server-side session continuity.

**SSE** is still supported for backward compatibility with older clients.

Legacy SSE streams remain open while connected, including quiet streams. A
disconnect removes the session and heartbeat immediately. The bridge also sweeps
abandoned sessions every five minutes after one hour without a message; this idle
timeout does not terminate a connected stream.

## Why Use the MCP Bridge?

**Use Case: Cloud AI Platforms**

Most AI platforms (ChatGPT, Claude.ai, ElevenLabs) run in the cloud and can't connect to local MCP servers. The MCP bridge solves this by:

1. Running alongside your AutoMem API on Railway
2. Exposing MCP tools over HTTPS (Streamable HTTP or SSE)
3. Allowing cloud platforms to store and recall memories

```mermaid
flowchart TB
    subgraph cloud [Cloud AI Platforms]
        ChatGPT[ChatGPT]
        ClaudeAI[Claude.ai]
        ClaudeMobile[Claude Mobile]
        ElevenLabs[ElevenLabs Agents]
    end

    subgraph railway [Railway Deployment]
        MCPBridge[MCP Bridge<br/>Streamable HTTP<br/>Port 8080]

        subgraph automem [AutoMem Service]
            API[Memory Service API<br/>Port 8001]

            subgraph storage [Storage]
                FalkorDB[(FalkorDB)]
                Qdrant[(Qdrant)]
            end
        end
    end

    subgraph local [Local Development]
        Cursor[Cursor IDE]
        ClaudeDesktop[Claude Desktop]
        ClaudeCode[Claude Code]
        LocalMCP[Local MCP Package<br/>@verygoodplugins/mcp-automem]
    end

    ChatGPT -->|Streamable HTTP| MCPBridge
    ClaudeAI -->|Streamable HTTP| MCPBridge
    ClaudeMobile -->|Streamable HTTP| MCPBridge
    ElevenLabs -->|Streamable HTTP| MCPBridge

    MCPBridge -->|Internal networking<br/>railway.internal:8001| API

    API --> FalkorDB
    API --> Qdrant

    Cursor -.->|Direct connection| LocalMCP
    ClaudeDesktop -.->|Optional local package| LocalMCP
    ClaudeCode -.->|Direct connection| LocalMCP
    LocalMCP -.->|HTTP| API
```

**When to Deploy It:**

| Platform              | Needs MCP Bridge? | Notes                           |
| --------------------- | ----------------- | ------------------------------- |
| **ChatGPT**           | ✅ Yes            | Custom MCP server, OAuth sign-in |
| **Grok**              | ✅ Yes            | grok.com connectors and Grok Bot, OAuth sign-in |
| **Claude.ai**         | ✅ Yes            | Web interface MCP support       |
| **Claude Mobile**     | ✅ Yes            | iOS/Android app                 |
| **ElevenLabs Agents** | ✅ Yes            | Voice AI with tool calling      |
| **Cursor IDE**        | ❌ No             | Use local `mcp-automem` package |
| **Claude Desktop**    | ✅ Usually yes    | Recommended if you want the same connector enabled in Desktop, Claude.ai, and iOS |
| **Claude Code**       | ❌ No             | Use local `mcp-automem` package |

**If you only use Cursor or Claude Code**, you usually don't need the MCP bridge. Claude Desktop can still use the local MCP package, but disabling the remote connector there may also disable it for Claude.ai/iOS because Anthropic now syncs connector state across clients.

Local install:

```bash
npx @verygoodplugins/mcp-automem cursor  # or 'claude' or 'claude-code'
```

---

## Deploy MCP Bridge on Railway

### Already Using the Template?

The AutoMem Railway template **includes the MCP bridge by default**, as a service named `mcp-automem`. After deploying:

1. Go to Railway Dashboard → `mcp-automem` service
2. Click Settings → Networking → **Generate Domain**
3. Your MCP URL is: `https://your-mcp-bridge.up.railway.app/mcp` (Streamable HTTP)
   - Legacy SSE: `https://your-mcp-bridge.up.railway.app/mcp/sse`
4. If the bridge answers `403 Invalid Host`, redeploy it once. It reads its public domain at startup, so a domain added while it was running is unknown to it until it restarts.

Skip to [Client Setup](#client-setup) below.

### Adding MCP Bridge to an Existing Deployment

If you deployed before the MCP bridge was included, add it manually:

1. **Create New Service**

   - In your Railway project, click `+ New Service`
   - Select `GitHub Repo` → `verygoodplugins/automem`

2. **Configure Root Directory**

   - Settings → **Root Directory**: `mcp-sse-server`
   - Railway will auto-detect the Dockerfile

3. **Set Environment Variables**

   ```bash
   PORT=8080
   AUTOMEM_API_URL=http://automem.railway.internal:8001
   ```

   The bridge does not use `AUTOMEM_API_TOKEN`. Callers send that token on each request (`Authorization: Bearer` or `X-API-Key`), or sign in with it once over OAuth. Upstream `/health` is unauthenticated, so the readiness probe does not need a service token.

   To let ChatGPT and grok.com connect, also set `MCP_OAUTH_SECRET` to 32 or more random characters. See [Authentication](#authentication).

   > **Important**: Replace `automem` with your actual AutoMem API service name if different. Check with: `railway variables --service <your-api-service> | grep RAILWAY_PRIVATE_DOMAIN`

4. **Configure Health Check**

   - Path: `/health`
   - Timeout: 100s

5. **Generate Public Domain**
   - Settings → Networking → Generate Domain
   - Save your URL: `https://your-mcp-bridge.up.railway.app`
   - If the bridge answers `403 Invalid Host`, redeploy it once so it starts with the domain in place

---

## Supported Tools

The MCP bridge serves the same six tools as the local MCP server, from the same npm package (`@verygoodplugins/mcp-automem`):

| Tool                    | Description                                 |
| ----------------------- | ------------------------------------------- |
| `store_memory`          | Store one memory, store a batch (`memories`), or replace an outdated memory (`supersedes_memory_id`) |
| `recall_memory`         | Search memories, fetch one by id, or list everything under a tag. See [Recall Modes](#recall-modes) |
| `associate_memories`    | Create one relationship or a batch, with properties that explain it, such as `reason` or `context` |
| `update_memory`         | Change a memory's content, tags, metadata, importance or validity dates (`t_valid`, `t_invalid`) |
| `delete_memory`         | Delete one memory by `memory_id`, or every memory with any of the given `tags` |
| `check_database_health` | Verify FalkorDB/Qdrant connectivity         |

A [read-only sign-in](#oauth-sign-in) gets only `recall_memory` and `check_database_health`.

> **Warning:** `delete_memory` with `tags` deletes every memory that has **any** of those tags. There is no preview and no undo. List them first with `recall_memory` and `{ "tags": ["old-project"], "exhaustive": true }`.

**Batch store** takes up to 500 items in `memories`. The whole request must also fit `JSON_BODY_LIMIT` (1 MB by default); a larger one gets `413`. A store that times out, or that a gateway answers with an error, is not sent again, so raise `UPSTREAM_TIMEOUT_MS` (up to 300000, five minutes) if large batches are slow.

**A single store** takes up to 2,000 characters. The bridge refuses a longer one, even if `MEMORY_CONTENT_HARD_LIMIT` is higher on the API.

## Recall Ordering

`associate_memories` accepts either a single association:

```json
{
  "memory1_id": "...",
  "memory2_id": "...",
  "type": "RELATES_TO",
  "strength": 0.9
}
```

or a batch of up to 500 associations:

```json
{
  "associations": [
    {
      "memory1_id": "...",
      "memory2_id": "...",
      "type": "RELATES_TO",
      "strength": 0.9
    }
  ]
}
```

A batch can succeed in part. The text gives the number created and the number failed; the reason for each failure is in `structuredContent.failed`. That covers what the API refuses, such as an ID it does not have. An item with no `memory1_id`, `memory2_id`, `type` or `strength`, or with a `strength` outside 0 to 1, is caught before anything is sent: the call fails with `Error: associate_memories: associations[1] memory2_id is required` (the number is the item's position, counted from 0) and creates nothing, so the corrected batch can be sent whole. `associate_memories` accepts only the 11 authorable semantic relationship types. Auto-generated labels such as `SIMILAR_TO`, `PRECEDED_BY`, and `DISCOVERED` remain readable on recall surfaces but are not exposed as authoring choices in the MCP schema.

`recall_memory` defaults to relevance ranking (`sort: "score"`). For chronological recaps (e.g. “what happened since X”), set:

- `sort: "time_desc"` / `sort: "time_asc"` to order within a time window
- `sort: "updated_desc"` / `sort: "updated_asc"` for the same ordering, named explicitly for updates

Example:

```json
{ "time_query": "last 7 days", "sort": "time_desc" }
```

## Recall Modes

`recall_memory` takes the same arguments as in the local MCP server. Which
arguments you pass decides the mode:

- **ID fetch:** `{ "memory_id": "<uuid>" }` returns that one memory in full
  and ignores every other argument. An unknown id is an empty result. An id
  that is not a UUID is an error.
- **Tag enumeration:** `{ "tags": ["my-project"], "exhaustive": true, "limit": 50, "offset": 0 }`
  lists every memory carrying any of the tags, using exact matching, and
  returns `has_more` and `next_offset` for paging. Follow `next_offset` when
  a response is budget-trimmed. Query, time, exclusion, expansion, state,
  score and sort arguments are rejected in this mode. The context hints
  (`context`, `language`, `active_path`, `context_tags`, `context_types`,
  `priority_ids`) and `per_query_limit` are also rejected.
- **Ranked recall (default):** hybrid search. These arguments pass through to
  `GET /recall`:
  - `exclude_tags`
  - `current_only` / `state_mode` / `state_debug`
  - `recency_bias`
  - `min_score` and `adaptive_floor`
  - `expand_respect_tags`

The `text`, `items` and `detailed` formats show 400-character previews and stay
within a response budget of 18,000 estimated tokens by default
(`AUTOMEM_RECALL_TOKEN_BUDGET`). Fetch the full record by `memory_id`. Every
successful call also returns `structuredContent`. See
[MCP_TRANSPORT_PARITY.md](MCP_TRANSPORT_PARITY.md) for how the two transports
are kept in step.

---

## Client Setup

### Endpoints

| Transport                     | Endpoint                            | Purpose                                              |
| ----------------------------- | ----------------------------------- | ---------------------------------------------------- |
| Streamable HTTP (Recommended) | `POST /mcp`                         | Stateless JSON-RPC over HTTP                         |
| Streamable HTTP (Recommended) | `GET /mcp`                          | Optional SSE stream when `Accept: text/event-stream` |
| SSE (Deprecated)              | `GET /mcp/sse`                      | SSE stream (server → client)                         |
| SSE (Deprecated)              | `POST /mcp/messages?sessionId=<id>` | Client → server JSON-RPC                             |
| Shared                        | `GET /health`                       | Health probe                                         |
| OAuth (optional)              | `/.well-known/oauth-*`, `/register`, `/authorize`, `/token`, `/revoke` | Present only when `MCP_OAUTH_SECRET` is set |

```mermaid
sequenceDiagram
    participant Client as AI Platform<br/>(ChatGPT/Claude)
    participant MCP as MCP Bridge<br/>Streamable HTTP
    participant API as AutoMem API<br/>automem
    participant DB as FalkorDB/Qdrant

    Note over Client,DB: Connection Establishment
    Client->>MCP: POST /mcp (initialize)
    MCP-->>Client: 200 OK + capabilities

    Note over Client,DB: Memory Operations
    Client->>MCP: POST /mcp<br/>tool: store_memory
    MCP->>API: POST /memory<br/>Authorization: Bearer xxx
    API->>DB: Store in graph + vectors
    DB-->>API: Success
    API-->>MCP: 201 Created
    MCP-->>Client: JSON-RPC response<br/>{status: success, memory_id: ...}

    Note over Client,DB: Recall Operation
    Client->>MCP: POST /mcp<br/>tool: recall_memory
    MCP->>API: GET /recall?query=...
    API->>DB: Hybrid search
    DB-->>API: Results
    API-->>MCP: 200 OK
    MCP-->>Client: JSON-RPC response<br/>{results: [...]}

    Note over Client,DB: Optional SSE Stream
    Client->>MCP: GET /mcp (Accept: text/event-stream)
    MCP-->>Client: SSE stream for server notifications
```

### Authentication

The bridge accepts two kinds of credential on `/mcp`. A token in the URL is never accepted.

| Method | Works with | What the client holds |
| ------ | ---------- | --------------------- |
| **OAuth sign-in** | ChatGPT, Grok, Claude, any MCP client that follows the 401 challenge | Tokens issued by the bridge. The AutoMem API token never reaches the client. |
| **Static header** | Claude, Claude Code, Cursor, ElevenLabs, the xAI API, `mcp-remote` | The AutoMem API token itself |

ChatGPT and grok.com have no documented field for a request header, so they need OAuth. Grok Bot's own documentation describes both OAuth and request headers for a custom connector; neither has been verified with AutoMem. Everything else can use either.

#### Static header

Send the AutoMem API token on every request:

```text
Authorization: Bearer <AUTOMEM_API_TOKEN>
```

`X-API-Key: <AUTOMEM_API_TOKEN>` is also accepted. `X-API-Token` is an alias of that header.

#### OAuth sign-in

OAuth is off until you set `MCP_OAUTH_SECRET` on the bridge service. Use at least 32 random characters:

```bash
openssl rand -base64 48
```

The bridge also needs to know its public address. On Railway it reads `RAILWAY_PUBLIC_DOMAIN` at startup, so a generated domain needs no extra setting, only a redeploy if the domain was added after the bridge last started. For a custom domain set `MCP_PUBLIC_URL=https://memory.example.com`. With a secret but no public address, OAuth stays off and the bridge logs `oauth_disabled`.

What happens when a client connects:

1. The client calls `/mcp` with no token and gets `401` with a `WWW-Authenticate` header that points at `/.well-known/oauth-protected-resource/mcp`.
2. It reads the metadata and says who it is. Claude and ChatGPT do that with the URL of a metadata document they publish, which the bridge fetches and checks. Other clients register with the bridge. Then it opens `/authorize` in your browser.
3. The page names the app and shows where you will be sent afterwards. For a client with a metadata document it also shows the host that published it. Choose what the app may do, paste your AutoMem API token and press Connect.
4. The bridge checks the token against the AutoMem API, then gives the client its own access token (1 hour) and refresh token (90 days, renewed on each use).

The bridge stores nothing. Every value it issues is encrypted with a key derived from `MCP_OAUTH_SECRET`, and the API token travels inside that encryption. The client cannot read it, and the bridge still keeps no AutoMem credential of its own. Connections survive a redeploy as long as the secret stays the same.

Enter the connector URL exactly as `https://your-mcp-bridge.up.railway.app/mcp`. Clients compare it with the resource the bridge advertises.

**Read-only connections**

The sign-in page asks what the app may do. **Read and write** is the default. **Read only** gives the app `recall_memory` and `check_database_health`. The other four tools are not listed for it, and a call to one is refused before it reaches AutoMem.

The choice lasts as long as the connection does. To change it, remove the connector and sign in again. A static header connection always has full access.

**Ending a connection**

| To end | Do this |
| ------ | ------- |
| One connection | Add its grant id to `MCP_OAUTH_REVOKED_GRANTS` (comma-separated). Each sign-in logs `oauth_grant_issued` with the `grantId`, the app's name, its access (`full` or `read`) and where it redirected. |
| Everything before a date | Set `MCP_OAUTH_NOT_BEFORE` to an ISO time such as `2026-12-24T00:00:00Z` |
| Every OAuth connection | Change `MCP_OAUTH_SECRET` |
| Every connection of any kind | Rotate `AUTOMEM_API_TOKEN` on the AutoMem service |

After you rotate the API token, each OAuth client is asked to sign in again at its next refresh, within the hour.

**Limits to know about**

- A client that disconnects calls `/revoke`. That holds until the bridge restarts. To make it permanent, add the grant id to `MCP_OAUTH_REVOKED_GRANTS`.
- OAuth covers `/mcp` only. The legacy `/mcp/sse` endpoint takes a static header.
- Browser-based MCP clients send an `Origin` header and must be listed in `MCP_ALLOWED_ORIGINS`. Claude, ChatGPT and Grok call from their servers and are not affected.

#### Moving off a token in the URL

Older setups used `https://.../mcp?api_key=TOKEN`. The bridge now answers that with `401`.

1. Remove the connector from the client.
2. Add it again with the plain URL, `https://your-mcp-bridge.up.railway.app/mcp`.
3. Sign in when the client opens the AutoMem page (OAuth), or enter the token as a header where the client has a field for one.
4. Rotate `AUTOMEM_API_TOKEN` if the old URL was ever shared, logged or pasted anywhere.

### Stateless Behavior

`/mcp` does not rely on server-side Streamable HTTP sessions. The bridge does not return an `Mcp-Session-Id` from initialize, and any incoming session header on `/mcp` is ignored. This matches current remote-client behavior more reliably across ChatGPT, Claude, and other hosted MCP clients.

---

### Claude Setup (Web, Desktop, iOS, Android)

Add the connector once on claude.ai and it is available in the Claude apps on the same account.

1. Settings → Connectors → **Add custom connector**
2. **URL**: `https://your-mcp-bridge.up.railway.app/mcp`
3. Choose how to authenticate:
   - **OAuth** (needs `MCP_OAUTH_SECRET` on the bridge): keep the default sign-in, then paste your AutoMem API token on the page that opens.
   - **Static header**: choose the API key option, send it as `Authorization: Bearer`, and enter the token. Or add a request header named `authorization` with the value `Bearer YOUR_TOKEN`.

Claude does not let you change a connector's authentication afterwards. To switch methods, remove the connector and add it again. Anthropic's own steps are in [Add a custom connector](https://claude.com/docs/connectors/custom/add-unlisted).

---

### ChatGPT Setup

ChatGPT offers OAuth or no authentication for a custom MCP server. It has no header field, so set `MCP_OAUTH_SECRET` on the bridge first.

1. On the web, open ChatGPT's plugins page and choose **Add custom MCP server**
2. **Server URL**: `https://your-mcp-bridge.up.railway.app/mcp`
3. **Authentication**: OAuth
4. Paste your AutoMem API token on the page that opens

Custom MCP servers are added on the web, and which plans can add one is OpenAI's decision. See [Connecting custom MCP servers in ChatGPT](https://help.openai.com/en/articles/12584461-developer-mode-and-mcp-connectors).

---

### Grok Setup

Signing in needs `MCP_OAUTH_SECRET` on the bridge.

- **grok.com**: Connectors → **New Connector** → **Custom**, enter `https://your-mcp-bridge.up.railway.app/mcp`, then sign in on the page that opens.
- **Grok Bot**: ask the bot to add a custom MCP server with that URL. It shows a connect card. Open it and sign in.

The xAI API's remote MCP tool takes a static header instead: pass the token in the tool's `authorization` field.

---

### ElevenLabs Agents Setup

ElevenLabs supports custom headers:

- **Server URL**: `https://your-mcp-bridge.up.railway.app/mcp/sse`
- **Custom Header**:
  - Name: `Authorization`
  - Value: `Bearer YOUR_TOKEN`

**Using with Voice Agents:**
ElevenLabs agents can use AutoMem to:

- Remember user preferences across conversations
- Recall context from previous sessions
- Store important decisions and facts

Example agent prompt:

```text
You have access to a persistent memory system. Use store_memory to save
important user preferences, decisions, and facts. Use recall_memory to
retrieve relevant context before answering questions.
```

---

## Troubleshooting

Most tool errors start with `Error:` and end with a request id, for example `Error: fetch failed: ... (request_id: 7c1e...)`. The same id is in the `X-Request-Id` response header and in the bridge's log lines, as `reqId`.

### "fetch failed" or Connection Refused

1. **Check the AutoMem API service has `PORT=8001`**

   - Most common cause. Without it, Railway injects its own `PORT` and the API listens there instead of on `8001`.
   - Fix: Add `PORT=8001` to the AutoMem API service environment variables.

2. **Verify AUTOMEM_API_URL**

   - Should match your AutoMem API service's internal domain:
     ```bash
     AUTOMEM_API_URL=http://automem.railway.internal:8001
     ```
   - Check actual domain: `railway variables --service automem | grep RAILWAY_PRIVATE_DOMAIN`

3. **Check SSE service logs**

   ```bash
   railway logs --service automem-mcp-sse
   ```

4. **Fallback: Use public URL**
   - If internal networking fails, use the public URL (slower but works):
     ```bash
     AUTOMEM_API_URL=https://your-automem.up.railway.app
     ```

### Other Tool Errors

- **"AutoMem request timed out. The service may be slow or restarting."**: a read, an update or a delete by ID got no answer within `UPSTREAM_TIMEOUT_MS` (15 seconds by default), and the bridge's own retries did not help. The call is safe to repeat. A store, an association or a bulk delete that times out gets one of the two "did not confirm" messages below instead.
- **"the replacement was kept, because the update of the old memory may have been saved"**: replacing a memory (`supersedes_memory_id`) failed after the new memory was stored, and the bridge cannot tell whether the old one was marked as replaced. Do not repeat the store, because that adds another copy. Read the old memory by `memory_id`. Keep the new memory in both cases. If the old memory's metadata has `superseded_by` with the new ID, the update was saved: link the two with `associate_memories`, old memory first, with the relation you asked for (`INVALIDATED_BY` unless you set `supersede_relation` to `EVOLVED_INTO`). If it does not, the update may still be on its way, so do not delete the new memory: a late update would leave the old one pointing at nothing. Finish the replacement yourself instead. With `update_memory`, set `t_invalid` on the old memory and send its metadata again with `superseded_by` (the new ID), `supersede_relation` and, if you gave one, `supersede_reason` added. Send every key the old metadata already has, because an update replaces the metadata as a whole. Then add the same link. Doing this twice is harmless.
- **"AutoMem service is temporarily unavailable (...). Please retry."**: the API answered 408, 429, 502, 503 or 504, and the bridge's own retries did not help. Nothing was changed, or the call is safe to repeat.
- **"AutoMem did not confirm the write (...). It may have been saved: check before you send it again."**: a store or an association timed out, got 408, 502, 503 or 504, lost its connection after the request was sent, or got a success answer that could not be read (`Invalid JSON response (201)` in the brackets). Each of these can happen after the API has saved the write, so the bridge does not send it again. Check with `recall_memory` first. A second store would add a copy, and a second batch would add a copy of every item.
- **"AutoMem did not confirm the delete (...). Memories may already be gone: check what is left before you send it again."**: the same, for a bulk delete by tag. List what still has the tags with `recall_memory` (`tags` and `exhaustive: true`) before you delete again: a second delete also removes memories that were given those tags in the meantime.
- **"Invalid JSON response (200)"**: a read, an update or a delete by ID got an answer that is not the API's JSON. Most often something other than the AutoMem API answered: check that `AUTOMEM_API_URL` is the API's address. The call is safe to repeat.
- **"Memory rejected: Content length (...) exceeds hard limit"**: a single store is over 2,000 characters. Split it up or shorten it. This message has no request id, because nothing was sent to the API.
- **"This connection is read-only."**: the app was connected with read-only access. Remove the connector and sign in again with **Read and write**.
- **`413 Payload too large`**: the request is over `JSON_BODY_LIMIT`. Send a smaller batch.
- **The app does not show a new tool option**: some clients, such as ChatGPT, keep a copy of the tool list. Refresh the connector in the app.

### Connection Drops

**Streamable HTTP (recommended):**

- `/mcp` is stateless, so reconnects do not depend on a server-side session surviving
- Clients can retry initialize or tool calls directly without waiting for session recovery
- If a client sends a stale `Mcp-Session-Id`, the bridge ignores it on `/mcp`

**SSE (deprecated):**

- Keepalive heartbeats are sent every 20 seconds
- Some proxies/firewalls may still timeout; check platform-specific limits
- ElevenLabs has a 30-second idle timeout; ensure heartbeats are reaching client

### 403 "Invalid Host"

The bridge only answers on hostnames it knows: `localhost`, Railway's public and private domains, and anything in `MCP_ALLOWED_HOSTS`.

- **Right after generating a Railway domain**: redeploy the bridge once. It reads `RAILWAY_PUBLIC_DOMAIN` at startup, so a domain added while it was running is not on the list yet.
- **Custom domain, or a proxy in front**: set `MCP_ALLOWED_HOSTS=memory.example.com` (comma-separated for several).

### Authentication Errors

- **401 with a static header**: send `Authorization: Bearer` or `X-API-Key` with the AutoMem API token. A token in the URL is not accepted.
- **401 right after adding an OAuth connector**: check that `MCP_OAUTH_SECRET` is set and that the bridge logged `oauth_enabled` at startup. `oauth_disabled` means it started with no public address. Redeploy it if the domain was added afterwards.
- **"AutoMem did not accept that token" on the sign-in page**: the value is not the current `AUTOMEM_API_TOKEN` of the AutoMem service.
- **An OAuth connector asks you to sign in again**: the API token was rotated, the grant was revoked, `MCP_OAUTH_SECRET` changed, or the connection sat unused for 90 days.
- **`invalid_client` when a client opens the sign-in page**: the bridge could not use the client's metadata document. The log line `oauth_client_document_rejected` gives the reason.
- **`invalid_target` during sign-in**: the connector URL is not exactly `https://<bridge-domain>/mcp`.

---

## Security Notes

- **Caller token required**: `POST /mcp` and `GET /mcp/sse` return `401` when the caller sends no credential. The bridge never substitutes `AUTOMEM_API_TOKEN`, and that variable is not required on the bridge service. A wrong static token is still rejected by the upstream API.
- **No tokens in URLs**: query-string tokens are ignored on every endpoint, so they cannot land in access logs or `Referer` headers.
- **OAuth holds no credential at rest**: with OAuth on, the bridge keeps only `MCP_OAUTH_SECRET`. The API token exists on the bridge only inside a request that presented a valid bridge-issued token. Treat the secret like the API token: anyone with both the secret and a captured token can recover the API token.
- **The sign-in page is unauthenticated by design**: it grants nothing without the API token, attempts are rate limited per client address (`RATE_LIMIT_OAUTH_SIGNIN_MAX`, default 10 per minute), and it cannot be framed. It shows the app's name, the host that published that name when the client has a metadata document, and the address the browser returns to. A name with no host next to it is only what the app said about itself. Only continue if you started the connection from that app.
- **Client metadata documents are fetched carefully**: a client can name itself with an `https` URL, and the bridge reads the document at that URL. It connects only to public addresses, and to the exact address it checked. It follows no redirects and reads at most 16 KB within 5 seconds. A document that asks for a shared secret, or whose `client_id` is not its own URL, is refused.
- **Read-only is enforced on the bridge**: a read-only token still wraps the full API token, which the client cannot read. What keeps the app to recall is the bridge refusing every other tool for that token.
- **Internal networking**: Railway private domains are only accessible within your project
- **Rate limiting**: The bridge limits requests per client IP (`RATE_LIMIT_MAX`, with tighter caps on `/ready` and `/mcp/sse`) and caps concurrent SSE sessions (`MAX_SSE_SESSIONS`). `/ready` reuses a short-lived upstream health cache so probes are not amplified.
- **Token rotation**: Rotate `AUTOMEM_API_TOKEN` periodically via Railway dashboard. OAuth clients are asked to sign in again; static-header clients need the new value.
