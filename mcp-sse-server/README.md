# AutoMem MCP SSE Server

Express service that bridges the AutoMem HTTP API to MCP over Streamable HTTP and legacy SSE.

## Endpoints
- `ALL /mcp`: MCP over Streamable HTTP (tools map to AutoMem HTTP API).
- `GET /mcp/sse` and `POST /mcp/messages`: MCP over SSE (deprecated).
- `GET /health`: Basic health probe.
- With `MCP_OAUTH_SECRET` set: `/.well-known/oauth-protected-resource/mcp`, `/.well-known/oauth-authorization-server`, `/register`, `/authorize`, `/token`, `/revoke`.

## Authentication
- **Static header**: `Authorization: Bearer <AUTOMEM_API_TOKEN>` or `X-API-Key`. Always available.
- **OAuth sign-in** (`oauth.js`): for clients with no header field, such as ChatGPT and Grok Bot. The owner pastes the API token once on the bridge's sign-in page, picks read and write or read only, and the client gets bridge-issued tokens. Nothing is stored: tokens are encrypted with a key derived from `MCP_OAUTH_SECRET` and carry the API token inside.
- **Who the client is**: a client registers at `/register`, or names itself with the URL of a metadata document it publishes (Claude and ChatGPT do). `client-metadata.js` fetches and checks that document.
- A token in the URL is never accepted.

Setup per client and how to revoke a connection: [docs/MCP_SSE.md](../docs/MCP_SSE.md#authentication).

## Env Vars
- `AUTOMEM_API_URL` (default `http://127.0.0.1:8001`) – AutoMem HTTP base URL.
- Callers authenticate with `Authorization: Bearer` or `X-API-Key`. The bridge does not read `AUTOMEM_API_TOKEN` and does not accept a missing caller token.
- `PORT` (optional) – Listener port (default 8080).
- `JSON_BODY_LIMIT` (optional) – JSON body limit (default `1mb`).
- `MAX_SSE_SESSIONS` (optional) – Concurrent legacy SSE sessions (default 100). Extra connections get `503`.
- `RATE_LIMIT_MAX`, `RATE_LIMIT_READY_MAX`, `RATE_LIMIT_SSE_MAX` (optional) – Per-IP request caps per `RATE_LIMIT_WINDOW_MS` (defaults 300, 30, and 20 per 60s). `/ready` also caches the upstream probe for `READY_CACHE_TTL_MS` (default 8000).
- `TRUST_PROXY_HOPS` (optional) – Express trusted proxy hops for client IP (default 1). Set `0` to use the socket address only.
- `MCP_ALLOWED_HOSTS` (optional) – Extra `Host` names, comma-separated. `localhost`, `127.0.0.1`, `[::1]`, `healthcheck.railway.app`, and Railway's public/private domains are always allowed.
- `MCP_ALLOWED_ORIGINS` (optional) – Browser `Origin` values, comma-separated. Requests that omit `Origin` are allowed. When unset, a present `Origin` must use an allowed host.
- `MCP_OAUTH_SECRET` (optional) – Turns on OAuth sign-in. At least 32 random characters; a shorter value stops the bridge from starting. Changing it ends every OAuth connection.
- `MCP_PUBLIC_URL` (optional) – Public `https://` address of the bridge, used in the OAuth metadata. Defaults to `https://$RAILWAY_PUBLIC_DOMAIN`. Its host is added to the `Host` allowlist. With a secret but no public address, OAuth stays off.
- `MCP_OAUTH_REVOKED_GRANTS` (optional) – Grant ids to refuse, comma-separated. Each sign-in logs its id as `oauth_grant_issued`.
- `MCP_OAUTH_NOT_BEFORE` (optional) – ISO 8601 time or Unix timestamp. OAuth sign-ins older than this are refused.
- `MCP_OAUTH_ACCESS_TTL_SECONDS`, `MCP_OAUTH_REFRESH_TTL_DAYS` (optional) – Token lifetimes (defaults 3600 and 90).
- `RATE_LIMIT_OAUTH_SIGNIN_MAX` (optional) – Sign-in attempts per IP per `RATE_LIMIT_WINDOW_MS` (default 10).
- `AUTOMEM_RECALL_TOKEN_BUDGET` (optional) – Estimated-token budget for one `recall_memory` response (default 18000). Same variable and default as the stdio package.

> **Note**: `AUTOMEM_ENDPOINT` is still supported as a legacy fallback but `AUTOMEM_API_URL` is preferred.
