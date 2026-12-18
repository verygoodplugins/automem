# AutoMem MCP SSE Server

Express service that bridges the AutoMem HTTP API to MCP over SSE.

## Endpoints
- `GET /mcp/sse` and `POST /mcp/messages`: MCP over SSE (tools map to AutoMem HTTP API).
- `GET /health`: Basic health probe.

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
- `AUTOMEM_RECALL_TOKEN_BUDGET` (optional) – Estimated-token budget for one `recall_memory` response (default 18000). Same variable and default as the stdio package.

> **Note**: `AUTOMEM_ENDPOINT` is still supported as a legacy fallback but `AUTOMEM_API_URL` is preferred.
