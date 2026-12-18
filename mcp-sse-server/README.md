# AutoMem MCP SSE Server

Express service that bridges the AutoMem HTTP API to MCP over SSE.

## Endpoints
- `GET /mcp/sse` and `POST /mcp/messages`: MCP over SSE (tools map to AutoMem HTTP API).
- `GET /health`: Basic health probe.

## Env Vars
- `AUTOMEM_API_URL` (default `http://127.0.0.1:8001`) – AutoMem HTTP base URL.
- Callers authenticate with `Authorization: Bearer` or `X-API-Key`. The bridge does not read `AUTOMEM_API_TOKEN` and does not accept a missing caller token.
- `PORT` (optional) – Listener port (default 8080).
- `AUTOMEM_RECALL_TOKEN_BUDGET` (optional) – Estimated-token budget for one `recall_memory` response (default 18000). Same variable and default as the stdio package.

> **Note**: `AUTOMEM_ENDPOINT` is still supported as a legacy fallback but `AUTOMEM_API_URL` is preferred.
