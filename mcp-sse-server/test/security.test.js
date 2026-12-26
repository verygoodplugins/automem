import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { UUID_A } from "../parity/fake-automem.js";
import { startFakeBridge } from "../parity/fake-bridge.js";
import { createApp } from "../server.js";

async function withServer(app, fn) {
  const server = await new Promise((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  try {
    const address = server.address();
    assert.ok(address && typeof address === "object");
    return await fn(address.port);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

function jsonRpcInit() {
  return JSON.stringify({
    jsonrpc: "2.0",
    id: 1,
    method: "initialize",
    params: {
      protocolVersion: "2025-03-26",
      capabilities: {},
      clientInfo: { name: "security-test", version: "1.0" },
    },
  });
}

test("POST /mcp and GET /mcp/sse return 401 when the caller sends no token", async () => {
  const prevToken = process.env.AUTOMEM_API_TOKEN;
  const prevEndpoint = process.env.AUTOMEM_API_URL;
  process.env.AUTOMEM_API_TOKEN = "server-token-must-not-be-used";
  process.env.AUTOMEM_API_URL = "http://upstream.test";

  try {
    await withServer(createApp(), async (port) => {
      const mcp = await fetch(`http://127.0.0.1:${port}/mcp`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: jsonRpcInit(),
      });
      assert.equal(mcp.status, 401);

      const sse = await fetch(`http://127.0.0.1:${port}/mcp/sse`, {
        headers: { Accept: "text/event-stream" },
      });
      assert.equal(sse.status, 401);
    });
  } finally {
    if (prevToken === undefined) delete process.env.AUTOMEM_API_TOKEN;
    else process.env.AUTOMEM_API_TOKEN = prevToken;
    if (prevEndpoint === undefined) delete process.env.AUTOMEM_API_URL;
    else process.env.AUTOMEM_API_URL = prevEndpoint;
  }
});

test("query-string tokens are rejected on /mcp and /mcp/sse", async () => {
  const prevToken = process.env.AUTOMEM_API_TOKEN;
  process.env.AUTOMEM_API_TOKEN = "server-token-must-not-be-used";
  try {
    await withServer(createApp(), async (port) => {
      for (const query of ["api_key=from-query", "apiKey=from-query", "api_token=from-query"]) {
        const mcp = await fetch(`http://127.0.0.1:${port}/mcp?${query}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json, text/event-stream",
          },
          body: jsonRpcInit(),
        });
        assert.equal(mcp.status, 401, query);
        const body = await mcp.json();
        assert.equal(body.error.includes("?api_key"), false);

        const sse = await fetch(`http://127.0.0.1:${port}/mcp/sse?${query}`);
        assert.equal(sse.status, 401, query);
      }

      const header = await fetch(`http://127.0.0.1:${port}/mcp`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
          "X-API-Key": "caller-token",
        },
        body: jsonRpcInit(),
      });
      assert.equal(header.status, 200);
    });
  } finally {
    if (prevToken === undefined) delete process.env.AUTOMEM_API_TOKEN;
    else process.env.AUTOMEM_API_TOKEN = prevToken;
  }
});

test("POST /mcp/messages rejects a missing or different token", async () => {
  const prevEndpoint = process.env.AUTOMEM_API_URL;
  process.env.AUTOMEM_API_URL = "http://upstream.test";
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    if (String(url).startsWith("http://127.0.0.1:")) return originalFetch(url, options);
    return new Response(JSON.stringify({ status: "healthy" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };

  try {
    await withServer(createApp(), async (port) => {
      const controller = new AbortController();
      const sse = await originalFetch(`http://127.0.0.1:${port}/mcp/sse`, {
        headers: { Authorization: "Bearer caller-token", Accept: "text/event-stream" },
        signal: controller.signal,
      });
      assert.equal(sse.status, 200);
      const reader = sse.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (!buf.includes("event: endpoint")) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
      }
      const match = buf.match(/data: ([^\n]+)/);
      assert.ok(match, buf);
      const endpoint = match[1];

      const post = (headers) =>
        originalFetch(`http://127.0.0.1:${port}${endpoint}`, {
          method: "POST",
          headers: { "Content-Type": "application/json", ...headers },
          body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "ping" }),
        });

      assert.equal((await post({})).status, 401);
      assert.equal((await post({ Authorization: "Bearer other-token" })).status, 401);
      assert.equal((await post({ Authorization: "Bearer caller-token" })).status, 202);
      controller.abort();
    });
  } finally {
    globalThis.fetch = originalFetch;
    if (prevEndpoint === undefined) delete process.env.AUTOMEM_API_URL;
    else process.env.AUTOMEM_API_URL = prevEndpoint;
  }
});

function restoreEnv(name, previous) {
  if (previous === undefined) delete process.env[name];
  else process.env[name] = previous;
}

test("/ready is rate limited and caches the upstream probe", async () => {
  const prevUrl = process.env.AUTOMEM_API_URL;
  const prevReady = process.env.RATE_LIMIT_READY_MAX;
  const prevTtl = process.env.READY_CACHE_TTL_MS;
  process.env.AUTOMEM_API_URL = "http://upstream.test";
  process.env.RATE_LIMIT_READY_MAX = "1";
  process.env.READY_CACHE_TTL_MS = "60000";
  const originalFetch = globalThis.fetch;
  let healthCalls = 0;
  globalThis.fetch = async (url, options) => {
    if (String(url).startsWith("http://127.0.0.1:")) return originalFetch(url, options);
    if (String(url).endsWith("/health")) healthCalls += 1;
    return new Response(JSON.stringify({ status: "healthy" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };
  const app = createApp();
  restoreEnv("RATE_LIMIT_READY_MAX", prevReady);
  restoreEnv("READY_CACHE_TTL_MS", prevTtl);

  try {
    await withServer(app, async (port) => {
      const first = await originalFetch(`http://127.0.0.1:${port}/ready`);
      assert.equal(first.status, 200);
      const afterFirst = healthCalls;
      const second = await originalFetch(`http://127.0.0.1:${port}/ready`);
      assert.equal(second.status, 429);
      assert.equal(healthCalls, afterFirst);
    });
  } finally {
    globalThis.fetch = originalFetch;
    restoreEnv("AUTOMEM_API_URL", prevUrl);
  }
});

test("a full SSE session table returns 503", async () => {
  const prevUrl = process.env.AUTOMEM_API_URL;
  const prevMax = process.env.MAX_SSE_SESSIONS;
  process.env.AUTOMEM_API_URL = "http://upstream.test";
  process.env.MAX_SSE_SESSIONS = "1";
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    if (String(url).startsWith("http://127.0.0.1:")) return originalFetch(url, options);
    return new Response(JSON.stringify({ status: "healthy" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };
  const app = createApp();
  restoreEnv("MAX_SSE_SESSIONS", prevMax);

  try {
    await withServer(app, async (port) => {
      const controller = new AbortController();
      const first = await originalFetch(`http://127.0.0.1:${port}/mcp/sse`, {
        headers: { Authorization: "Bearer caller-token", Accept: "text/event-stream" },
        signal: controller.signal,
      });
      assert.equal(first.status, 200);
      const reader = first.body.getReader();
      let buf = "";
      const decoder = new TextDecoder();
      while (!buf.includes("event: endpoint")) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
      }
      const second = await originalFetch(`http://127.0.0.1:${port}/mcp/sse`, {
        headers: { Authorization: "Bearer caller-token", Accept: "text/event-stream" },
      });
      assert.equal(second.status, 503);
      controller.abort();
    });
  } finally {
    globalThis.fetch = originalFetch;
    restoreEnv("AUTOMEM_API_URL", prevUrl);
  }
});

function rawRequest(port, headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: "127.0.0.1",
        port,
        path: "/health",
        headers: { host: `127.0.0.1:${port}`, ...headers },
      },
      (res) => {
        res.resume();
        res.on("end", () => resolve(res));
      },
    );
    req.on("error", reject);
    req.end();
  });
}

test("security headers, host, and origin checks", async () => {
  const prevOrigins = process.env.MCP_ALLOWED_ORIGINS;
  delete process.env.MCP_ALLOWED_ORIGINS;
  const openApp = createApp();
  restoreEnv("MCP_ALLOWED_ORIGINS", prevOrigins);
  await withServer(openApp, async (port) => {
    const res = await rawRequest(port);
    assert.equal(res.statusCode, 200);
    assert.equal(res.headers["x-powered-by"], undefined);
    assert.equal(res.headers["x-content-type-options"], "nosniff");
    assert.equal(res.headers["x-frame-options"], "DENY");

    const evilHost = await rawRequest(port, { host: "evil.example" });
    assert.equal(evilHost.statusCode, 403);

    const railwayProbe = await rawRequest(port, { host: "healthcheck.railway.app" });
    assert.equal(railwayProbe.statusCode, 200);

    const evilOrigin = await rawRequest(port, { origin: "https://evil.example" });
    assert.equal(evilOrigin.statusCode, 403);

    const sameOrigin = await rawRequest(port, { origin: `http://127.0.0.1:${port}` });
    assert.equal(sameOrigin.statusCode, 200);
  });

  process.env.MCP_ALLOWED_ORIGINS = "https://ok.example";
  const lockedApp = createApp();
  restoreEnv("MCP_ALLOWED_ORIGINS", prevOrigins);
  await withServer(lockedApp, async (port) => {
    const allowed = await rawRequest(port, { origin: "https://ok.example" });
    assert.equal(allowed.statusCode, 200);
    const missing = await rawRequest(port);
    assert.equal(missing.statusCode, 200);
    const denied = await rawRequest(port, { origin: `http://127.0.0.1:${port}` });
    assert.equal(denied.statusCode, 403);
  });
});

test("JSON bodies over the configured limit are rejected", async () => {
  const prevLimit = process.env.JSON_BODY_LIMIT;
  process.env.JSON_BODY_LIMIT = "32";
  const app = createApp();
  restoreEnv("JSON_BODY_LIMIT", prevLimit);
  await withServer(app, async (port) => {
    const res = await fetch(`http://127.0.0.1:${port}/mcp`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer caller-token",
      },
      body: JSON.stringify({ content: "x".repeat(80) }),
    });
    assert.equal(res.status, 413);
  });
});

test("update_memory and delete_memory reject non-UUID ids before calling AutoMem", async () => {
  const bridge = await startFakeBridge();
  try {
    const { client } = await bridge.connect("/mcp");
    const update = (memoryId) =>
      client.callTool({ name: "update_memory", arguments: { memory_id: memoryId, content: "x" } });
    const remove = (memoryId) =>
      client.callTool({ name: "delete_memory", arguments: { memory_id: memoryId } });

    for (const memoryId of ["../", "by-tag", "..", "67c0f41f", `${"a".repeat(30)}..`]) {
      for (const call of [update, remove]) {
        const result = await call(memoryId);
        assert.equal(result.isError, true, memoryId);
        assert.match(result.content[0].text, /^Error: memory_id must be a valid UUID/);
      }
    }
    assert.deepEqual(bridge.fake.takeRequests(), []);

    await update(UUID_A);
    await remove(UUID_A);
    assert.deepEqual(bridge.fake.takeRequests(), [`PATCH /memory/${UUID_A}`, `DELETE /memory/${UUID_A}`]);
  } finally {
    await bridge.close();
  }
});

test("X-Request-Id is reflected only when it matches a short safe token", async () => {
  const app = createApp();
  await withServer(app, async (port) => {
    const ok = await fetch(`http://127.0.0.1:${port}/health`, {
      headers: { "X-Request-Id": "req_1.ok-ID" },
    });
    assert.equal(ok.headers.get("x-request-id"), "req_1.ok-ID");

    for (const bad of ["bad id", "../etc/passwd", "a".repeat(65)]) {
      const res = await fetch(`http://127.0.0.1:${port}/health`, {
        headers: { "X-Request-Id": bad },
      });
      const echoed = res.headers.get("x-request-id");
      assert.notEqual(echoed, bad);
      assert.match(echoed, /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
    }
  });
});

test("unauthenticated health probes return only ok or degraded", async () => {
  const prevUrl = process.env.AUTOMEM_API_URL;
  process.env.AUTOMEM_API_URL = "http://upstream.test";
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    if (String(url).startsWith("http://127.0.0.1:")) return originalFetch(url, options);
    return new Response(
      JSON.stringify({
        status: "healthy",
        falkordb: { graph: "memories", count: 10 },
        upstream_error: "should-not-leak",
      }),
      { status: 200, headers: { "content-type": "application/json" } },
    );
  };
  const app = createApp();
  try {
    await withServer(app, async (port) => {
      const health = await originalFetch(`http://127.0.0.1:${port}/health`);
      const ready = await originalFetch(`http://127.0.0.1:${port}/ready`);
      assert.equal(health.status, 200);
      assert.equal(ready.status, 200);
      assert.deepEqual(await health.json(), { status: "ok" });
      assert.deepEqual(await ready.json(), { status: "ok" });
    });
  } finally {
    globalThis.fetch = originalFetch;
    restoreEnv("AUTOMEM_API_URL", prevUrl);
  }
});

test("upstream health probe does not send a service token", async () => {
  const prevToken = process.env.AUTOMEM_API_TOKEN;
  const prevEndpoint = process.env.AUTOMEM_API_URL;
  delete process.env.AUTOMEM_API_TOKEN;
  process.env.AUTOMEM_API_URL = "http://upstream.test";

  const originalFetch = globalThis.fetch;
  let authorization;
  globalThis.fetch = async (url, options) => {
    const target = String(url);
    if (target.startsWith("http://127.0.0.1:")) return originalFetch(url, options);
    authorization = options?.headers?.Authorization ?? options?.headers?.authorization;
    return new Response(JSON.stringify({ status: "healthy" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };

  try {
    await withServer(createApp(), async (port) => {
      const res = await originalFetch(`http://127.0.0.1:${port}/ready`);
      assert.equal(res.status, 200);
      assert.equal(authorization, undefined);
    });
  } finally {
    globalThis.fetch = originalFetch;
    if (prevToken === undefined) delete process.env.AUTOMEM_API_TOKEN;
    else process.env.AUTOMEM_API_TOKEN = prevToken;
    if (prevEndpoint === undefined) delete process.env.AUTOMEM_API_URL;
    else process.env.AUTOMEM_API_URL = prevEndpoint;
  }
});
