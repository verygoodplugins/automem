import test from "node:test";
import assert from "node:assert/strict";
import { AutoMemClient, createApp } from "../server.js";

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

test("update_memory and delete_memory reject non-UUID ids before calling AutoMem", async () => {
  const client = new AutoMemClient({ endpoint: "http://example.test", apiKey: "k" });
  const requested = [];
  client._request = async (_method, path) => {
    requested.push(path);
    return { memory_id: "ignored" };
  };

  const badIds = ["../", "by-tag", "..", "67c0f41f", `${"a".repeat(30)}..`];
  for (const memoryId of badIds) {
    await assert.rejects(() => client.updateMemory({ memory_id: memoryId, content: "x" }), {
      message: "memory_id must be a valid UUID",
    });
    await assert.rejects(() => client.deleteMemory({ memory_id: memoryId }), {
      message: "memory_id must be a valid UUID",
    });
  }
  assert.deepEqual(requested, []);

  const id = "67c0f41f-3818-48fd-8dac-af659cbb2a4f";
  await client.updateMemory({ memory_id: id, content: "x" });
  await client.deleteMemory({ memory_id: id });
  assert.deepEqual(requested, [`memory/${id}`, `memory/${id}`]);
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
