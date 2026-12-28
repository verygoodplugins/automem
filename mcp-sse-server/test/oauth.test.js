import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { createHash } from "node:crypto";
import { createApp } from "../server.js";

const SECRET = "test-oauth-secret-0123456789abcdef-0123456789"; // pragma: allowlist secret
const OTHER_SECRET = "another-oauth-secret-fedcba9876543210-fedcba"; // pragma: allowlist secret
const PUBLIC_URL = "https://bridge.example.test";
const RESOURCE = "https://bridge.example.test/mcp";
const API_TOKEN = "good-api-token-7f3c";
const REDIRECT = "https://client.example.test/callback";
const STORED_ID = "11111111-1111-4111-8111-111111111111";

// A stand-in for the AutoMem API. It accepts exactly one API token, the way
// the real service does, and records what the bridge sent it.
function installUpstream() {
  const originalFetch = globalThis.fetch;
  const state = { mode: "ok", requests: [] };
  const json = (status, body) =>
    new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

  globalThis.fetch = async (url, options = {}) => {
    const target = String(url);
    if (!target.startsWith("http://upstream.test/")) return originalFetch(url, options);
    const path = target.slice("http://upstream.test".length);
    if (path === "/health") return json(200, { status: "healthy" });

    const authorization = new Headers(options.headers || {}).get("authorization");
    state.requests.push({ path, method: options.method || "GET", authorization });
    if (state.mode === "down") throw new TypeError("fetch failed");
    // Something that answers 200 to everything but is not the AutoMem API.
    if (state.mode === "impostor") return json(200, { ok: true });
    if (state.mode === "reject" || authorization !== `Bearer ${API_TOKEN}`) {
      return json(401, { status: "error", message: "Unauthorized" });
    }
    if (path === "/memory" && options.method === "POST") {
      return json(201, { status: "success", memory_id: STORED_ID, message: "Memory stored" });
    }
    if (path.startsWith("/recall?")) return json(200, { status: "success", results: [], count: 0 });
    if (path.startsWith("/memory/by-tag?")) {
      const tags = new URLSearchParams(path.split("?")[1]).getAll("tags");
      return json(200, { status: "success", tags, count: 0, limit: 1, offset: 0, has_more: false, memories: [] });
    }
    return json(404, { status: "error", message: "Not found" });
  };

  return { state, restore: () => { globalThis.fetch = originalFetch; } };
}

// The bridge logs one JSON object per line. Operators read grant ids from
// those lines, so the tests read them the same way.
function captureLogs() {
  const original = { log: console.log, warn: console.warn, error: console.error };
  const lines = [];
  const collect = (line) => {
    try { lines.push(JSON.parse(line)); } catch { /* not a bridge log line */ }
  };
  console.log = collect;
  console.warn = collect;
  console.error = collect;
  return { lines, restore: () => Object.assign(console, original) };
}

function setEnv(vars) {
  const previous = {};
  for (const [name, value] of Object.entries(vars)) {
    previous[name] = process.env[name];
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  return () => {
    for (const [name, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  };
}

const BASE_ENV = {
  AUTOMEM_API_URL: "http://upstream.test",
  MCP_OAUTH_SECRET: SECRET,
  MCP_PUBLIC_URL: PUBLIC_URL,
  RAILWAY_PUBLIC_DOMAIN: undefined,
  MCP_ALLOWED_ORIGINS: undefined,
  MCP_ALLOWED_HOSTS: undefined,
  MCP_OAUTH_REVOKED_GRANTS: undefined,
  MCP_OAUTH_NOT_BEFORE: undefined,
  RATE_LIMIT_OAUTH_SIGNIN_MAX: undefined,
};

async function withBridge(extraEnv, fn, deps = {}) {
  const restoreEnv = setEnv({ ...BASE_ENV, ...extraEnv });
  const upstream = installUpstream();
  const logs = captureLogs();
  let server;
  try {
    const app = createApp(deps);
    server = await new Promise((resolve) => {
      const s = app.listen(0, "127.0.0.1", () => resolve(s));
    });
    const base = `http://127.0.0.1:${server.address().port}`;
    return await fn({ base, port: server.address().port, upstream: upstream.state, logs: logs.lines });
  } finally {
    if (server) {
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
    logs.restore();
    upstream.restore();
    restoreEnv();
  }
}

function pkcePair() {
  const verifier = "test-verifier-0123456789-abcdefghijklmnopqrstuvwxyz-ABCDEF"; // pragma: allowlist secret
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  return { verifier, challenge };
}

async function register(base, overrides = {}) {
  const res = await fetch(`${base}/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      client_name: "Test Client",
      redirect_uris: [REDIRECT],
      token_endpoint_auth_method: "none",
      grant_types: ["authorization_code", "refresh_token"],
      response_types: ["code"],
      ...overrides,
    }),
  });
  return { status: res.status, body: await res.json() };
}

async function openSignIn(base, clientId, challenge, overrides = {}) {
  const params = new URLSearchParams({
    response_type: "code",
    client_id: clientId,
    redirect_uri: REDIRECT,
    code_challenge: challenge,
    code_challenge_method: "S256",
    state: "state-123",
    resource: RESOURCE,
    ...overrides,
  });
  const res = await fetch(`${base}/authorize?${params}`, { redirect: "manual" });
  const html = await res.text();
  const ticket = html.match(/name="ticket" value="([^"]+)"/)?.[1];
  return { res, html, ticket };
}

function submitSignIn(base, ticket, apiToken, headers = {}, fields = {}) {
  return fetch(`${base}/oauth/consent`, {
    method: "POST",
    redirect: "manual",
    headers: { "Content-Type": "application/x-www-form-urlencoded", ...headers },
    body: new URLSearchParams({ ticket, api_token: apiToken, ...fields }),
  });
}

async function tokenRequest(base, params) {
  const res = await fetch(`${base}/token`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(params),
  });
  return { status: res.status, body: await res.json() };
}

// Registers a client, signs in with the API token and stops at the redirect
// that carries the authorization code.
async function signInToCode(base, clientOverrides, fields) {
  const { body: client } = await register(base, clientOverrides);
  const { verifier, challenge } = pkcePair();
  const { ticket } = await openSignIn(base, client.client_id, challenge);
  assert.ok(ticket, "sign-in page should carry a ticket");
  const consent = await submitSignIn(base, ticket, API_TOKEN, {}, fields);
  assert.equal(consent.status, 303);
  const location = new URL(consent.headers.get("location"));
  return { client, verifier, location, code: location.searchParams.get("code") };
}

function exchangeCode(base, { client, verifier, code }, overrides = {}) {
  return tokenRequest(base, {
    grant_type: "authorization_code",
    code,
    code_verifier: verifier,
    client_id: client.client_id,
    redirect_uri: REDIRECT,
    resource: RESOURCE,
    ...overrides,
  });
}

async function signIn(base, clientOverrides, fields) {
  const pending = await signInToCode(base, clientOverrides, fields);
  const exchanged = await exchangeCode(base, pending);
  assert.equal(exchanged.status, 200, JSON.stringify(exchanged.body));
  return { ...pending, tokens: exchanged.body };
}

function grantIdFrom(logs) {
  const line = logs.find((entry) => entry.msg === "oauth_grant_issued");
  assert.ok(line, "sign-in should log oauth_grant_issued");
  return line.grantId;
}

function mcpPost(base, headers, message, path = "/mcp") {
  return fetch(`${base}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
      ...headers,
    },
    body: JSON.stringify(
      message || {
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: {
          protocolVersion: "2025-03-26",
          capabilities: {},
          clientInfo: { name: "oauth-test", version: "1.0" },
        },
      },
    ),
  });
}

const bearer = (token) => ({ Authorization: `Bearer ${token}` });

const storeCall = {
  jsonrpc: "2.0",
  id: 2,
  method: "tools/call",
  params: { name: "store_memory", arguments: { content: "OAuth test memory" } },
};

function rawGet(port, path, headers) {
  return new Promise((resolve, reject) => {
    const req = http.request({ hostname: "127.0.0.1", port, path, headers }, (res) => {
      res.resume();
      res.on("end", () => resolve(res));
    });
    req.on("error", reject);
    req.end();
  });
}

// ---------------------------------------------------------------------------
// Off by default
// ---------------------------------------------------------------------------

test("without MCP_OAUTH_SECRET there are no OAuth endpoints and no challenge", async () => {
  await withBridge({ MCP_OAUTH_SECRET: undefined }, async ({ base }) => {
    for (const path of [
      "/.well-known/oauth-protected-resource/mcp",
      "/.well-known/oauth-authorization-server",
      "/authorize",
    ]) {
      assert.equal((await fetch(`${base}${path}`)).status, 404, path);
    }
    for (const path of ["/register", "/token", "/revoke", "/oauth/consent"]) {
      assert.equal((await fetch(`${base}${path}`, { method: "POST" })).status, 404, path);
    }
    const unauthenticated = await mcpPost(base, {});
    assert.equal(unauthenticated.status, 401);
    assert.equal(unauthenticated.headers.get("www-authenticate"), null);
  });
});

test("a secret with no public URL leaves OAuth off instead of guessing one", async () => {
  await withBridge({ MCP_PUBLIC_URL: undefined, RAILWAY_PUBLIC_DOMAIN: undefined }, async ({ base, logs }) => {
    assert.equal((await fetch(`${base}/.well-known/oauth-authorization-server`)).status, 404);
    assert.equal((await mcpPost(base, {})).headers.get("www-authenticate"), null);
    assert.ok(logs.some((entry) => entry.msg === "oauth_disabled" && entry.level === "warn"));
  });
});

test("an unusable OAuth setting stops the bridge from starting", () => {
  const cases = [
    [{ MCP_OAUTH_SECRET: "too-short" }, /MCP_OAUTH_SECRET/], // pragma: allowlist secret
    [{ MCP_PUBLIC_URL: "http://bridge.example.test" }, /MCP_PUBLIC_URL/],
    [{ MCP_OAUTH_NOT_BEFORE: "next tuesday-ish" }, /MCP_OAUTH_NOT_BEFORE/],
  ];
  for (const [env, pattern] of cases) {
    const restoreEnv = setEnv({ ...BASE_ENV, ...env });
    const logs = captureLogs();
    try {
      assert.throws(() => createApp(), pattern, JSON.stringify(env));
    } finally {
      logs.restore();
      restoreEnv();
    }
  }
});

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

test("discovery documents point clients at this bridge", async () => {
  await withBridge({}, async ({ base }) => {
    for (const path of ["/.well-known/oauth-protected-resource/mcp", "/.well-known/oauth-protected-resource"]) {
      const resource = await (await fetch(`${base}${path}`)).json();
      assert.equal(resource.resource, "https://bridge.example.test/mcp", path);
      assert.deepEqual(resource.authorization_servers, ["https://bridge.example.test/"], path);
      assert.deepEqual(resource.bearer_methods_supported, ["header"], path);
    }

    const server = await (await fetch(`${base}/.well-known/oauth-authorization-server`)).json();
    assert.equal(server.issuer, "https://bridge.example.test/");
    assert.equal(server.authorization_endpoint, "https://bridge.example.test/authorize");
    assert.equal(server.token_endpoint, "https://bridge.example.test/token");
    assert.equal(server.registration_endpoint, "https://bridge.example.test/register");
    assert.equal(server.revocation_endpoint, "https://bridge.example.test/revoke");
    assert.deepEqual(server.response_types_supported, ["code"]);
    assert.deepEqual(server.code_challenge_methods_supported, ["S256"]);
    assert.deepEqual(server.grant_types_supported, ["authorization_code", "refresh_token"]);
    assert.ok(server.token_endpoint_auth_methods_supported.includes("none"));
  });
});

test("the Railway public domain is the default public URL", async () => {
  await withBridge(
    { MCP_PUBLIC_URL: undefined, RAILWAY_PUBLIC_DOMAIN: "mcp-automem-production.up.railway.app" },
    async ({ base }) => {
      const server = await (await fetch(`${base}/.well-known/oauth-authorization-server`)).json();
      assert.equal(server.issuer, "https://mcp-automem-production.up.railway.app/");
    },
  );
});

test("the public URL's host passes the Host allowlist without extra settings", async () => {
  await withBridge({}, async ({ port }) => {
    const res = await rawGet(port, "/.well-known/oauth-authorization-server", { host: "bridge.example.test" });
    assert.equal(res.statusCode, 200);
  });
});

test("a request with no token is challenged with the resource metadata URL", async () => {
  await withBridge({}, async ({ base }) => {
    const res = await mcpPost(base, {});
    assert.equal(res.status, 401);
    assert.equal(
      res.headers.get("www-authenticate"),
      'Bearer resource_metadata="https://bridge.example.test/.well-known/oauth-protected-resource/mcp"',
    );
  });
});

// ---------------------------------------------------------------------------
// Sign-in and token use
// ---------------------------------------------------------------------------

test("signing in yields tokens that reach AutoMem with the owner's API token", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens, location } = await signIn(base);

    assert.equal(location.origin + location.pathname, REDIRECT);
    assert.equal(location.searchParams.get("state"), "state-123");
    assert.equal(tokens.token_type.toLowerCase(), "bearer");
    assert.equal(tokens.expires_in, 3600);
    assert.ok(tokens.refresh_token);
    // The client must never be able to read the API token out of what it holds.
    for (const issued of [tokens.access_token, tokens.refresh_token]) {
      assert.equal(issued.includes(API_TOKEN), false);
      assert.equal(Buffer.from(issued, "base64url").toString("latin1").includes(API_TOKEN), false);
    }

    assert.equal((await mcpPost(base, bearer(tokens.access_token))).status, 200);

    upstream.requests.length = 0;
    const stored = await (await mcpPost(base, bearer(tokens.access_token), storeCall)).json();
    assert.notEqual(stored.result.isError, true, JSON.stringify(stored));
    assert.deepEqual(
      upstream.requests.map((r) => [r.method, r.path, r.authorization]),
      [["POST", "/memory", `Bearer ${API_TOKEN}`]],
    );
  });
});

test("sign-in with a token AutoMem rejects issues no code", async () => {
  await withBridge({}, async ({ base, logs }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    const res = await submitSignIn(base, ticket, "not-the-api-token");

    assert.equal(res.status, 401);
    assert.equal(res.headers.get("location"), null);
    const html = await res.text();
    assert.match(html, /name="ticket" value="/, "the page should let the owner try again");
    assert.equal(html.includes("not-the-api-token"), false);
    assert.equal(logs.some((entry) => entry.msg === "oauth_grant_issued"), false);
    assert.equal(JSON.stringify(logs).includes("not-the-api-token"), false);
  });
});

test("sign-in while AutoMem is unreachable issues no code", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    upstream.mode = "down";
    const res = await submitSignIn(base, ticket, API_TOKEN);
    assert.equal(res.status, 503);
    assert.equal(res.headers.get("location"), null);
  });
});

test("a 200 from something that is not AutoMem does not count as a sign-in", async () => {
  await withBridge({}, async ({ base, upstream, logs }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    upstream.mode = "impostor";
    const res = await submitSignIn(base, ticket, "any-token-at-all");
    assert.equal(res.status, 503);
    assert.equal(res.headers.get("location"), null);
    assert.equal(logs.some((entry) => entry.msg === "oauth_grant_issued"), false);
  });
});

test("a forged or missing sign-in ticket is refused before AutoMem is asked", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    upstream.requests.length = 0;

    for (const bad of [`${ticket.slice(0, -4)}AAAA`, "", "amtk_made-up"]) {
      const res = await submitSignIn(base, bad, API_TOKEN);
      assert.equal(res.status, 400, bad);
      assert.equal(res.headers.get("location"), null);
    }
    assert.equal(upstream.requests.length, 0);
  });
});

test("a sign-in page left open for more than ten minutes no longer signs in", async (t) => {
  await withBridge({}, async ({ base, upstream }) => {
    t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    t.mock.timers.tick(601_000);
    upstream.requests.length = 0;
    const res = await submitSignIn(base, ticket, API_TOKEN);
    assert.equal(res.status, 400);
    assert.equal(res.headers.get("location"), null);
    assert.equal(upstream.requests.length, 0);
  });
});

test("the API token never appears in the bridge's logs", async () => {
  await withBridge({}, async ({ base, logs }) => {
    const { tokens } = await signIn(base);
    await mcpPost(base, bearer(tokens.access_token), storeCall);
    const dump = JSON.stringify(logs);
    assert.equal(dump.includes(API_TOKEN), false);
    assert.equal(dump.includes(tokens.access_token), false);
    assert.equal(dump.includes(tokens.refresh_token), false);
  });
});

// ---------------------------------------------------------------------------
// Code exchange
// ---------------------------------------------------------------------------

test("a wrong PKCE verifier is refused", async () => {
  await withBridge({}, async ({ base }) => {
    const pending = await signInToCode(base);
    const res = await exchangeCode(base, pending, { code_verifier: "some-other-verifier-0123456789-0123456789-01234" });
    assert.equal(res.status, 400);
    assert.equal(res.body.error, "invalid_grant");
    assert.equal(res.body.access_token, undefined);
  });
});

test("an authorization code works once, and replaying it ends the grant", async () => {
  await withBridge({}, async ({ base }) => {
    const pending = await signInToCode(base);
    const first = await exchangeCode(base, pending);
    assert.equal(first.status, 200);

    const replay = await exchangeCode(base, pending);
    assert.equal(replay.status, 400);
    assert.equal(replay.body.error, "invalid_grant");

    assert.equal((await mcpPost(base, bearer(first.body.access_token))).status, 401);
    const refresh = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: first.body.refresh_token,
      client_id: pending.client.client_id,
    });
    assert.equal(refresh.body.error, "invalid_grant");
  });
});

test("an authorization code expires after a minute", async (t) => {
  await withBridge({}, async ({ base }) => {
    t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
    const pending = await signInToCode(base);
    t.mock.timers.tick(61_000);
    const res = await exchangeCode(base, pending);
    assert.equal(res.status, 400);
    assert.equal(res.body.error, "invalid_grant");
  });
});

test("a code is bound to its client, redirect URI and resource", async () => {
  await withBridge({}, async ({ base }) => {
    const other = (await register(base, { client_name: "Other Client" })).body;
    const cases = [
      { client_id: other.client_id },
      { redirect_uri: "https://client.example.test/other" },
      { resource: "https://elsewhere.example.test/mcp" },
    ];
    for (const overrides of cases) {
      const pending = await signInToCode(base);
      const res = await exchangeCode(base, pending, overrides);
      assert.equal(res.status, 400, JSON.stringify(overrides));
      assert.equal(res.body.access_token, undefined);
    }
  });
});

// ---------------------------------------------------------------------------
// Access tokens
// ---------------------------------------------------------------------------

test("a tampered access token is refused with an invalid_token challenge", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens } = await signIn(base);
    upstream.requests.length = 0;
    const last = tokens.access_token.at(-1);
    const tampered = tokens.access_token.slice(0, -1) + (last === "A" ? "B" : "A");

    const res = await mcpPost(base, bearer(tampered), storeCall);
    assert.equal(res.status, 401);
    assert.match(res.headers.get("www-authenticate"), /^Bearer error="invalid_token"/);
    assert.match(res.headers.get("www-authenticate"), /resource_metadata="https:\/\/bridge\.example\.test\//);
    assert.equal(upstream.requests.length, 0);
  });
});

test("only the exact token that was issued is accepted", async () => {
  await withBridge({}, async ({ base }) => {
    const { tokens } = await signIn(base);
    // Base64 decoders skip these characters, so each decodes to the same bytes.
    for (const respelled of [`${tokens.access_token}=`, `${tokens.access_token}.`, `${tokens.access_token}==`]) {
      assert.equal((await mcpPost(base, bearer(respelled))).status, 401, respelled.slice(-3));
    }
    assert.equal((await mcpPost(base, bearer(tokens.access_token))).status, 200);
  });
});

test("an access token stops working after an hour", async (t) => {
  await withBridge({}, async ({ base }) => {
    t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
    const { tokens } = await signIn(base);
    t.mock.timers.tick(3_599_000);
    assert.equal((await mcpPost(base, bearer(tokens.access_token))).status, 200);
    t.mock.timers.tick(2_000);
    assert.equal((await mcpPost(base, bearer(tokens.access_token))).status, 401);
  });
});

test("tokens of one kind are not accepted as another", async () => {
  await withBridge({}, async ({ base }) => {
    const pending = await signInToCode(base);
    assert.equal((await mcpPost(base, bearer(pending.code))).status, 401);

    const { body: tokens } = await exchangeCode(base, pending);
    assert.equal((await mcpPost(base, bearer(tokens.refresh_token))).status, 401);
    const res = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: tokens.access_token,
      client_id: pending.client.client_id,
    });
    assert.equal(res.status, 400);
    assert.equal(res.body.error, "invalid_grant");
  });
});

// ---------------------------------------------------------------------------
// Refresh
// ---------------------------------------------------------------------------

test("refresh returns a new pair that works, bound to the same client", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens, client } = await signIn(base);
    const refreshed = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: tokens.refresh_token,
      client_id: client.client_id,
    });
    assert.equal(refreshed.status, 200, JSON.stringify(refreshed.body));
    assert.notEqual(refreshed.body.access_token, tokens.access_token);
    assert.ok(refreshed.body.refresh_token);

    upstream.requests.length = 0;
    const stored = await (await mcpPost(base, bearer(refreshed.body.access_token), storeCall)).json();
    assert.notEqual(stored.result.isError, true);
    assert.equal(upstream.requests[0].authorization, `Bearer ${API_TOKEN}`);

    const other = (await register(base, { client_name: "Other Client" })).body;
    const stolen = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: tokens.refresh_token,
      client_id: other.client_id,
    });
    assert.equal(stolen.status, 400);
    assert.equal(stolen.body.error, "invalid_grant");
  });
});

test("refresh ends the grant once AutoMem rejects the API token", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens, client } = await signIn(base);
    upstream.mode = "reject";
    const res = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: tokens.refresh_token,
      client_id: client.client_id,
    });
    assert.equal(res.status, 400);
    assert.equal(res.body.error, "invalid_grant");
  });
});

test("refresh asks the client to retry while AutoMem is unreachable", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens, client } = await signIn(base);
    upstream.mode = "down";
    const res = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: tokens.refresh_token,
      client_id: client.client_id,
    });
    assert.equal(res.status, 500);
    assert.notEqual(res.body.error, "invalid_grant");
    assert.equal(res.body.access_token, undefined);
  });
});

test("a refresh token expires after 90 idle days", async (t) => {
  await withBridge({}, async ({ base }) => {
    t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
    const { tokens, client } = await signIn(base);
    const refresh = (refreshToken) =>
      tokenRequest(base, { grant_type: "refresh_token", refresh_token: refreshToken, client_id: client.client_id });

    t.mock.timers.tick(89 * 86_400_000);
    const renewed = await refresh(tokens.refresh_token);
    assert.equal(renewed.status, 200);

    // Using it slid the window: the new token outlives the original 90 days.
    t.mock.timers.tick(2 * 86_400_000);
    assert.equal((await refresh(tokens.refresh_token)).body.error, "invalid_grant");
    assert.equal((await refresh(renewed.body.refresh_token)).status, 200);
  });
});

// ---------------------------------------------------------------------------
// Statelessness and revocation
// ---------------------------------------------------------------------------

async function issueOnFreshBridge() {
  return withBridge({}, async ({ base, logs }) => {
    const signedIn = await signIn(base);
    return { ...signedIn, grantId: grantIdFrom(logs) };
  });
}

async function assertGrantRefused(base, issued) {
  assert.equal((await mcpPost(base, bearer(issued.tokens.access_token))).status, 401);
  const res = await tokenRequest(base, {
    grant_type: "refresh_token",
    refresh_token: issued.tokens.refresh_token,
    client_id: issued.client.client_id,
  });
  assert.equal(res.status, 400);
  assert.equal(res.body.error, "invalid_grant");
}

test("tokens survive a restart with the same secret", async () => {
  const issued = await issueOnFreshBridge();
  await withBridge({}, async ({ base }) => {
    assert.equal((await mcpPost(base, bearer(issued.tokens.access_token))).status, 200);
    const res = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: issued.tokens.refresh_token,
      client_id: issued.client.client_id,
    });
    assert.equal(res.status, 200);
  });
});

test("rotating MCP_OAUTH_SECRET refuses every earlier token and client", async () => {
  const issued = await issueOnFreshBridge();
  await withBridge({ MCP_OAUTH_SECRET: OTHER_SECRET }, async ({ base }) => {
    assert.equal((await mcpPost(base, bearer(issued.tokens.access_token))).status, 401);
    const res = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: issued.tokens.refresh_token,
      client_id: issued.client.client_id,
    });
    assert.equal(res.status, 400);
    assert.equal(res.body.access_token, undefined);
  });
});

test("a grant listed in MCP_OAUTH_REVOKED_GRANTS is refused, others are not", async () => {
  const revoked = await issueOnFreshBridge();
  const kept = await issueOnFreshBridge();
  assert.notEqual(revoked.grantId, kept.grantId);
  await withBridge({ MCP_OAUTH_REVOKED_GRANTS: `some-other-id, ${revoked.grantId}` }, async ({ base }) => {
    await assertGrantRefused(base, revoked);
    assert.equal((await mcpPost(base, bearer(kept.tokens.access_token))).status, 200);
  });
});

test("MCP_OAUTH_NOT_BEFORE refuses grants signed in before it", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.parse("2026-12-20T00:00:00Z") });
  const before = await issueOnFreshBridge();
  t.mock.timers.setTime(Date.parse("2026-12-22T00:00:00Z"));
  const after = await issueOnFreshBridge();

  await withBridge({ MCP_OAUTH_NOT_BEFORE: "2026-12-21T00:00:00Z" }, async ({ base }) => {
    await assertGrantRefused(base, before);
    assert.equal((await mcpPost(base, bearer(after.tokens.access_token))).status, 200);
  });
});

test("tokens issued for another public URL are refused", async () => {
  const issued = await issueOnFreshBridge();
  await withBridge({ MCP_PUBLIC_URL: "https://other-bridge.example.test" }, async ({ base }) => {
    await assertGrantRefused(base, issued);
  });
});

test("/revoke ends the grant behind a token", async () => {
  await withBridge({}, async ({ base }) => {
    const issued = await signIn(base);
    const res = await fetch(`${base}/revoke`, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ token: issued.tokens.refresh_token, client_id: issued.client.client_id }),
    });
    assert.equal(res.status, 200);
    await assertGrantRefused(base, issued);
  });
});

// ---------------------------------------------------------------------------
// Clients and the sign-in page
// ---------------------------------------------------------------------------

test("registration takes app-scheme and loopback redirect URIs", async () => {
  await withBridge({}, async ({ base }) => {
    const redirectUris = [
      "cursor://anysphere.cursor-mcp/oauth/callback",
      "https://www.cursor.com/agents/mcp/oauth/callback",
      "http://localhost:8787/callback",
    ];
    const { status, body: client } = await register(base, { redirect_uris: redirectUris });
    assert.equal(status, 201, JSON.stringify(client));
    assert.deepEqual(client.redirect_uris, redirectUris);

    const { challenge } = pkcePair();
    const { ticket } = await openSignIn(base, client.client_id, challenge, { redirect_uri: redirectUris[0] });
    const consent = await submitSignIn(base, ticket, API_TOKEN);
    assert.equal(consent.status, 303);
    assert.match(consent.headers.get("location"), /^cursor:\/\/anysphere\.cursor-mcp\/oauth\/callback\?code=/);
  });
});

test("registration refuses redirect URIs that could leak or run the code", async () => {
  await withBridge({}, async ({ base }) => {
    const refused = [
      ["http://client.example.test/callback"],
      ["https://client.example.test/callback#fragment"],
      ["file:///etc/passwd"],
      [],
    ];
    for (const redirectUris of refused) {
      const { status } = await register(base, { redirect_uris: redirectUris });
      assert.equal(status, 400, JSON.stringify(redirectUris));
    }
  });
});

test("a confidential client must present its secret at the token endpoint", async () => {
  await withBridge({}, async ({ base }) => {
    const pending = await signInToCode(base, { token_endpoint_auth_method: "client_secret_post" });
    assert.ok(pending.client.client_secret);

    const withoutSecret = await exchangeCode(base, pending);
    assert.equal(withoutSecret.status, 400);
    assert.equal(withoutSecret.body.error, "invalid_client");

    const withSecret = await exchangeCode(base, pending, { client_secret: pending.client.client_secret });
    assert.equal(withSecret.status, 200);
  });
});

test("authorize refuses an unknown client, an unregistered redirect URI and a foreign resource", async () => {
  await withBridge({}, async ({ base }) => {
    const { body: client } = await register(base);
    const { challenge } = pkcePair();

    const forged = `${client.client_id.slice(0, -4)}AAAA`;
    const unknown = await openSignIn(base, forged, challenge);
    assert.equal(unknown.res.status, 400);
    assert.equal(unknown.ticket, undefined);

    const elsewhere = await openSignIn(base, client.client_id, challenge, {
      redirect_uri: "https://attacker.example.test/callback",
    });
    assert.equal(elsewhere.res.status, 400);
    assert.equal(elsewhere.res.headers.get("location"), null);
    assert.equal(elsewhere.ticket, undefined);

    const foreign = await openSignIn(base, client.client_id, challenge, {
      resource: "https://elsewhere.example.test/mcp",
    });
    assert.equal(foreign.res.status, 302);
    const location = new URL(foreign.res.headers.get("location"));
    assert.equal(location.origin + location.pathname, REDIRECT);
    assert.equal(location.searchParams.get("error"), "invalid_target");
    assert.equal(location.searchParams.get("code"), null);
  });
});

test("the sign-in page names the app, shows where the code goes, and cannot be framed or scripted", async () => {
  await withBridge({}, async ({ base }) => {
    const { body: client } = await register(base, { client_name: '<script>alert("x")</script>' });
    const { res, html } = await openSignIn(base, client.client_id, pkcePair().challenge);

    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /^text\/html/);
    assert.equal(html.includes("<script"), false);
    assert.ok(html.includes("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"));
    assert.ok(html.includes("client.example.test"), "the redirect host should be shown");

    const csp = res.headers.get("content-security-policy");
    assert.match(csp, /default-src 'none'/);
    assert.match(csp, /frame-ancestors 'none'/);
    assert.equal(csp.includes("'unsafe-inline'"), false);
    assert.equal(res.headers.get("x-frame-options"), "DENY");
    assert.equal(res.headers.get("cache-control"), "no-store");
  });
});

test("sign-in attempts are rate limited per client address", async () => {
  await withBridge({ RATE_LIMIT_OAUTH_SIGNIN_MAX: "2" }, async ({ base, upstream }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    assert.equal((await submitSignIn(base, ticket, "guess-1")).status, 401);
    assert.equal((await submitSignIn(base, ticket, "guess-2")).status, 401);
    upstream.requests.length = 0;
    assert.equal((await submitSignIn(base, ticket, API_TOKEN)).status, 429);
    assert.equal(upstream.requests.length, 0);
  });
});

test("the sign-in form works from the bridge's own origin when origins are restricted", async () => {
  await withBridge({ MCP_ALLOWED_ORIGINS: "https://ok.example.test" }, async ({ base }) => {
    const { body: client } = await register(base);
    const { ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);

    const foreign = await submitSignIn(base, ticket, API_TOKEN, { Origin: "https://evil.example.test" });
    assert.equal(foreign.status, 403);
    const own = await submitSignIn(base, ticket, API_TOKEN, { Origin: "https://bridge.example.test" });
    assert.equal(own.status, 303);
  });
});

// ---------------------------------------------------------------------------
// Header auth alongside OAuth
// ---------------------------------------------------------------------------

test("a static header token still passes straight through with OAuth on", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const stored = await (await mcpPost(base, { "X-API-Key": API_TOKEN }, storeCall)).json();
    assert.notEqual(stored.result.isError, true);
    assert.equal(upstream.requests.at(-1).authorization, `Bearer ${API_TOKEN}`);
  });
});

test("a token in the URL is still refused with OAuth on, and the reply says why", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const res = await mcpPost(base, {}, storeCall, `/mcp?api_key=${API_TOKEN}`);
    assert.equal(res.status, 401);
    const body = await res.json();
    assert.match(body.error, /URL/);
    assert.equal(body.error.includes(API_TOKEN), false);
    assert.equal(upstream.requests.length, 0);
  });
});

test("the legacy SSE endpoint does not take bridge-issued tokens", async () => {
  await withBridge({}, async ({ base, upstream }) => {
    const { tokens } = await signIn(base);
    upstream.requests.length = 0;
    const res = await fetch(`${base}/mcp/sse`, { headers: { ...bearer(tokens.access_token), Accept: "text/event-stream" } });
    assert.equal(res.status, 401);
    await res.body?.cancel();
    assert.equal(upstream.requests.length, 0);
  });
});

// ---------------------------------------------------------------------------
// Client metadata documents (URL client ids) and the iss parameter
// ---------------------------------------------------------------------------

const CIMD_ID = "https://app.example.test/oauth/client.json";
const cimdDocument = (overrides = {}) => ({
  client_id: CIMD_ID,
  client_name: "Example App",
  redirect_uris: [REDIRECT],
  token_endpoint_auth_method: "none",
  ...overrides,
});

// Stands in for the hosts that publish client metadata documents.
function documentHost(documents) {
  const calls = [];
  return {
    calls,
    fetchClientDocument: async (url) => {
      calls.push(url);
      const entry = documents[url];
      if (entry instanceof Error) throw entry;
      if (!entry) throw Object.assign(new Error("client id URL answered 404"), { transient: false });
      return { body: JSON.stringify(entry), maxAge: 600 };
    },
  };
}

test("the metadata says URL client ids and the iss parameter are supported", async () => {
  await withBridge({}, async ({ base }) => {
    const metadata = await (await fetch(`${base}/.well-known/oauth-authorization-server`)).json();
    assert.equal(metadata.client_id_metadata_document_supported, true);
    assert.equal(metadata.authorization_response_iss_parameter_supported, true);
    assert.ok(metadata.token_endpoint_auth_methods_supported.includes("none"));
  });
});

test("a client known only by its metadata document URL signs in and reaches AutoMem", async () => {
  const host = documentHost({ [CIMD_ID]: cimdDocument() });
  await withBridge({}, async ({ base, upstream }) => {
    const { verifier, challenge } = pkcePair();
    const { res, html, ticket } = await openSignIn(base, CIMD_ID, challenge);
    assert.equal(res.status, 200);
    assert.ok(html.includes("Example App"));
    assert.ok(html.includes("app.example.test"), "the host that publishes the client should be shown");

    const consent = await submitSignIn(base, ticket, API_TOKEN);
    assert.equal(consent.status, 303);
    const code = new URL(consent.headers.get("location")).searchParams.get("code");
    const client = { client_id: CIMD_ID };
    const exchanged = await exchangeCode(base, { client, verifier, code });
    assert.equal(exchanged.status, 200, JSON.stringify(exchanged.body));

    const stored = await (await mcpPost(base, bearer(exchanged.body.access_token), storeCall)).json();
    assert.notEqual(stored.result.isError, true);
    assert.equal(upstream.requests.at(-1).authorization, `Bearer ${API_TOKEN}`);

    const refreshed = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: exchanged.body.refresh_token,
      client_id: CIMD_ID,
      resource: RESOURCE,
    });
    assert.equal(refreshed.status, 200, JSON.stringify(refreshed.body));
  }, host);
});

test("a URL client id whose document fails the checks is refused without a redirect", async () => {
  const dotted = "https://app.example.test/a/../client.json";
  const host = documentHost({
    [CIMD_ID]: cimdDocument({ client_id: "https://other.example.test/client.json" }),
    [dotted]: cimdDocument({ client_id: dotted }),
  });
  await withBridge({}, async ({ base, logs }) => {
    for (const id of [CIMD_ID, "https://missing.example.test/client.json", dotted]) {
      const { res, html } = await openSignIn(base, id, pkcePair().challenge);
      assert.equal(res.status, 400, id);
      assert.equal(JSON.parse(html).error, "invalid_client");
      assert.equal(res.headers.get("location"), null);
    }
    assert.equal(host.calls.includes(dotted), false, "a non-canonical id is never fetched");

    const token = await tokenRequest(base, { grant_type: "refresh_token", refresh_token: "amrt_x", client_id: CIMD_ID });
    assert.equal(token.status, 400);
    assert.equal(token.body.error, "invalid_client");
    assert.ok(logs.some((entry) => entry.msg === "oauth_client_document_rejected"));
  }, host);
});

test("when a client's document host is down the answer is a server error, not an unknown client", async () => {
  const host = documentHost({ [CIMD_ID]: Object.assign(new Error("could not reach the client id URL"), { transient: true }) });
  await withBridge({}, async ({ base }) => {
    const { res, html } = await openSignIn(base, CIMD_ID, pkcePair().challenge);
    assert.equal(res.status, 500);
    assert.equal(JSON.parse(html).error, "server_error");

    const token = await tokenRequest(base, { grant_type: "refresh_token", refresh_token: "amrt_x", client_id: CIMD_ID });
    assert.equal(token.status, 500);
  }, host);
});

test("a native client's loopback redirect matches on any port, and only its own path", async () => {
  const id = "https://native.example.test/oauth/client-metadata";
  const host = documentHost({
    [id]: cimdDocument({ client_id: id, redirect_uris: ["http://localhost/callback", "http://127.0.0.1/callback"] }),
  });
  await withBridge({}, async ({ base }) => {
    const { verifier, challenge } = pkcePair();
    const redirect = "http://localhost:53123/callback";
    const { res, ticket } = await openSignIn(base, id, challenge, { redirect_uri: redirect });
    assert.equal(res.status, 200);

    const consent = await submitSignIn(base, ticket, API_TOKEN);
    const location = new URL(consent.headers.get("location"));
    assert.equal(location.origin + location.pathname, redirect);
    const exchanged = await exchangeCode(
      base,
      { client: { client_id: id }, verifier, code: location.searchParams.get("code") },
      { redirect_uri: redirect },
    );
    assert.equal(exchanged.status, 200, JSON.stringify(exchanged.body));

    const other = await openSignIn(base, id, challenge, { redirect_uri: "http://localhost:53123/elsewhere" });
    assert.equal(other.res.status, 400);
  }, host);
});

test("every authorization response names the issuer", async () => {
  await withBridge({}, async ({ base }) => {
    const pending = await signInToCode(base);
    assert.equal(pending.location.searchParams.get("iss"), `${PUBLIC_URL}/`);

    // The error redirects the SDK builds carry it too.
    const { res } = await openSignIn(base, pending.client.client_id, pkcePair().challenge, {
      resource: "https://elsewhere.example.test/mcp",
    });
    assert.equal(res.status, 302);
    const back = new URL(res.headers.get("location"));
    assert.equal(back.searchParams.get("error"), "invalid_target");
    assert.equal(back.searchParams.get("iss"), `${PUBLIC_URL}/`);
  });
});

// ---------------------------------------------------------------------------
// Read-only grants
// ---------------------------------------------------------------------------

const READ_TOOLS = ["check_database_health", "recall_memory"];
const WRITE_CALLS = [
  ["store_memory", { content: "should not be stored" }],
  ["store_memory", { memories: [{ content: "x" }] }],
  ["update_memory", { memory_id: STORED_ID, content: "should not change" }],
  ["delete_memory", { memory_id: STORED_ID }],
  ["delete_memory", { tags: ["x"] }],
  ["associate_memories", { memory1_id: STORED_ID, memory2_id: STORED_ID, type: "RELATES_TO", strength: 0.5 }],
];

const callTool = async (base, token, name, args) =>
  (await (await mcpPost(base, bearer(token), { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name, arguments: args } })).json()).result;

async function toolNames(base, headers) {
  const listed = await (await mcpPost(base, headers, { jsonrpc: "2.0", id: 3, method: "tools/list" })).json();
  return listed.result.tools.map((tool) => tool.name).sort();
}

test("the sign-in page offers full access by default and keeps a read-only choice after an error", async () => {
  await withBridge({}, async ({ base }) => {
    const { body: client } = await register(base);
    const { html, ticket } = await openSignIn(base, client.client_id, pkcePair().challenge);
    assert.match(html, /name="access" value="full" checked/);
    assert.match(html, /name="access" value="read">/);

    const retry = await submitSignIn(base, ticket, "wrong-token", {}, { access: "read" });
    assert.equal(retry.status, 401);
    assert.match(await retry.text(), /name="access" value="read" checked/);
  });
});

test("a read-only connection lists and can call only the tools that read", async () => {
  await withBridge({}, async ({ base, upstream, logs }) => {
    const { tokens } = await signIn(base, undefined, { access: "read" });
    assert.deepEqual(await toolNames(base, bearer(tokens.access_token)), READ_TOOLS);
    assert.equal(logs.find((entry) => entry.msg === "oauth_grant_issued").access, "read");

    upstream.requests.length = 0;
    for (const [name, args] of WRITE_CALLS) {
      const result = await callTool(base, tokens.access_token, name, args);
      assert.equal(result.isError, true, name);
      assert.match(result.content[0].text, /read-only/, name);
    }
    assert.deepEqual(
      logs.filter((entry) => entry.msg === "tool_refused_read_only").map((entry) => entry.tool),
      WRITE_CALLS.map(([name]) => name),
    );

    // Too long for any connection: refused for its size before the grant is checked.
    const oversized = await callTool(base, tokens.access_token, "store_memory", { content: "x".repeat(2001) });
    assert.equal(oversized.isError, true);
    assert.match(oversized.content[0].text, /exceeds hard limit/);
    assert.equal(upstream.requests.length, 0, "a refused write never reaches AutoMem");

    const recalled = await callTool(base, tokens.access_token, "recall_memory", { query: "anything" });
    assert.notEqual(recalled.isError, true);
    assert.ok(upstream.requests.some((request) => request.path.startsWith("/recall?")));
  });
});

test("read-only survives a refresh, and full connections still get every tool", async () => {
  await withBridge({}, async ({ base, logs }) => {
    const readOnly = await signIn(base, undefined, { access: "read" });
    const refreshed = await tokenRequest(base, {
      grant_type: "refresh_token",
      refresh_token: readOnly.tokens.refresh_token,
      client_id: readOnly.client.client_id,
      resource: RESOURCE,
    });
    assert.equal(refreshed.status, 200, JSON.stringify(refreshed.body));
    assert.deepEqual(await toolNames(base, bearer(refreshed.body.access_token)), READ_TOOLS);

    const full = await signIn(base);
    assert.equal(logs.filter((entry) => entry.msg === "oauth_grant_issued").at(-1).access, "full");
    const everything = await toolNames(base, bearer(full.tokens.access_token));
    assert.equal(everything.length, 6);
    assert.ok(everything.includes("store_memory") && everything.includes("delete_memory"));
    assert.deepEqual(await toolNames(base, { "X-API-Key": API_TOKEN }), everything);
  });
});
