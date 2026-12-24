import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import {
  createClientMetadataResolver,
  fetchClientDocument,
  isPublicAddress,
  parseClientIdUrl,
} from "../client-metadata.js";

const CLIENT_ID = "https://app.example.test/oauth/client.json";
const PUBLIC_ADDRESS = { address: "93.184.216.34", family: 4 };

// The documents Claude Code and ChatGPT publish, as fetched on 2026-12-24.
const CLAUDE_CODE_DOCUMENT = {
  client_id: "https://claude.ai/oauth/claude-code-client-metadata",
  client_name: "Claude Code",
  client_uri: "https://claude.ai",
  redirect_uris: ["http://localhost/callback", "http://127.0.0.1/callback"],
  grant_types: ["authorization_code", "refresh_token"],
  response_types: ["code"],
  application_type: "native",
  token_endpoint_auth_method: "none",
};
const CHATGPT_DOCUMENT = {
  client_id: "https://chatgpt.com/oauth/client.json",
  client_uri: "https://chatgpt.com/",
  redirect_uris: ["https://chatgpt.com/connector_platform_oauth_redirect"],
  client_name: "ChatGPT",
  token_endpoint_auth_method: "private_key_jwt",
  token_endpoint_auth_methods_supported: ["none", "private_key_jwt"],
  grant_types: ["authorization_code", "refresh_token", "urn:ietf:params:oauth:grant-type:jwt-bearer"],
  response_types: ["code"],
  jwks_uri: "https://chatgpt.com/oauth/jwks.json",
};

const validDocument = (overrides = {}) => ({
  client_id: CLIENT_ID,
  client_name: "Example App",
  redirect_uris: ["https://app.example.test/callback"],
  token_endpoint_auth_method: "none",
  ...overrides,
});

// Stands in for the host that publishes a client's document.
async function withDocumentHost(handler, fn) {
  const paths = [];
  const server = http.createServer((req, res) => {
    paths.push(req.url);
    handler(req, res);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const seen = { paths, pinned: [] };
  // The real transport is https to the checked address. Here the same request
  // goes to the local host instead, after recording where it was pinned.
  const request = (options, onResponse) => {
    options.lookup("ignored.test", {}, (_error, address) => seen.pinned.push(address));
    return http.request({ ...options, protocol: "http:", hostname: "127.0.0.1", port, lookup: undefined }, onResponse);
  };
  try {
    return await fn({ request, seen, lookup: async () => [PUBLIC_ADDRESS] });
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
}

const sendJson = (res, body, headers = {}) => {
  res.writeHead(200, { "Content-Type": "application/json", ...headers });
  res.end(typeof body === "string" ? body : JSON.stringify(body));
};

test("only public addresses count as public", () => {
  for (const address of ["93.184.216.34", "2606:4700:4700::1111"]) {
    assert.equal(isPublicAddress(address), true, address);
  }
  for (const address of [
    "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
    "::1", "::", "fd12:3456::1", "fe80::1", "::ffff:10.0.0.1", "::ffff:93.184.216.34", "not-an-address",
  ]) {
    assert.equal(isPublicAddress(address), false, address);
  }
});

test("a client id URL must be https, canonical, and name a document", () => {
  for (const id of [
    CLAUDE_CODE_DOCUMENT.client_id,
    CHATGPT_DOCUMENT.client_id,
    "https://app.example.test:8443/oauth/client.json",
  ]) {
    assert.equal(parseClientIdUrl(id)?.href, id, id);
  }
  for (const id of [
    "http://app.example.test/client.json",
    "https://app.example.test",
    "https://app.example.test/",
    "https://user:pw@app.example.test/client.json", // pragma: allowlist secret
    "https://app.example.test/client.json#frag",
    "https://app.example.test/a/../client.json",
    "https://app.example.test/./client.json",
    "https://APP.example.test/client.json",
    "amci_not-a-url",
    undefined,
  ]) {
    assert.equal(parseClientIdUrl(id), null, String(id));
  }
});

test("a host that resolves to a private address is never contacted", async () => {
  for (const addresses of [
    [{ address: "10.0.0.5", family: 4 }],
    [{ address: "fd12:3456::5", family: 6 }],
    [PUBLIC_ADDRESS, { address: "169.254.169.254", family: 4 }],
    [],
  ]) {
    let requests = 0;
    await assert.rejects(
      fetchClientDocument(CLIENT_ID, {
        lookup: async () => addresses,
        request: () => { requests += 1; throw new Error("must not be called"); },
      }),
      (error) => error.transient === false,
    );
    assert.equal(requests, 0);
  }
});

test("the document is read from the address that was checked", async () => {
  await withDocumentHost(
    (req, res) => sendJson(res, validDocument(), { "Cache-Control": "public, max-age=600" }),
    async ({ request, seen, lookup }) => {
      const result = await fetchClientDocument(CLIENT_ID, { lookup, request });
      assert.deepEqual(JSON.parse(result.body), validDocument());
      assert.equal(result.maxAge, 600);
      assert.deepEqual(seen.pinned, [PUBLIC_ADDRESS.address]);
      assert.deepEqual(seen.paths, ["/oauth/client.json"]);
    },
  );
});

test("the connection is offered every checked address, and IPv4 when it must pick one", async () => {
  const v6 = { address: "2606:4700:4700::1111", family: 6 };
  await withDocumentHost((req, res) => sendJson(res, validDocument()), async ({ request, seen }) => {
    let offered;
    await fetchClientDocument(CLIENT_ID, {
      lookup: async () => [v6, PUBLIC_ADDRESS],
      request: (options, onResponse) => {
        options.lookup("ignored.test", { all: true }, (_error, all) => { offered = all; });
        return request(options, onResponse);
      },
    });
    assert.deepEqual(offered, [v6, PUBLIC_ADDRESS], "a host with no IPv6 route can still fall back");
    assert.deepEqual(seen.pinned, [PUBLIC_ADDRESS.address]);
  });
});

test("slow name resolution counts against the time limit", async () => {
  let requests = 0;
  let slowLookup;
  const started = Date.now();
  try {
    await assert.rejects(
      fetchClientDocument(CLIENT_ID, {
        // The slow lookup holds the process open, as a listening server does. The
        // limit's own timer never does, so on Node 22 and older nothing else would.
        lookup: () => new Promise((resolve) => {
          slowLookup = setTimeout(() => resolve([PUBLIC_ADDRESS]), 2_000);
        }),
        request: () => { requests += 1; throw new Error("must not be called"); },
        timeoutMs: 100,
      }),
      (error) => error.transient === true,
    );
  } finally {
    clearTimeout(slowLookup);
  }
  assert.ok(Date.now() - started < 1_000, "gave up at the limit, not when the lookup came back");
  assert.equal(requests, 0);
});

test("a document host that cannot be used is refused", async () => {
  const cases = [
    // Even a redirect that carries a usable document in its own body.
    ["a redirect", (req, res) => {
      res.writeHead(302, { Location: "/elsewhere.json", "Content-Type": "application/json" });
      res.end(JSON.stringify(validDocument()));
    }, false],
    ["a missing document", (req, res) => { res.writeHead(404); res.end(); }, false],
    ["a server error", (req, res) => { res.writeHead(503); res.end(); }, true],
    ["a page that is not JSON", (req, res) => { res.writeHead(200, { "Content-Type": "text/html" }); res.end("<p>hi</p>"); }, false],
    ["an oversized document", (req, res) => sendJson(res, JSON.stringify({ pad: "x".repeat(40_000) })), false],
    ["a host that never answers", () => {}, true],
  ];
  for (const [name, handler, transient] of cases) {
    await withDocumentHost(handler, async ({ request, seen, lookup }) => {
      await assert.rejects(
        fetchClientDocument(CLIENT_ID, { lookup, request, timeoutMs: 150 }),
        (error) => error.transient === transient,
        name,
      );
      assert.deepEqual(seen.paths, ["/oauth/client.json"], `${name}: nothing else is fetched`);
    });
  }
});

function resolverFor(documents, calls = []) {
  return createClientMetadataResolver({
    fetchDocument: async (url) => {
      calls.push(url);
      const entry = documents[url];
      if (entry instanceof Error) throw entry;
      return { body: JSON.stringify(entry.body ?? entry), maxAge: entry.maxAge ?? null };
    },
    validateRedirectUris: (uris) => {
      if (!Array.isArray(uris) || uris.length === 0) throw new Error("redirect_uris are required");
      return uris;
    },
  });
}

test("the documents Claude Code and ChatGPT publish are accepted", async () => {
  const resolve = resolverFor({
    [CLAUDE_CODE_DOCUMENT.client_id]: CLAUDE_CODE_DOCUMENT,
    [CHATGPT_DOCUMENT.client_id]: CHATGPT_DOCUMENT,
  });
  assert.deepEqual(await resolve(CLAUDE_CODE_DOCUMENT.client_id), {
    client_id: CLAUDE_CODE_DOCUMENT.client_id,
    client_name: "Claude Code",
    redirect_uris: CLAUDE_CODE_DOCUMENT.redirect_uris,
  });
  assert.equal((await resolve(CHATGPT_DOCUMENT.client_id)).client_name, "ChatGPT");
});

test("a document that breaks the rules is refused", async () => {
  const cases = {
    "names another client": validDocument({ client_id: "https://other.example.test/client.json" }),
    "carries a client secret": validDocument({ client_secret: "shh" }), // pragma: allowlist secret
    "asks for shared-secret authentication": validDocument({ token_endpoint_auth_method: "client_secret_post" }),
    "lists a shared-secret method": validDocument({ token_endpoint_auth_methods_supported: ["none", "client_secret_basic"] }),
    "cannot act as a public client": validDocument({ token_endpoint_auth_method: "private_key_jwt" }),
    "has no name": validDocument({ client_name: "  " }),
    "has no redirect URIs": validDocument({ redirect_uris: [] }),
    "is not an object": ["not", "a", "document"],
  };
  for (const [name, document] of Object.entries(cases)) {
    const resolve = resolverFor({ [CLIENT_ID]: { body: document } });
    await assert.rejects(resolve(CLIENT_ID), (error) => error.transient === false, name);
  }
  const notJson = createClientMetadataResolver({
    fetchDocument: async () => ({ body: "{not json", maxAge: null }),
    validateRedirectUris: (uris) => uris,
  });
  await assert.rejects(notJson(CLIENT_ID), (error) => error.transient === false);
});

test("a valid document is kept for as long as its host allows, and no longer", async (t) => {
  t.mock.timers.enable({ apis: ["Date"] });
  const calls = [];
  const resolve = resolverFor({ [CLIENT_ID]: { body: validDocument(), maxAge: 600 } }, calls);

  await resolve(CLIENT_ID);
  t.mock.timers.tick(599_000);
  await resolve(CLIENT_ID);
  assert.equal(calls.length, 1, "served from cache inside max-age");

  t.mock.timers.tick(2_000);
  await resolve(CLIENT_ID);
  assert.equal(calls.length, 2, "fetched again once max-age has passed");
});

test("documents marked uncacheable and failed fetches are not kept", async () => {
  const calls = [];
  const uncacheable = resolverFor({ [CLIENT_ID]: { body: validDocument(), maxAge: 0 } }, calls);
  await uncacheable(CLIENT_ID);
  await uncacheable(CLIENT_ID);
  assert.equal(calls.length, 2);

  const documents = { [CLIENT_ID]: Object.assign(new Error("down"), { transient: true }) };
  const failing = resolverFor(documents);
  await assert.rejects(failing(CLIENT_ID));
  documents[CLIENT_ID] = validDocument();
  assert.equal((await failing(CLIENT_ID)).client_name, "Example App", "a failure is not remembered");
});
