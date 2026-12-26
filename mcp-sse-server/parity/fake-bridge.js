/**
 * Boots the bridge in-process against the canned AutoMem API and connects SDK
 * clients to it, over streamable HTTP or the deprecated SSE transport.
 *
 * Lives outside test/ because `node --test` runs every file under test/.
 */
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { SSEClientTransport } from '@modelcontextprotocol/sdk/client/sse.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { createApp } from '../server.js';
import { FAKE_API_URL, createFakeAutoMem } from './fake-automem.js';

const API_TOKEN = 'contract-token';

export async function startFakeBridge() {
  const fake = createFakeAutoMem();
  const logs = [];
  const clients = [];
  const originalFetch = globalThis.fetch;
  const originalConsole = { log: console.log, warn: console.warn, error: console.error };
  const originalUrl = process.env.AUTOMEM_API_URL;

  globalThis.fetch = (url, init) =>
    String(url).startsWith(FAKE_API_URL) ? fake.handle(String(url), init) : originalFetch(url, init);
  // The bridge logs one JSON object per line.
  console.log = console.warn = console.error = (line) => logs.push(JSON.parse(line));
  process.env.AUTOMEM_API_URL = FAKE_API_URL;

  const server = await new Promise((resolve) => {
    const s = createApp().listen(0, '127.0.0.1', () => resolve(s));
  });
  const base = `http://127.0.0.1:${server.address().port}`;

  return {
    fake,
    logs,
    /** Connects a client to '/mcp' or '/mcp/sse'. */
    async connect(path) {
      // One entry per POST, in the order sent. On SSE the answer arrives on the
      // stream, possibly before the POST's own response, so entries are promises.
      const posts = [];
      const options = {
        requestInit: { headers: { Authorization: `Bearer ${API_TOKEN}` } },
        fetch: (url, init) => {
          const response = originalFetch(url, init);
          if (init?.method === 'POST') {
            posts.push(response.then((res) => res.headers.get('x-request-id')));
          }
          return response;
        },
      };
      const Transport = path === '/mcp/sse' ? SSEClientTransport : StreamableHTTPClientTransport;
      const client = new Client({ name: 'fake-bridge', version: '1.0.0' }, {});
      clients.push(client);
      await client.connect(new Transport(new URL(`${base}${path}`), options));
      return {
        client,
        /** The X-Request-Id of every POST so far, in the order sent. */
        postedIds: () => Promise.all(posts),
      };
    },
    /** POSTs a raw JSON-RPC body and returns the parsed answer. */
    async post(path, body) {
      const res = await originalFetch(`${base}${path}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json, text/event-stream',
          Authorization: `Bearer ${API_TOKEN}`,
        },
        body: JSON.stringify(body),
      });
      return res.json();
    },
    async close() {
      for (const client of clients) await client.close().catch(() => {});
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
      globalThis.fetch = originalFetch;
      Object.assign(console, originalConsole);
      if (originalUrl === undefined) delete process.env.AUTOMEM_API_URL;
      else process.env.AUTOMEM_API_URL = originalUrl;
    },
  };
}
