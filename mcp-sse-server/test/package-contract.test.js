/**
 * What the bridge relies on in @verygoodplugins/mcp-automem.
 *
 * The bridge serves the package's tools and subclasses its client, including a
 * method TypeScript marks private. A failure here after a package bump is a
 * decision to review, not a number to update.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { AutoMemClient } from '@verygoodplugins/mcp-automem/dist/automem-client.js';
import { createAutoMemMcpServer, tools } from '@verygoodplugins/mcp-automem/dist/mcp-surface.js';
import { UUID_A, UUID_B } from '../parity/fake-automem.js';

const bridgePkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));

const EXPECTED_TOOLS = [
  'store_memory',
  'recall_memory',
  'associate_memories',
  'update_memory',
  'delete_memory',
  'check_database_health',
];

test('the package is a runtime dependency on the 0.19 line', () => {
  assert.equal(bridgePkg.dependencies['@verygoodplugins/mcp-automem'], '^0.19.3');
  assert.equal(bridgePkg.devDependencies?.['@verygoodplugins/mcp-automem'], undefined);
});

test('the package offers exactly the six tools this bridge was reviewed with', () => {
  assert.deepEqual(tools.map((t) => t.name), EXPECTED_TOOLS);
});

test('store_memory advertises supersede', () => {
  assert.ok(tools.find((t) => t.name === 'store_memory').inputSchema.properties.supersedes_memory_id);
});

test('importing the package has no side effects', () => {
  const script = `
    const events = ['SIGINT', 'SIGTERM', 'uncaughtException'];
    const count = () => events.reduce((sum, event) => sum + process.listenerCount(event), 0);
    const listenersBefore = count();
    const envBefore = JSON.stringify(process.env);
    await import('@verygoodplugins/mcp-automem/dist/automem-client.js');
    await import('@verygoodplugins/mcp-automem/dist/mcp-surface.js');
    console.log(JSON.stringify({
      listeners: count() - listenersBefore,
      envChanged: JSON.stringify(process.env) !== envBefore,
    }));
  `;
  // Parsing the whole of stdout also proves that the imports print nothing.
  const stdout = execFileSync(process.execPath, ['--input-type=module', '-e', script], {
    cwd: fileURLToPath(new URL('..', import.meta.url)),
    encoding: 'utf8',
  });
  assert.deepEqual(JSON.parse(stdout), { listeners: 0, envChanged: false });
});

test('all client traffic goes through makeRequest', async (t) => {
  const recorded = [];
  class RecordingClient extends AutoMemClient {
    async makeRequest(method, path) {
      recorded.push(`${method} ${path}`);
      if (path === 'health') return { status: 'healthy' };
      if (method === 'GET' && path === `memory/${UUID_A}`) return { memory: { id: UUID_A, content: 'old' } };
      if (method === 'POST' && path === 'memory') return { memory_id: UUID_B };
      return {};
    }
  }
  let fetchCalls = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    fetchCalls += 1;
    throw new Error('the client must not call fetch itself');
  });

  const client = new RecordingClient({ endpoint: 'http://automem.contract.test' });
  await client.storeMemory({ content: 'x' });
  await client.storeMemory({ content: 'x', supersedes_memory_id: UUID_A });
  await client.storeMemory({ memories: [{ content: 'x' }] });
  await client.recallMemory({ query: 'x' });
  await client.recallMemory({ memory_id: UUID_A });
  await client.recallMemory({ tags: ['x'], exhaustive: true });
  await client.associateMemories({ memory1_id: UUID_A, memory2_id: UUID_B, type: 'RELATES_TO', strength: 0.5 });
  await client.updateMemory({ memory_id: UUID_A, content: 'y' });
  await client.deleteMemory({ memory_id: UUID_A });
  await client.deleteMemory({ tags: ['x'] });
  assert.equal((await client.checkHealth()).status, 'healthy');

  assert.equal(fetchCalls, 0);
  // Supersede alone is 4. A bump that changes this needs review.
  assert.equal(recorded.length, 14, recorded.join('\n'));
});

test('tools/list can be replaced on the returned server', async () => {
  const server = createAutoMemMcpServer({ client: {}, name: 'contract', version: '0.0.0' });
  server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: tools.filter((t) => t.name === 'recall_memory'),
  }));
  const client = new Client({ name: 'contract-client', version: '0.0.0' });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await server.connect(serverTransport);
  await client.connect(clientTransport);
  try {
    const listed = await client.listTools();
    assert.deepEqual(listed.tools.map((t) => t.name), ['recall_memory']);
  } finally {
    await client.close();
    await server.close();
  }
});

test('server.js exports only the app and the server builder', async () => {
  assert.deepEqual(Object.keys(await import('../server.js')).sort(), ['buildMcpServer', 'createApp']);
});

test('the image contains every local module the server imports', () => {
  const read = (file) => readFileSync(new URL(`../${file}`, import.meta.url), 'utf8');
  // The Dockerfile copies files by name, so a missing one only fails at start.
  const copyLine = read('Dockerfile').match(/^COPY .*\bserver\.js\b.*$/m)?.[0] ?? '';
  const copied = new Set(copyLine.split(/\s+/));

  const imported = new Set(['server.js']);
  for (const file of imported) {
    for (const [, name] of read(file).matchAll(/(?:\bfrom|\bimport\(?)\s*['"]\.\/([^'"]+)['"]/g)) {
      imported.add(name); // A Set visits what is added while it is iterated.
    }
  }
  assert.ok(imported.size > 1, 'no local imports found: the pattern above no longer matches');
  assert.deepEqual([...imported].filter((file) => !copied.has(file)), []);
});
