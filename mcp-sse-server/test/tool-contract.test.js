/**
 * What a remote client gets from the bridge, end to end and without a live
 * stack: the package's whole surface, the API requests each call makes, and
 * the text of the answers.
 *
 * Every client lists the tools first, so the SDK also validates each
 * structuredContent against the tool's outputSchema.
 */
import test, { after, before, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { AUTOMEM_INSTRUCTIONS, tools } from '@verygoodplugins/mcp-automem/dist/mcp-surface.js';
import { NEW_ID, UUID_A, UUID_B, UUID_C } from '../parity/fake-automem.js';
import { startFakeBridge } from '../parity/fake-bridge.js';

const bridgePkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
const TRANSPORTS = ['/mcp', '/mcp/sse'];

let bridge;
let fake;
const connections = {};

before(async () => {
  bridge = await startFakeBridge();
  fake = bridge.fake;
  for (const path of TRANSPORTS) {
    connections[path] = await bridge.connect(path);
    await connections[path].client.listTools();
  }
});
after(() => bridge.close());
beforeEach(() => {
  fake.takeRequests();
  fake.takeWrites();
});

const call = (name, args, path = '/mcp') =>
  connections[path].client.callTool({ name, arguments: args });
const textOf = (result) => result.content.map((block) => block.text).join('\n');

for (const path of TRANSPORTS) {
  test(`a full grant gets the package surface, whole (${path})`, async () => {
    const { client } = connections[path];
    assert.deepEqual((await client.listTools()).tools, JSON.parse(JSON.stringify(tools)));
    assert.equal(client.getInstructions(), AUTOMEM_INSTRUCTIONS);
    assert.deepEqual(client.getServerVersion(), { name: 'automem-mcp-sse', version: bridgePkg.version });
  });

  test(`store with supersedes_memory_id (${path})`, async () => {
    const result = await call(
      'store_memory',
      { content: 'new', supersedes_memory_id: UUID_A, supersede_reason: 'moved' },
      path
    );
    assert.deepEqual(fake.takeRequests(), [
      `GET /memory/${UUID_A}`,
      'POST /memory',
      `PATCH /memory/${UUID_A}`,
      'POST /associate',
    ]);
    const [stored, patched, linked] = fake.takeWrites();
    assert.equal(stored.body.content, 'new');
    assert.match(patched.body.t_invalid, /^\d{4}-\d\d-\d\dT/);
    assert.equal(patched.body.metadata.superseded_by, NEW_ID);
    assert.equal(patched.body.metadata.supersede_reason, 'moved');
    assert.deepEqual(linked.body, {
      memory1_id: UUID_A,
      memory2_id: NEW_ID,
      type: 'INVALIDATED_BY',
      strength: 0.9,
    });
    assert.equal(result.structuredContent.superseded_memory_id, UUID_A);
  });

  test(`a call with no arguments is treated as empty (${path})`, async () => {
    // The client sends `params: { name }`, with no `arguments` key.
    const { client } = connections[path];
    const recalled = await client.callTool({ name: 'recall_memory' });
    assert.notEqual(recalled.isError, true, textOf(recalled));
    assert.deepEqual(fake.takeRequests(), ['GET /recall']);

    const stored = await client.callTool({ name: 'store_memory' });
    assert.equal(stored.isError, true);
    assert.match(textOf(stored), /^Error: store_memory: `content` is required/);
    assert.deepEqual(fake.takeRequests(), []);
  });
}

test('a JSON-RPC batch gets the same default arguments', async () => {
  const message = (id) => ({ jsonrpc: '2.0', id, method: 'tools/call', params: { name: 'store_memory' } });
  const answers = await bridge.post('/mcp', [message(1), message(2)]);
  assert.equal(answers.length, 2);
  for (const { result } of answers) {
    assert.match(textOf(result), /^Error: store_memory: `content` is required/);
  }
});

test('batch store', async () => {
  const memories = [{ content: 'one', tags: ['a'] }, { content: 'two' }];
  const result = await call('store_memory', { memories });
  assert.deepEqual(fake.takeWrites(), [{ method: 'POST', path: '/memory/batch', body: { memories } }]);
  assert.equal(result.structuredContent.stored, 2);
  assert.equal(result.structuredContent.memory_ids.length, 2);
});

test('bulk delete by tag', async () => {
  const result = await call('delete_memory', { tags: ['stale', 'old'] });
  assert.deepEqual(fake.takeRequests(), ['DELETE /memory/by-tag?tags=stale&tags=old']);
  assert.match(textOf(result), /removed 2 memories/);
  assert.equal(result.structuredContent.deleted_count, 2);
});

test('associate with a relation property', async () => {
  const association = {
    memory1_id: UUID_A,
    memory2_id: UUID_B,
    type: 'PREFERS_OVER',
    strength: 0.8,
    reason: 'faster',
  };
  await call('associate_memories', association);
  assert.deepEqual(fake.takeWrites(), [{ method: 'POST', path: '/associate', body: association }]);
});

test('batch associate', async () => {
  const associations = [UUID_B, UUID_C].map((id) => ({
    memory1_id: UUID_A,
    memory2_id: id,
    type: 'RELATES_TO',
    strength: 0.8,
  }));
  const result = await call('associate_memories', { associations });
  assert.deepEqual(fake.takeWrites(), [{ method: 'POST', path: '/associate', body: { associations } }]);
  assert.equal(result.structuredContent.created_count, 2);
});

// The old bridge sent such a batch on and the API created the valid items. The
// package checks every item first, so the caller learns which one to fix and
// can send the same batch again without making duplicates.
test('a batch with an item the package refuses sends nothing', async () => {
  const valid = { memory1_id: UUID_A, memory2_id: UUID_B, type: 'RELATES_TO', strength: 0.8 };
  const result = await call('associate_memories', {
    associations: [valid, { ...valid, memory2_id: '' }],
  });
  assert.equal(result.isError, true);
  assert.match(
    textOf(result),
    /^Error: associate_memories: associations\[1\] memory2_id is required \(request_id: /
  );
  assert.deepEqual(fake.takeRequests(), []);
});

test('update with t_valid', async () => {
  await call('update_memory', { memory_id: UUID_A, t_valid: '2026-01-01T00:00:00Z' });
  assert.deepEqual(fake.takeWrites(), [
    { method: 'PATCH', path: `/memory/${UUID_A}`, body: { t_valid: '2026-01-01T00:00:00Z' } },
  ]);
});

test('upstream failing mid-supersede removes the replacement', async () => {
  fake.failNext('PATCH ', 400, { message: 'bad patch' });
  const result = await call('store_memory', { content: 'new', supersedes_memory_id: UUID_A });
  assert.equal(result.isError, true);
  assert.match(textOf(result), /bad patch/);
  assert.equal(fake.takeRequests().at(-1), `DELETE /memory/${NEW_ID}`);
});

// Remote clients may read these. They changed once, when the bridge moved to
// the shared package; a package update that changes them again shows up here.
test('rendered text that replaces the old bridge text', async () => {
  assert.ok(
    textOf(await call('store_memory', { content: 'x' })).startsWith(
      `Memory stored successfully!\n\nMemory ID: ${NEW_ID}`
    )
  );
  assert.equal(
    textOf(await call('update_memory', { memory_id: UUID_A, content: 'y' })),
    `Memory ${UUID_A} updated successfully!`
  );
  assert.equal(
    textOf(await call('delete_memory', { memory_id: UUID_A })),
    `Memory ${UUID_A} deleted successfully!`
  );
  assert.ok(
    textOf(
      await call('associate_memories', {
        memory1_id: UUID_A,
        memory2_id: UUID_B,
        type: 'RELATES_TO',
        strength: 0.5,
      })
    ).startsWith('Association created successfully!')
  );
  const health = textOf(await call('check_database_health', {}));
  assert.match(health, /AutoMem Health Status/);
  assert.match(health, /Status: healthy/);

  const unknown = await call('no_such_tool', {});
  assert.equal(unknown.isError, true);
  const requestId = (await connections['/mcp'].postedIds()).at(-1);
  assert.equal(textOf(unknown), `Error: Unknown tool: no_such_tool (request_id: ${requestId})`);
});
