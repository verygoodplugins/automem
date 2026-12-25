/** Read-only grants: which tools they see and which client methods they reach. */
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { tools } from '@verygoodplugins/mcp-automem/dist/mcp-surface.js';
import { READ_ONLY_REFUSAL, READ_ONLY_TOOLS, guardClient, offeredTools } from '../grants.js';
import { BridgeAutoMemClient } from '../upstream.js';
import { FAKE_API_URL, UUID_A, createFakeAutoMem } from '../parity/fake-automem.js';

const NEW_TOOL = { name: 'merge_memories', annotations: { readOnlyHint: true } };

let logs;
let realCalls;
beforeEach(() => {
  logs = [];
  realCalls = [];
});

const options = (readOnly) => ({
  readOnly,
  log: (level, msg, extra) => logs.push({ level, msg, extra }),
  requestId: () => 'req-1',
});

/** A client that records what reaches it, with one method the bridge has never heard of. */
function stubClient() {
  const record = (name, result) => async () => {
    realCalls.push(name);
    return result;
  };
  return {
    config: { apiKey: 'fake-key' },
    storeMemory: record('storeMemory', {}),
    updateMemory: record('updateMemory', {}),
    deleteMemory: record('deleteMemory', {}),
    associateMemories: record('associateMemories', {}),
    makeRequest: record('makeRequest', {}),
    batchStore: record('batchStore', {}),
    bulkDeleteByTag: record('bulkDeleteByTag', {}),
    mergeMemories: record('mergeMemories', 'merged'),
    recallMemory: record('recallMemory', { results: [] }),
    checkHealth: record('checkHealth', { status: 'healthy' }),
  };
}

test('the read-only set and refusal text are fixed', () => {
  assert.deepEqual([...READ_ONLY_TOOLS], ['recall_memory', 'check_database_health']);
  assert.equal(
    READ_ONLY_REFUSAL,
    'This connection is read-only. Reconnect with read and write access to change memories.'
  );
});

test('a read-only grant sees two tools, and never one added later', () => {
  assert.deepEqual(
    offeredTools([...tools, NEW_TOOL], { readOnly: true }).map((t) => t.name),
    ['recall_memory', 'check_database_health']
  );
  assert.equal(offeredTools(tools, { readOnly: false }), tools);
});

test('a read-only client refuses every method except the two reads', async () => {
  const guarded = guardClient(stubClient(), options(true));
  for (const method of [
    'storeMemory',
    'updateMemory',
    'deleteMemory',
    'associateMemories',
    'makeRequest',
    'batchStore',
    'bulkDeleteByTag',
    'mergeMemories',
    'notOnTheClient',
    'constructor',
  ]) {
    await assert.rejects(async () => guarded[method]({}), { message: READ_ONLY_REFUSAL }, method);
  }
  assert.deepEqual(realCalls, []);

  await guarded.recallMemory({});
  await guarded.checkHealth();
  assert.deepEqual(realCalls, ['recallMemory', 'checkHealth']);
});

test('a full grant can call a method added by a later package, and never sees the config', async () => {
  const full = guardClient(stubClient(), options(false));
  assert.equal(await full.mergeMemories({}), 'merged');
  assert.equal(full.config, undefined);
  assert.equal(guardClient(stubClient(), options(true)).config, undefined);
  assert.deepEqual(Reflect.ownKeys(full), []);
  assert.equal(Object.getPrototypeOf(full), null);
});

test('awaiting a guarded client returns it instead of calling the API', async () => {
  for (const readOnly of [true, false]) {
    const guarded = guardClient(stubClient(), options(readOnly));
    assert.equal(await guarded, guarded);
  }
  assert.deepEqual(realCalls, []);
  assert.deepEqual(logs, []);
});

test('the refusal is logged with the tool name', async () => {
  const guarded = guardClient(stubClient(), options(true));
  await assert.rejects(async () => guarded.storeMemory({ content: 'x' }));
  await assert.rejects(async () => guarded['m'.repeat(100)]());
  assert.equal(logs.length, 2);
  assert.deepEqual(logs[0], {
    level: 'warn',
    msg: 'tool_refused_read_only',
    extra: { reqId: 'req-1', tool: 'store_memory' },
  });
  assert.equal(logs[1].extra.tool, 'm'.repeat(64));
});

test('reads still work through internal calls', async (t) => {
  const fake = createFakeAutoMem();
  t.mock.method(globalThis, 'fetch', (url, init) => fake.handle(String(url), init));
  const { log, requestId } = options(true);
  const real = new BridgeAutoMemClient({ endpoint: FAKE_API_URL, log, requestId });
  const guarded = guardClient(real, options(true));

  assert.equal((await guarded.recallMemory({ memory_id: UUID_A })).results.length, 1);
  assert.ok((await guarded.recallMemory({ tags: ['parity'], exhaustive: true })).results.length > 1);
  assert.equal((await guarded.checkHealth()).status, 'healthy');
});

test('a failing call is logged once and rethrown unchanged', async () => {
  const failure = Object.assign(new Error('boom'), { status: 500, kind: 'http' });
  const client = {
    async storeMemory() {
      throw failure;
    },
  };
  await assert.rejects(
    async () => guardClient(client, options(false)).storeMemory({}),
    (e) => e === failure
  );
  assert.equal(logs.length, 1);
  assert.equal(logs[0].msg, 'tool_request_failed');
  assert.deepEqual(logs[0].extra, {
    reqId: 'req-1',
    tool: 'store_memory',
    error: 'boom',
    status: 500,
    kind: 'http',
  });
});
