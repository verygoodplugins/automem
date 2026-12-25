/** The canned AutoMem API answers writes the way automem/api/memory.py does. */
import test, { beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  FAKE_API_URL,
  NEW_ID,
  UUID_A,
  UUID_B,
  UUID_D,
  createFakeAutoMem,
} from '../parity/fake-automem.js';

let fake;
beforeEach(() => {
  fake = createFakeAutoMem();
});

async function send(method, path, body) {
  const res = await fake.handle(`${FAKE_API_URL}${path}`, {
    method,
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  return { status: res.status, body: await res.json() };
}

test('write routes answer like the API and record bodies', async () => {
  const res = await fake.handle(`${FAKE_API_URL}/memory`, {
    method: 'POST',
    body: JSON.stringify({ content: 'x' }),
  });
  assert.equal(res.status, 201);
  assert.equal((await res.json()).memory_id, NEW_ID);
  assert.deepEqual(fake.takeWrites(), [{ method: 'POST', path: '/memory', body: { content: 'x' } }]);
  assert.deepEqual(fake.takeWrites(), []);
  assert.deepEqual(fake.takeRequests(), ['POST /memory']);
});

test('POST /memory/batch returns one id per item', async () => {
  const memories = [{ content: 'one' }, { content: 'two' }, { content: 'three' }];
  assert.deepEqual(await send('POST', '/memory/batch', { memories }), {
    status: 201,
    body: { status: 'success', stored: 3, memory_ids: [NEW_ID, UUID_D, NEW_ID] },
  });
  assert.deepEqual(fake.takeWrites(), [{ method: 'POST', path: '/memory/batch', body: { memories } }]);
});

test('PATCH and DELETE /memory/<id> echo the id and refuse a non-UUID', async () => {
  assert.deepEqual(await send('PATCH', `/memory/${UUID_A}`, { content: 'y' }), {
    status: 200,
    body: { status: 'success', memory_id: UUID_A },
  });
  assert.deepEqual(await send('DELETE', `/memory/${UUID_A}`), {
    status: 200,
    body: { status: 'success', memory_id: UUID_A },
  });
  assert.deepEqual(fake.takeWrites(), [
    { method: 'PATCH', path: `/memory/${UUID_A}`, body: { content: 'y' } },
    { method: 'DELETE', path: `/memory/${UUID_A}`, body: undefined },
  ]);
  assert.equal((await send('PATCH', '/memory/nope', {})).status, 400);
  assert.equal((await send('DELETE', '/memory/nope')).status, 400);
});

test('DELETE /memory/by-tag is a bulk delete, not a delete of the id "by-tag"', async () => {
  assert.deepEqual(await send('DELETE', '/memory/by-tag?tags=stale&tags=old'), {
    status: 200,
    body: { status: 'success', tags: ['stale', 'old'], deleted_count: 2 },
  });
  assert.deepEqual(fake.takeRequests(), ['DELETE /memory/by-tag?tags=stale&tags=old']);
  assert.deepEqual(fake.takeWrites(), [{ method: 'DELETE', path: '/memory/by-tag', body: undefined }]);
});

test('POST /associate answers single and batch bodies', async () => {
  const pair = { memory1_id: UUID_A, memory2_id: UUID_B, type: 'RELATES_TO', strength: 0.5 };
  assert.deepEqual(await send('POST', '/associate', pair), {
    status: 201,
    body: { status: 'success', message: 'Association created successfully' },
  });
  assert.deepEqual(await send('POST', '/associate', { associations: [pair] }), {
    status: 201,
    body: {
      status: 'success',
      summary: '1/1 associations created successfully',
      created_count: 1,
      failed_count: 0,
      succeeded: [
        { index: 0, memory1_id: UUID_A, memory2_id: UUID_B, relation_type: 'RELATES_TO', strength: 0.5 },
      ],
      failed: [],
    },
  });
});

test('failNext applies to one request only', async () => {
  fake.failNext('GET /recall', 503, { message: 'down' });
  assert.equal((await fake.handle(`${FAKE_API_URL}/recall`)).status, 503);
  assert.equal((await fake.handle(`${FAKE_API_URL}/recall`)).status, 200);
});

test('failNext waits for its prefix, and the failed request is still recorded', async () => {
  fake.failNext('PATCH ', 400, { message: 'bad patch' });
  assert.equal((await send('POST', '/memory', { content: 'x' })).status, 201);
  assert.deepEqual(await send('PATCH', `/memory/${UUID_A}`, { content: 'y' }), {
    status: 400,
    body: { message: 'bad patch' },
  });
  assert.equal(fake.takeWrites().length, 2);
  assert.deepEqual(fake.takeRequests(), ['POST /memory', `PATCH /memory/${UUID_A}`]);
});
