/** A tool error names the HTTP request that caused it, on both transports. */
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import { startFakeBridge } from '../parity/fake-bridge.js';

let bridge;
before(async () => {
  bridge = await startFakeBridge();
});
after(() => bridge.close());

// An unknown tool fails inside the bridge, so no upstream is needed.
const failingCall = (client) => client.callTool({ name: 'no_such_tool', arguments: {} });

function idIn(result) {
  assert.equal(result.isError, true);
  return result.content[0].text.match(/\(request_id: ([^)]+)\)$/)?.[1];
}

test('an error on /mcp names the X-Request-Id of its own response', async () => {
  const { client, postedIds } = await bridge.connect('/mcp');
  const result = await failingCall(client);
  assert.ok(idIn(result));
  assert.equal(idIn(result), (await postedIds()).at(-1));
});

test('two messages on one SSE session get their own ids', async () => {
  const { client, postedIds } = await bridge.connect('/mcp/sse');
  const first = await failingCall(client);
  const second = await failingCall(client);
  assert.notEqual(idIn(first), idIn(second));
  assert.deepEqual([idIn(first), idIn(second)], (await postedIds()).slice(-2));
});
