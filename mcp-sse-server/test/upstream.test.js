/** BridgeAutoMemClient: the package client with the bridge's HTTP policy and logs. */
import test, { afterEach, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { BridgeAutoMemClient, readIntEnv } from '../upstream.js';
import { UUID_A, UUID_B, UUID_MISSING } from '../parity/fake-automem.js';

const ENDPOINT = 'http://upstream.unit.test';
const TIMED_OUT = 'AutoMem request timed out. The service may be slow or restarting.';

const originalFetch = globalThis.fetch;
const originalConsoleError = console.error;
let fetches;
let sent;
let logs;
let consoleErrors;

beforeEach(() => {
  fetches = 0;
  sent = [];
  logs = [];
  consoleErrors = [];
  console.error = (...args) => consoleErrors.push(args);
});
afterEach(() => {
  globalThis.fetch = originalFetch;
  console.error = originalConsoleError;
});

const json = (status, body) => () =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const raw = (status, text, type = 'application/json') => () =>
  new Response(text, { status, headers: { 'content-type': type } });
const aborted = () => new DOMException('This operation was aborted', 'AbortError');
// Like the real fetch, both stalls end only when the caller's signal aborts.
const stalledFetch = (init) =>
  new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(aborted())));
const stalledBody = (init) =>
  new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"results":'));
        init.signal.addEventListener('abort', () => controller.error(aborted()));
      },
    }),
    { status: 200, headers: { 'content-type': 'application/json' } }
  );
const droppedBody = () =>
  new Response(
    new ReadableStream({
      start(controller) {
        controller.error(new TypeError('terminated'));
      },
    }),
    { status: 200, headers: { 'content-type': 'application/json' } }
  );
const networkError = () => {
  throw new TypeError('fetch failed');
};
/** A failed fetch whose cause carries these codes: one per address it tried. */
const fetchFailed = (...codes) => {
  const causes = codes.map((code) => Object.assign(new Error(code), { code }));
  const cause =
    causes.length > 1 ? Object.assign(new AggregateError(causes), { code: codes[0] }) : causes[0];
  return () => {
    throw new TypeError('fetch failed', { cause });
  };
};
const UNCONFIRMED = (detail) =>
  `AutoMem did not confirm the write (${detail}). It may have been saved: check before you send it again.`;

/** Answers each request with the next responder; the last one repeats. */
function answer(...responders) {
  globalThis.fetch = async (url, init) => {
    const responder = responders[Math.min(fetches, responders.length - 1)];
    fetches += 1;
    sent.push({ url: String(url), init });
    return responder(init);
  };
}

const makeClient = (options = {}) =>
  new BridgeAutoMemClient({
    endpoint: ENDPOINT,
    timeoutMs: 1000,
    maxRetries: 2,
    log: (level, msg, extra) => logs.push({ level, msg, extra }),
    requestId: () => 'req-1',
    ...options,
  });

test('sends the caller key and JSON body, and no key when there is none', async () => {
  answer(json(201, { memory_id: UUID_A }));
  await makeClient({ apiKey: 'k' }).storeMemory({ content: 'x' });
  await makeClient().storeMemory({ content: 'x' });
  assert.equal(sent[0].url, `${ENDPOINT}/memory`);
  assert.equal(sent[0].init.method, 'POST');
  assert.equal(JSON.parse(sent[0].init.body).content, 'x');
  assert.equal(sent[0].init.headers.Authorization, 'Bearer k');
  assert.equal(sent[1].init.headers.Authorization, undefined);
});

test('retries 408, 429, 502, 503 and 504, then succeeds', async () => {
  await Promise.all(
    // One stub per status, told apart by endpoint, so the back-offs overlap.
    [408, 429, 502, 503, 504].map(async (status) => {
      const endpoint = `http://s${status}.unit.test`;
      let calls = 0;
      const previous = globalThis.fetch;
      globalThis.fetch = async (url, init) => {
        if (!String(url).startsWith(endpoint)) return previous(url, init);
        calls += 1;
        return calls === 1 ? json(status, {})() : json(200, { results: [] })();
      };
      await makeClient({ endpoint }).recallMemory({ query: 'x' });
      assert.equal(calls, 2, `HTTP ${status}`);
    })
  );
  assert.equal(logs.filter((l) => l.msg === 'upstream_request_recovered').length, 5);
});

test('does not retry a 500', async () => {
  answer(json(500, { message: 'boom' }));
  await assert.rejects(
    makeClient().storeMemory({ content: 'x' }),
    (e) => e.status === 500 && e.message === 'boom'
  );
  assert.equal(fetches, 1);
});

test('a down service is named as such after the retry budget', async () => {
  answer(json(503, {}));
  await assert.rejects(makeClient().recallMemory({ query: 'x' }), {
    message: 'AutoMem service is temporarily unavailable (HTTP 503). Please retry.',
    status: 503,
  });
  assert.equal(fetches, 3);
});

test('a gateway HTML page is retried by status and never quoted', async () => {
  answer(raw(502, '<html>bad gateway</html>', 'text/html'));
  await assert.rejects(makeClient({ maxRetries: 1 }).recallMemory({ query: 'x' }), {
    message: 'AutoMem service is temporarily unavailable (HTTP 502). Please retry.',
    status: 502,
  });
  assert.equal(fetches, 2);
  assert.doesNotMatch(JSON.stringify(logs), /bad gateway/);
});

test('a network error is retried, then reported', async () => {
  answer(networkError);
  await assert.rejects(makeClient({ maxRetries: 1 }).recallMemory({ query: 'x' }), /fetch failed/);
  assert.equal(fetches, 2);
  assert.deepEqual(
    logs.filter((l) => l.level !== 'info').map((l) => l.msg),
    ['upstream_fetch_retry', 'upstream_fetch_failed']
  );
});

test('a timeout is readable, including one while the body is read', async () => {
  for (const stall of [stalledFetch, stalledBody]) {
    answer(stall);
    await assert.rejects(makeClient({ timeoutMs: 20, maxRetries: 0 }).recallMemory({ query: 'x' }), {
      message: TIMED_OUT,
    });
  }
  assert.equal(fetches, 2);
});

test('a timeout is retried for GET, PATCH and DELETE', async () => {
  for (const [body, call] of [
    [{ results: [] }, (c) => c.recallMemory({ query: 'x' })],
    [{ memory_id: UUID_A }, (c) => c.updateMemory({ memory_id: UUID_A, content: 'y' })],
    [{ memory_id: UUID_A }, (c) => c.deleteMemory({ memory_id: UUID_A })],
  ]) {
    fetches = 0;
    answer(stalledFetch, json(200, body));
    await call(makeClient({ timeoutMs: 20 }));
    assert.equal(fetches, 2);
  }
});

const UNCONFIRMED_DELETE = (detail) =>
  `AutoMem did not confirm the delete (${detail}). ` +
  'Memories may already be gone: check what is left before you send it again.';

test('a bulk delete is never repeated, because a second one would count 0', async () => {
  for (const [lost, message] of [
    [stalledFetch, UNCONFIRMED_DELETE('request timed out after 20ms')],
    [networkError, UNCONFIRMED_DELETE('fetch failed')],
    [json(504, {}), UNCONFIRMED_DELETE('HTTP 504')],
    [raw(200, '{"deleted_count": '), UNCONFIRMED_DELETE('Invalid JSON response (200)')],
  ]) {
    fetches = 0;
    answer(lost, json(200, { deleted_count: 0 }));
    await assert.rejects(makeClient({ timeoutMs: 20 }).deleteMemory({ tags: ['a'] }), { message });
    assert.equal(fetches, 1);
  }
});

test('a bulk delete the API turned away may be sent again, and says so', async () => {
  // A 429 comes before the API deletes anything, and a refused connection never reached it.
  for (const [turnedAway, message] of [
    [json(429, {}), 'AutoMem service is temporarily unavailable (HTTP 429). Please retry.'],
    [fetchFailed('ECONNREFUSED'), 'fetch failed: fetch failed'],
  ]) {
    fetches = 0;
    answer(turnedAway, json(200, { deleted_count: 0 }));
    await assert.rejects(makeClient().deleteMemory({ tags: ['a'] }), { message });
    assert.equal(fetches, 1);
  }
});

test('a delete by id still reads as a plain failure, because repeating it is harmless', async () => {
  answer(json(504, {}));
  await assert.rejects(makeClient({ maxRetries: 0 }).deleteMemory({ memory_id: UUID_A }), {
    message: 'AutoMem service is temporarily unavailable (HTTP 504). Please retry.',
  });
});

test('a 200 that is not JSON is an error, not an empty recall', async () => {
  // JSON that is not an object has no `results` either.
  for (const text of ['<html></html>', '{"results": [', '', '[]', '"ok"', 'null']) {
    answer(raw(200, text));
    await assert.rejects(
      makeClient({ maxRetries: 0 }).recallMemory({ query: 'x' }),
      { message: 'Invalid JSON response (200)' },
      text
    );
  }
});

test('an unreadable success is retried for a read', async () => {
  answer(droppedBody, json(200, { results: [] }));
  assert.deepEqual((await makeClient().recallMemory({ query: 'x' })).results, []);
  assert.equal(fetches, 2);
});

test('a write is never replayed after an unreadable success', async () => {
  for (const [unreadable, status] of [
    [raw(201, '{"memory_id": "'), 201],
    [droppedBody, 200],
  ]) {
    const invalid = `Invalid JSON response (${status})`;
    for (const [call, message] of [
      // A second store or batch would add copies, so the caller is told to check first.
      [(c) => c.storeMemory({ content: 'x' }), UNCONFIRMED(invalid)],
      [(c) => c.storeMemory({ memories: [{ content: 'x' }] }), UNCONFIRMED(invalid)],
      [(c) => c.updateMemory({ memory_id: UUID_A, content: 'y' }), invalid],
      [(c) => c.deleteMemory({ memory_id: UUID_A }), invalid],
    ]) {
      fetches = 0;
      answer(unreadable);
      await assert.rejects(call(makeClient()), { message, status });
      assert.equal(fetches, 1);
    }
  }
  assert.equal(logs.at(-1).extra.message, 'Invalid JSON response (200)');
});

test('a POST is never replayed after a timeout, and says it may have been saved', async () => {
  for (const stall of [stalledFetch, stalledBody]) {
    fetches = 0;
    answer(stall);
    await assert.rejects(
      makeClient({ timeoutMs: 20 }).storeMemory({ memories: [{ content: 'x' }] }),
      { message: UNCONFIRMED('request timed out after 20ms') }
    );
    assert.equal(fetches, 1);
  }
});

test('a POST is not replayed after 408, 502, 503 or 504, which may follow a saved write', async () => {
  for (const status of [408, 502, 503, 504]) {
    for (const call of [
      (c) => c.storeMemory({ content: 'x' }),
      (c) => c.storeMemory({ memories: [{ content: 'x' }] }),
      (c) =>
        c.associateMemories({
          memory1_id: UUID_A,
          memory2_id: UUID_B,
          type: 'RELATES_TO',
          strength: 0.5,
        }),
    ]) {
      fetches = 0;
      answer(json(status, {}), json(201, { memory_id: UUID_A }));
      await assert.rejects(call(makeClient()), { message: UNCONFIRMED(`HTTP ${status}`), status });
      assert.equal(fetches, 1, `HTTP ${status}`);
    }
  }
  assert.deepEqual([...new Set(logs.filter((l) => l.level !== 'info').map((l) => l.msg))], [
    'upstream_http_error',
  ]);
});

test('a POST is replayed after a 429, which the API sends before it stores anything', async () => {
  answer(json(429, {}), json(201, { memory_id: UUID_A }));
  assert.equal((await makeClient().storeMemory({ content: 'x' })).memory_id, UUID_A);
  assert.equal(fetches, 2);
});

test('a POST is replayed after a network error only if the connection never opened', async () => {
  for (const neverOpened of [
    fetchFailed('ECONNREFUSED'),
    fetchFailed('ECONNREFUSED', 'ECONNREFUSED'),
    fetchFailed('ENOTFOUND'),
    fetchFailed('UND_ERR_CONNECT_TIMEOUT'),
  ]) {
    fetches = 0;
    answer(neverOpened, json(201, { memory_id: UUID_A }));
    assert.equal((await makeClient().storeMemory({ content: 'x' })).memory_id, UUID_A);
    assert.equal(fetches, 2);
  }
  for (const maybeSent of [
    fetchFailed('ECONNRESET'),
    fetchFailed('UND_ERR_SOCKET'),
    fetchFailed('ECONNREFUSED', 'ECONNRESET'),
    networkError,
  ]) {
    fetches = 0;
    answer(maybeSent, json(201, { memory_id: UUID_A }));
    await assert.rejects(makeClient().storeMemory({ content: 'x' }), {
      message: UNCONFIRMED('fetch failed'),
    });
    assert.equal(fetches, 1);
  }
});

test('a read is still retried after a dropped connection', async () => {
  answer(fetchFailed('ECONNRESET'), json(200, { results: [] }));
  assert.deepEqual((await makeClient().recallMemory({ query: 'x' })).results, []);
  assert.equal(fetches, 2);
});

test("Node's own response time limit counts as a timeout", async () => {
  // Above 300 s, fetch gives up before the bridge's timer: on the headers it
  // throws, on the body it errors the stream.
  const nodeLimit = (message, code) => new TypeError(message, { cause: Object.assign(new Error(code), { code }) });
  const headers = () => {
    throw nodeLimit('fetch failed', 'UND_ERR_HEADERS_TIMEOUT');
  };
  const body = () =>
    new Response(
      new ReadableStream({
        start: (controller) => controller.error(nodeLimit('terminated', 'UND_ERR_BODY_TIMEOUT')),
      }),
      { status: 201 }
    );
  for (const [limit, code] of [
    [headers, 'UND_ERR_HEADERS_TIMEOUT'],
    [body, 'UND_ERR_BODY_TIMEOUT'],
  ]) {
    fetches = 0;
    answer(limit);
    // A store that Node gave up on may have been saved, like any other timeout.
    await assert.rejects(makeClient().storeMemory({ content: 'x' }), {
      message: UNCONFIRMED(`request reached Node's own fetch time limit (${code})`),
    });
    assert.equal(fetches, 1);
    assert.equal(logs.at(-1).msg, 'upstream_timeout');
    assert.doesNotMatch(logs.at(-1).extra.error, /1000ms/);

    fetches = 0;
    answer(limit, json(200, { results: [] }));
    await makeClient().recallMemory({ query: 'x' });
    assert.equal(fetches, 2);
  }
});

/** An API that holds state: the PATCH commits, then `patchAnswer` decides what the caller sees. */
function statefulApi(patchAnswer, { commits = true } = {}) {
  const store = new Map([[UUID_A, { id: UUID_A, content: 'old', metadata: {} }]]);
  globalThis.fetch = async (url, init) => {
    const { pathname } = new URL(url);
    const id = pathname.split('/')[2];
    const body = init.body && JSON.parse(init.body);
    if (init.method === 'GET') return json(200, { memory: store.get(id) })();
    if (init.method === 'POST') {
      store.set(UUID_B, { id: UUID_B, ...body });
      return json(201, { memory_id: UUID_B })();
    }
    if (init.method === 'PATCH') {
      if (commits) Object.assign(store.get(id), body);
      return patchAnswer(init);
    }
    store.delete(id);
    return json(200, { memory_id: id })();
  };
  return store;
}

test('supersede keeps the replacement when the old memory may have been updated', async () => {
  for (const lostAnswer of [raw(200, '{"memory_id": "'), stalledFetch, networkError, json(504, {})]) {
    const store = statefulApi(lostAnswer);
    const client = makeClient({ timeoutMs: 20, maxRetries: 1 });
    await assert.rejects(
      client.storeMemory({ content: 'new', supersedes_memory_id: UUID_A }),
      /the replacement was kept, because the update of the old memory may have been saved/
    );
    assert.equal(store.get(UUID_A).metadata.superseded_by, UUID_B);
    assert.equal(store.get(UUID_B)?.content, 'new');

    // Only that rollback is held back. The caller can still delete the memory.
    await client.deleteMemory({ memory_id: UUID_B });
    assert.equal(store.has(UUID_B), false);
  }
});

test('supersede removes the replacement when the API refused the update', async () => {
  const store = statefulApi(json(400, { message: 'bad patch' }), { commits: false });
  await assert.rejects(
    makeClient().storeMemory({ content: 'new', supersedes_memory_id: UUID_A }),
    /replacement cleanup succeeded\): bad patch/
  );
  assert.deepEqual([...store.keys()], [UUID_A]);
});

test('a 404 keeps its status so ID fetch stays an empty result', async () => {
  answer(json(404, { message: 'Memory not found' }));
  assert.equal((await makeClient().recallMemory({ memory_id: UUID_MISSING })).results.length, 0);
});

test("a 404 that is not the API's own is an error, not a missing memory", async () => {
  for (const [notFound, message] of [
    [raw(404, '<html>not here</html>', 'text/html'), 'HTTP 404'],
    // What a hosting edge answers while the service is down, in the API's shape.
    [json(404, { status: 'error', code: 404, message: 'Application not found' }), 'Application not found'],
  ]) {
    answer(notFound);
    await assert.rejects(makeClient().recallMemory({ memory_id: UUID_A }), { message });
    assert.equal(logs.at(-1).extra.status, 404);
  }
});

test('logs are structured and carry no query text', async () => {
  answer(json(503, {}));
  await assert.rejects(makeClient({ maxRetries: 0 }).recallMemory({ query: 'private words' }));
  // A fetch that cannot parse its URL quotes all of it.
  answer(() => {
    throw new TypeError(`Failed to parse URL from ${sent.at(-1).url}`);
  });
  await assert.rejects(
    makeClient({ maxRetries: 0 }).recallMemory({ query: 'private words' }),
    (e) => !/private/.test(`${e.message} ${e.endpoint}`)
  );

  assert.equal(consoleErrors.length, 0);
  assert.ok(logs.some((l) => l.msg === 'upstream_request' && l.extra.reqId === 'req-1'));
  assert.ok(logs.some((l) => l.msg === 'upstream_http_error' && l.extra.reqId === 'req-1'));
  assert.doesNotMatch(JSON.stringify(logs), /private/);
});

test('timeout and retries default to the environment', async (t) => {
  t.after(() => {
    delete process.env.UPSTREAM_TIMEOUT_MS;
    delete process.env.UPSTREAM_MAX_RETRIES;
  });
  const limits = () => {
    const { timeoutMs, maxRetries } = logs.findLast((l) => l.msg === 'upstream_request').extra;
    return { timeoutMs, maxRetries };
  };
  const client = () => makeClient({ timeoutMs: undefined, maxRetries: undefined });
  answer(json(200, { results: [] }));

  delete process.env.UPSTREAM_TIMEOUT_MS;
  delete process.env.UPSTREAM_MAX_RETRIES;
  await client().recallMemory({ query: 'x' });
  assert.deepEqual(limits(), { timeoutMs: 15000, maxRetries: 2 });

  process.env.UPSTREAM_TIMEOUT_MS = '1234';
  process.env.UPSTREAM_MAX_RETRIES = '0';
  await client().recallMemory({ query: 'x' });
  assert.deepEqual(limits(), { timeoutMs: 1234, maxRetries: 0 });
  assert.equal(readIntEnv('UPSTREAM_TIMEOUT_MS', 1), 1234);
});

test('checkHealth uses the health timeout and never retries', async (t) => {
  const previous = process.env.HEALTH_TIMEOUT_MS;
  t.after(() => {
    if (previous === undefined) delete process.env.HEALTH_TIMEOUT_MS;
    else process.env.HEALTH_TIMEOUT_MS = previous;
  });
  process.env.HEALTH_TIMEOUT_MS = '20';
  answer(stalledFetch);
  const health = await makeClient().checkHealth();
  assert.equal(health.status, 'error');
  assert.equal(health.error, TIMED_OUT);
  assert.equal(fetches, 1);
});
