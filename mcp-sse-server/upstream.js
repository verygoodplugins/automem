// The AutoMem API client the bridge uses: the published package's client with a
// hosted service's HTTP policy. The package words its errors and logs for a
// local process: it logs full URLs, recall query included, and retries a plain
// 500 on a write. Every request it makes goes through `makeRequest`, so that is
// the method to override (pinned by test/package-contract.test.js). `storeMemory`
// is wrapped too, so that a failed supersede cannot lose both memories.

import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import { AutoMemClient } from '@verygoodplugins/mcp-automem/dist/automem-client.js';

const DEFAULT_UPSTREAM_TIMEOUT_MS = 15000;
const DEFAULT_UPSTREAM_MAX_RETRIES = 2;
const DEFAULT_HEALTH_TIMEOUT_MS = 5000;
const TRANSIENT_STATUS_CODES = new Set([408, 429, 502, 503, 504]);
// Node's fetch has its own 300 s limits, which end a request before a longer timeoutMs does.
const NODE_TIMEOUT_CODES = new Set(['UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_BODY_TIMEOUT']);
// A failed fetch with one of these never opened a connection, so nothing was sent.
const NEVER_SENT_CODES = new Set([
  'ECONNREFUSED',
  'ENOTFOUND',
  'EAI_AGAIN',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'UND_ERR_CONNECT_TIMEOUT',
]);
// The API's answer for an id it does not have (`get` in automem/api/memory.py).
const MEMORY_NOT_FOUND = 'Memory not found';

// What each kind of failure is logged as: [when it will be retried, when it is final].
const FAILURE_LOGS = {
  http: ['upstream_http_error', 'upstream_http_error'],
  timeout: ['upstream_timeout_retry', 'upstream_timeout'],
  network: ['upstream_fetch_retry', 'upstream_fetch_failed'],
  invalid: ['upstream_invalid_response', 'upstream_invalid_response'],
};

export function readIntEnv(name, fallback) {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function sanitizeUrlForLog(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    return `${parsed.origin}${parsed.pathname}`;
  } catch {
    return rawUrl.split('?')[0];
  }
}

function summarizeUpstreamErrorBody(status, data) {
  const message = data?.message || data?.detail || data?.error;
  return message ? String(message) : `HTTP ${status}`;
}

/** Whether a failed fetch stopped before any request left, on every address it tried. */
function neverSent(error) {
  const cause = error?.cause;
  const causes = Array.isArray(cause?.errors) && cause.errors.length ? cause.errors : [cause];
  return causes.every((each) => NEVER_SENT_CODES.has(each?.code));
}

// The API makes a new id for each stored item, and a bulk delete removes whatever
// matches when it arrives. Neither is sent again once it may have reached the API:
// the caller is told to check instead.
function unconfirmed(method, detail) {
  return method === 'DELETE'
    ? `AutoMem did not confirm the delete (${detail}). ` +
        'Memories may already be gone: check what is left before you send it again.'
    : `AutoMem did not confirm the write (${detail}). ` +
        'It may have been saved: check before you send it again.';
}

/** The body as a JSON object, or undefined. The API never answers with anything else. */
function parseJsonObject(text) {
  try {
    const data = JSON.parse(text);
    return data && typeof data === 'object' && !Array.isArray(data) ? data : undefined;
  } catch {
    return undefined;
  }
}

/**
 * `message` is the text the tool result shows; `detail` is what the log records.
 * `status` is set for every HTTP answer, because the package reads it. The one
 * exception is a 404 that is not about a memory: see makeRequest.
 */
class UpstreamRequestError extends Error {
  constructor(message, { status, requestId, kind, retryable, endpoint, detail, cause }) {
    super(message, { cause });
    this.name = 'UpstreamRequestError';
    this.status = status;
    this.requestId = requestId;
    this.kind = kind;
    this.retryable = retryable;
    this.endpoint = endpoint;
    this.detail = detail ?? message;
  }
}

/**
 * One attempt: the parsed body, or an UpstreamRequestError that says whether to retry.
 * `once` marks a request that must not be sent twice if the first may have arrived.
 */
async function fetchOnce(url, { method, headers, body, timeoutMs, requestId, logUrl, once }) {
  const fail = (message, extra) =>
    new UpstreamRequestError(message, { requestId, endpoint: logUrl, ...extra });
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let res;
  let text;
  try {
    res = await fetch(url, { method, headers, body, signal: controller.signal });
    text = await res.text();
  } catch (error) {
    const nodeTimeout = NODE_TIMEOUT_CODES.has(error?.cause?.code) ? error.cause.code : undefined;
    if (controller.signal.aborted || nodeTimeout) {
      const detail = nodeTimeout
        ? `request reached Node's own fetch time limit (${nodeTimeout})`
        : `request timed out after ${timeoutMs}ms`;
      // A slow store or bulk delete may have committed (see unconfirmed).
      const message = once
        ? unconfirmed(method, detail)
        : 'AutoMem request timed out. The service may be slow or restarting.';
      throw fail(message, { kind: 'timeout', retryable: !once, detail, cause: error });
    }
    if (!res) {
      // fetch quotes the whole URL, query included, when it cannot use it.
      const detail = String(error?.message || error).replaceAll(url, logUrl);
      const maySendAgain = !once || neverSent(error);
      throw fail(maySendAgain ? `fetch failed: ${detail}` : unconfirmed(method, detail), {
        kind: 'network',
        retryable: error instanceof TypeError && maySendAgain,
        detail,
        cause: error,
      });
    }
    // The connection dropped mid-body: the status is known, the answer is not.
  } finally {
    clearTimeout(timer);
  }

  const data = parseJsonObject(text);
  if (!res.ok) {
    const transient = TRANSIENT_STATUS_CODES.has(res.status);
    const detail = summarizeUpstreamErrorBody(res.status, data);
    // A gateway can answer 408, 502, 503 or 504 after the API has done the work.
    // Only a 429 says that the API turned the request away.
    const maySendAgain = !once || res.status === 429;
    let message = detail;
    if (transient) {
      message = maySendAgain
        ? `AutoMem service is temporarily unavailable (${detail}). Please retry.`
        : unconfirmed(method, detail);
    }
    throw fail(message, {
      status: res.status,
      kind: 'http',
      retryable: transient && maySendAgain,
      detail,
    });
  }
  if (!data) {
    // A write that answered 2xx was committed; only a read is safe to repeat.
    const detail = `Invalid JSON response (${res.status})`;
    throw fail(once ? unconfirmed(method, detail) : detail, {
      status: res.status,
      kind: 'invalid',
      retryable: method === 'GET',
      detail,
    });
  }
  return { status: res.status, data };
}

export class BridgeAutoMemClient extends AutoMemClient {
  #log;
  #requestId;
  // One per storeMemory call: an SSE session shares this client between calls.
  #store = new AsyncLocalStorage();

  /** @param {{ endpoint: string, apiKey?: string, timeoutMs?: number, maxRetries?: number,
   *   log: (level: string, msg: string, extra?: object) => void, requestId?: () => string | undefined }} options */
  constructor({ endpoint, apiKey, timeoutMs, maxRetries, log, requestId }) {
    super({
      endpoint,
      apiKey,
      timeoutMs: timeoutMs ?? readIntEnv('UPSTREAM_TIMEOUT_MS', DEFAULT_UPSTREAM_TIMEOUT_MS),
      maxRetries: maxRetries ?? readIntEnv('UPSTREAM_MAX_RETRIES', DEFAULT_UPSTREAM_MAX_RETRIES),
    });
    this.#log = log;
    this.#requestId = requestId;
  }

  // To supersede, the package stores the replacement and then PATCHes the old memory
  // to point to it. If the PATCH fails, it deletes the replacement. When the PATCH
  // did commit and only its answer was lost, that would leave the old memory
  // invalidated and the new one gone, so makeRequest refuses that delete.
  async storeMemory(args) {
    return this.#store.run({ patchMayHaveCommitted: false }, () => super.storeMemory(args));
  }

  // `retryCount` belongs to the package's recursive retry; the loop here replaces it.
  async makeRequest(method, path, body, retryCount = 0, overrides) {
    const store = this.#store.getStore();
    if (method === 'DELETE' && store?.patchMayHaveCommitted) {
      throw new Error(
        'the replacement was kept, because the update of the old memory may have been saved'
      );
    }
    const { endpoint, apiKey } = this.config;
    const url = `${endpoint.replace(/\/$/, '')}/${path.replace(/^\//, '')}`;
    const logUrl = sanitizeUrlForLog(url);
    const reqId = this.#requestId?.() ?? randomUUID();
    const timeoutMs = overrides?.timeoutMs ?? this.config.timeoutMs;
    // If the first bulk delete did commit, a second one answers "deleted 0".
    const isBulkDelete = method === 'DELETE' && /^\/?memory\/by-tag\b/.test(path);
    const maxRetries = isBulkDelete
      ? 0
      : Math.max(0, overrides?.maxRetries ?? this.config.maxRetries);
    const request = {
      method,
      headers: {
        'Content-Type': 'application/json',
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: method === 'GET' || !body ? undefined : JSON.stringify(body),
      timeoutMs,
      requestId: reqId,
      logUrl,
      once: method === 'POST' || isBulkDelete,
    };

    this.#log('info', 'upstream_request', { reqId, method, url: logUrl, timeoutMs, maxRetries });

    for (let attempt = 0; ; attempt += 1) {
      const line = { reqId, url: logUrl, method, attempt: attempt + 1 };
      try {
        const { status, data } = await fetchOnce(url, request);
        if (attempt > 0) this.#log('info', 'upstream_request_recovered', { ...line, status });
        return data;
      } catch (error) {
        if (!(error instanceof UpstreamRequestError)) throw error;
        const retry = error.retryable && attempt < maxRetries;
        // Only a plain 4xx proves that the API changed nothing.
        const refused = error.status >= 400 && error.status < 500 && !error.retryable;
        if (store && method === 'PATCH' && !refused) store.patchMayHaveCommitted = true;
        this.#log(retry ? 'warn' : 'error', FAILURE_LOGS[error.kind][retry ? 0 : 1], {
          ...line,
          ...(error.status === undefined
            ? { timeoutMs, error: error.detail }
            : { status: error.status, retryable: error.retryable, message: error.detail }),
        });
        if (!retry) {
          // The package reads a 404 on a read as "no such memory". One from a proxy
          // or a wrong URL says nothing about the memory, so it must stay an error.
          if (method === 'GET' && error.status === 404 && error.detail !== MEMORY_NOT_FOUND) {
            error.status = undefined;
          }
          throw error;
        }
        await sleep(250 * 2 ** attempt + Math.floor(Math.random() * 100));
      }
    }
  }

  async checkHealth(overrides) {
    return super.checkHealth({
      timeoutMs: readIntEnv('HEALTH_TIMEOUT_MS', DEFAULT_HEALTH_TIMEOUT_MS),
      maxRetries: 0,
      ...overrides,
    });
  }
}
