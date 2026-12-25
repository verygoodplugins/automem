// MCP server that bridges to AutoMem HTTP API
// Supports both Streamable HTTP (2025-03-26) and deprecated SSE (2024-11-05) transports
// Exposes:
//   ALL  /mcp           -> Streamable HTTP (POST to init, GET/POST/DELETE with Mcp-Session-Id)
//   GET  /mcp/sse       -> SSE stream (deprecated, clients POST JSON-RPC to /mcp/messages)
//   POST /mcp/messages  -> Accepts JSON-RPC messages for SSE sessions
//   GET  /health        -> Health probe

import express from 'express';
import { rateLimit } from 'express-rate-limit';
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { hostHeaderValidation } from '@modelcontextprotocol/sdk/server/middleware/hostHeaderValidation.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { AsyncLocalStorage } from 'node:async_hooks';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { createApiTokenVerifier, createOAuth } from './oauth.js';
import { BridgeAutoMemClient } from './upstream.js';

const DEFAULT_UPSTREAM_TIMEOUT_MS = 15000;
const DEFAULT_UPSTREAM_MAX_RETRIES = 2;
const DEFAULT_HEALTH_TIMEOUT_MS = 5000;
const DEFAULT_HEALTH_PROBE_INTERVAL_MS = 30000;
const DEFAULT_RATE_LIMIT_WINDOW_MS = 60_000;
const DEFAULT_JSON_BODY_LIMIT = '1mb';
const DEFAULT_MAX_SSE_SESSIONS = 100;
const DEFAULT_READY_CACHE_TTL_MS = 8_000;

function csvEnv(name) {
  return (process.env[name] || '')
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean);
}

function allowedHostnames() {
  const hosts = new Set(['localhost', '127.0.0.1', '[::1]', 'healthcheck.railway.app']);
  for (const name of ['RAILWAY_PUBLIC_DOMAIN', 'RAILWAY_PRIVATE_DOMAIN']) {
    const value = (process.env[name] || '').trim().toLowerCase();
    if (value) hosts.add(value);
  }
  for (const host of csvEnv('MCP_ALLOWED_HOSTS')) hosts.add(host.toLowerCase());
  return [...hosts];
}

function originAllowed(origin, hosts, allowedOrigins, ownOrigin) {
  // The OAuth sign-in form posts from the bridge's own page.
  if (ownOrigin && origin === ownOrigin) return true;
  if (allowedOrigins.length) return allowedOrigins.includes(origin);
  try {
    return hosts.includes(new URL(origin).hostname.toLowerCase());
  } catch {
    return false;
  }
}

function originValidation(hosts, allowedOrigins, ownOrigin) {
  return (req, res, next) => {
    const origin = req.headers.origin;
    if (origin === undefined) return next();
    if (typeof origin === 'string' && originAllowed(origin, hosts, allowedOrigins, ownOrigin)) return next();
    res.status(403).json({ error: 'Invalid origin', request_id: req.requestId });
  };
}

function makeRateLimiter(windowMs, limit) {
  return rateLimit({
    windowMs,
    limit,
    standardHeaders: 'draft-8',
    legacyHeaders: false,
    ipv6Subnet: 64,
    handler(req, res) {
      res.status(429).json({ error: 'Too many requests', request_id: req.requestId });
    },
  });
}
const TRANSIENT_STATUS_CODES = new Set([408, 429, 502, 503, 504]);
const REQUEST_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;

function readIntEnv(name, fallback) {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// The HTTP request being answered. An MCP server on /mcp/sse outlives the request
// that made it, so tool code asks for the id when it needs it.
const requestContext = new AsyncLocalStorage();
const currentRequestId = () => requestContext.getStore()?.requestId;

function hashAuthToken(token) {
  return createHash('sha256').update(token, 'utf8').digest();
}

function authTokenMatches(token, expectedHash) {
  if (typeof token !== 'string' || !Buffer.isBuffer(expectedHash)) return false;
  const actual = hashAuthToken(token);
  return actual.length === expectedHash.length && timingSafeEqual(actual, expectedHash);
}

function log(level, msg, extra = {}) {
  const line = JSON.stringify({ ts: new Date().toISOString(), level, msg, ...extra });
  if (level === 'error') {
    console.error(line);
  } else if (level === 'warn') {
    console.warn(line);
  } else {
    console.log(line);
  }
}

async function parseResponseBody(res) {
  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      return await res.json();
    } catch (_) {
      return {};
    }
  }

  const text = await res.text();
  return text ? { message: text } : {};
}

function summarizeUpstreamErrorBody(status, data) {
  const message = data?.message || data?.detail || data?.error;
  return message ? String(message) : `HTTP ${status}`;
}

function stripUndefinedValues(obj) {
  return Object.fromEntries(Object.entries(obj).filter(([, value]) => value !== undefined));
}

const ASSOCIATION_FAILURE_DETAIL_LIMIT = 5;

function formatAssociationResultMessage(data) {
  if (!data?.summary) {
    return data?.message || 'Association created successfully';
  }

  const failures = Array.isArray(data.failed) ? data.failed : [];
  const visibleFailures = failures.slice(0, ASSOCIATION_FAILURE_DETAIL_LIMIT);
  const failureParts = visibleFailures
    .map((item) => `failed index ${item.index}: ${item.reason || 'unknown error'}`)
  const omittedCount = failures.length - visibleFailures.length;
  if (omittedCount > 0) {
    failureParts.push(`${omittedCount} more failure${omittedCount === 1 ? '' : 's'} omitted`);
  }
  return failureParts.length ? `${data.summary}; ${failureParts.join('; ')}` : data.summary;
}

function isRetryableFetchError(error) {
  if (!error) return false;
  const name = error.name || '';
  return name === 'AbortError' || name === 'TimeoutError' || error instanceof TypeError;
}

class UpstreamRequestError extends Error {
  constructor(message, { status, requestId, kind, retryable = false, endpoint, cause } = {}) {
    super(message);
    this.name = 'UpstreamRequestError';
    this.status = status;
    this.requestId = requestId;
    this.kind = kind || 'upstream';
    this.retryable = retryable;
    this.endpoint = endpoint;
    this.cause = cause;
  }
}

function formatToolError(error, requestId) {
  const suffix = requestId ? ` (request_id: ${requestId})` : '';
  if (error instanceof UpstreamRequestError) {
    if (error.kind === 'timeout') {
      return `AutoMem request timed out. The service may be slow or restarting.${suffix}`;
    }
    if (error.status && TRANSIENT_STATUS_CODES.has(error.status)) {
      return `AutoMem service is temporarily unavailable (${error.message}). Please retry.${suffix}`;
    }
    return `AutoMem error: ${error.message}${suffix}`;
  }

  return `AutoMem error: ${error?.message || error}${suffix}`;
}

function sanitizeUrlForLog(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    return `${parsed.origin}${parsed.pathname}`;
  } catch {
    return rawUrl.split('?')[0];
  }
}

async function fetchWithRetry(url, { method, headers, body, requestId, timeoutMs, maxRetries } = {}) {
  const retries = Math.max(0, maxRetries ?? DEFAULT_UPSTREAM_MAX_RETRIES);
  const logUrl = sanitizeUrlForLog(url);

  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const res = await fetch(url, { method, headers, body, signal: controller.signal });
      const data = await parseResponseBody(res);

      if (res.ok) {
        if (attempt > 0) {
          log('info', 'upstream_request_recovered', {
            reqId: requestId,
            url: logUrl,
            method,
            attempt: attempt + 1,
            status: res.status,
          });
        }
        return data;
      }

      const message = summarizeUpstreamErrorBody(res.status, data);
      const retryable = TRANSIENT_STATUS_CODES.has(res.status);
      log(retryable && attempt < retries ? 'warn' : 'error', 'upstream_http_error', {
        reqId: requestId,
        url: logUrl,
        method,
        attempt: attempt + 1,
        status: res.status,
        retryable,
        message,
      });

      if (retryable && attempt < retries) {
        await sleep(250 * (2 ** attempt) + Math.floor(Math.random() * 100));
        continue;
      }

      throw new UpstreamRequestError(message, {
        status: res.status,
        requestId,
        kind: 'http',
        retryable,
        endpoint: url,
      });
    } catch (error) {
      if (error instanceof UpstreamRequestError) {
        throw error;
      }

      const aborted = error?.name === 'AbortError';
      const retryable = isRetryableFetchError(error);
      if (retryable && attempt < retries) {
        log('warn', aborted ? 'upstream_timeout_retry' : 'upstream_fetch_retry', {
          reqId: requestId,
          url: logUrl,
          method,
          attempt: attempt + 1,
          timeoutMs,
          error: error?.message || String(error),
        });
        await sleep(250 * (2 ** attempt) + Math.floor(Math.random() * 100));
        continue;
      }

      log('error', aborted ? 'upstream_timeout' : 'upstream_fetch_failed', {
        reqId: requestId,
        url: logUrl,
        method,
        attempt: attempt + 1,
        timeoutMs,
        error: error?.message || String(error),
      });

      throw new UpstreamRequestError(
        aborted ? `request timed out after ${timeoutMs}ms` : `fetch failed: ${error?.message || error}`,
        {
          requestId,
          kind: aborted ? 'timeout' : 'network',
          retryable,
          endpoint: url,
          cause: error,
        }
      );
    } finally {
      clearTimeout(timer);
    }
  }
}

// Event store for resumable streams (Last-Event-ID support)
class InMemoryEventStore {
  constructor({ ttlMs = 60 * 60 * 1000, sweepMs = 5 * 60 * 1000 } = {}) {
    this.events = new Map(); // streamId -> { lastAccess, events: [{eventId, message}] }
    this.ttlMs = ttlMs;
    this.cleanupTimer = setInterval(() => {
      const now = Date.now();
      for (const [streamId, data] of this.events.entries()) {
        if (now - data.lastAccess > this.ttlMs) {
          this.events.delete(streamId);
        }
      }
    }, sweepMs);
    this.cleanupTimer.unref?.();
  }
  stopCleanup() {
    if (this.cleanupTimer) clearInterval(this.cleanupTimer);
  }
  removeStream(streamId) {
    this.events.delete(streamId);
  }
  async storeEvent(streamId, message) {
    const eventId = `${streamId}-${Date.now()}-${randomUUID().slice(0, 8)}`;
    if (!this.events.has(streamId)) {
      this.events.set(streamId, { lastAccess: Date.now(), events: [] });
    }
    const data = this.events.get(streamId);
    data.lastAccess = Date.now();
    data.events.push({ eventId, message });
    // Keep max 1000 events per stream
    if (data.events.length > 1000) data.events.shift();
    return eventId;
  }
  async replayEventsAfter(streamId, lastEventId) {
    const data = this.events.get(streamId);
    if (data) data.lastAccess = Date.now();
    const events = data?.events || [];
    const idx = events.findIndex(e => e.eventId === lastEventId);
    return idx >= 0 ? events.slice(idx + 1).map(e => e.message) : [];
  }
}

// recall_memory is a port of @verygoodplugins/mcp-automem 0.16.0 so both
// transports serve one contract: the tool definition (src/mcp-surface.ts),
// mode routing and request mapping (src/automem-client.ts), and rendering
// (src/recall-memory.ts). test/recall-parity.test.js runs the stdio package's
// own code against the same canned API responses and fails on any difference.

// The API's own message and rule (automem/api/memory.py _validate_memory_id).
const INVALID_MEMORY_ID_MESSAGE = 'memory_id must be a valid UUID';

// What Python's int(s, 16) parses: optional whitespace on either end, a "+", a
// "0x" prefix, then hex digits with single underscores between them. Any Unicode
// decimal digit counts as a digit.
const PY_SPACE = '[\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]*';
const PY_HEX_DIGIT = '(?:[a-fA-F]|\\p{Nd})';
const PY_HEX_INT_RE = new RegExp(`^${PY_SPACE}\\+?(?:(\\p{Nd})[xX]_?)?${PY_HEX_DIGIT}(?:_?${PY_HEX_DIGIT})*${PY_SPACE}$`, 'u');
const DECIMAL_DIGIT_RE = /^\p{Nd}$/u;
// Unicode encodes each decimal digit set as one contiguous run from 0 to 9, so a
// digit's value is its distance from the start of its run of digits, mod 10.
function isDecimalZero(digit) {
    const codePoint = digit.codePointAt(0);
    let runStart = codePoint;
    while (runStart > 0 && DECIMAL_DIGIT_RE.test(String.fromCodePoint(runStart - 1))) {
        runStart -= 1;
    }
    return (codePoint - runStart) % 10 === 0;
}
/**
 * True when Python's uuid.UUID(), which the API validates ids with, accepts `value`:
 * it drops "urn:" and "uuid:", strips braces from both ends and removes every hyphen,
 * then needs 32 characters that int(s, 16) parses. Nothing it accepts contains "/" or
 * ".", so an accepted id cannot reach another route under /memory/.
 */
function isUuidAcceptedByApi(value) {
    const hex = value
        .replaceAll('urn:', '')
        .replaceAll('uuid:', '')
        .replace(/^[{}]+|[{}]+$/g, '')
        .replaceAll('-', '');
    if ([...hex].length !== 32)
        return false;
    const match = PY_HEX_INT_RE.exec(hex);
    const prefixDigit = match?.[1];
    return match !== null && (prefixDigit === undefined || isDecimalZero(prefixDigit));
}
// GET /memory/by-tag cannot honor these, so enumeration mode rejects them.
const RANKED_ONLY_RECALL_PARAMS = [
  'query',
  'queries',
  'embedding',
  'time_query',
  'start',
  'end',
  'exclude_tags',
  'expand_relations',
  'expand_entities',
  'auto_decompose',
  'expansion_limit',
  'relation_limit',
  'expand_min_importance',
  'expand_min_strength',
  'current_only',
  'state_debug',
  'state_mode',
  'recency_bias',
  'scope_fallback',
  'expand_respect_tags',
  'min_score',
  'adaptive_floor',
  'sort',
  'context',
  'language',
  'active_path',
  'context_tags',
  'context_types',
  'priority_ids',
  'per_query_limit',
];

function nonEmptyTags(tags) {
  if (!Array.isArray(tags)) return [];
  return tags.map((t) => (typeof t === 'string' ? t.trim() : '')).filter((t) => t.length > 0);
}

function memoryStateFields(raw) {
  return {
    ...(typeof raw?.t_valid === 'string' ? { t_valid: raw.t_valid } : {}),
    ...(typeof raw?.t_invalid === 'string' ? { t_invalid: raw.t_invalid } : {}),
    ...(typeof raw?.archived === 'boolean' ? { archived: raw.archived } : {}),
  };
}

function mapStoredMemory(raw) {
  return {
    memory_id: raw?.id || raw?.memory_id || '',
    content: raw?.content || '',
    summary: raw?.summary,
    tags: raw?.tags || [],
    importance: raw?.importance ?? 0,
    created_at: raw?.timestamp || raw?.created_at || '',
    updated_at: raw?.updated_at || raw?.timestamp || '',
    metadata: raw?.metadata || {},
    type: raw?.type,
    confidence: raw?.confidence,
    last_accessed: raw?.last_accessed,
    ...memoryStateFields(raw),
  };
}

// ID fetch and enumeration return stored records, not scored hits; wrap them in
// the ranked result shape so one renderer serves all three modes.
function wrapMemoryAsRecallResult(raw) {
  const memory = mapStoredMemory(raw);
  return {
    id: memory.memory_id,
    match_type: 'direct',
    final_score: 1,
    score_components: {},
    relations: [],
    memory,
  };
}

// Simple AutoMem HTTP client (mirrors the npm package behavior but inline to avoid version conflicts)
export class AutoMemClient {
  constructor(config) {
    this.config = config;
  }
  async _request(method, path, body, options = {}) {
    const url = `${this.config.endpoint.replace(/\/$/, '')}/${path.replace(/^\//, '')}`;
    const headers = { 'Content-Type': 'application/json' };
    if (this.config.apiKey) headers['Authorization'] = `Bearer ${this.config.apiKey}`;
    const requestId = options.requestId || randomUUID();
    const timeoutMs = options.timeoutMs ?? readIntEnv('UPSTREAM_TIMEOUT_MS', DEFAULT_UPSTREAM_TIMEOUT_MS);
    const maxRetries = options.maxRetries ?? readIntEnv('UPSTREAM_MAX_RETRIES', DEFAULT_UPSTREAM_MAX_RETRIES);

    log('info', 'upstream_request', { reqId: requestId, method, url: sanitizeUrlForLog(url), timeoutMs, maxRetries });
    return fetchWithRetry(url, {
      method,
      headers,
      body: method === 'GET' ? undefined : (body ? JSON.stringify(body) : undefined),
      requestId,
      timeoutMs,
      maxRetries,
    });
  }
  async storeMemory(args, options) {
    const body = {
      content: args.content,
      tags: args.tags || [],
      importance: args.importance,
      embedding: args.embedding,
      metadata: args.metadata,
      timestamp: args.timestamp,
      type: args.type,
      confidence: args.confidence,
      id: args.id,
      t_valid: args.t_valid,
      t_invalid: args.t_invalid,
      updated_at: args.updated_at,
      last_accessed: args.last_accessed
    };
    const r = await this._request('POST', 'memory', body, options);
    return { memory_id: r.memory_id || r.id, message: r.message || 'Memory stored successfully' };
  }
  // Mode routing, validation and request mapping are a port of mcp-automem's
  // AutoMemClient.recallMemory (src/automem-client.ts). Unknown arguments used
  // to be dropped here, so an ID fetch fell through to an unfiltered ranked
  // search and returned unrelated memories without an error.
  async recallMemory(args = {}, options) {
    // Mode 1, ID fetch: GET /memory/{id}. Every other param is ignored.
    if (typeof args.memory_id === 'string' && args.memory_id.trim().length > 0) {
      const memory = await this.fetchMemoryById(args.memory_id.trim(), options);
      return {
        results: memory ? [wrapMemoryAsRecallResult(memory)] : [],
        count: memory ? 1 : 0,
        mode: 'id_fetch',
      };
    }

    // Mode 2, tag enumeration: GET /memory/by-tag, paginated exact-match listing.
    if (args.exhaustive === true) {
      const cleanTags = nonEmptyTags(args.tags);
      if (cleanTags.length === 0) {
        throw new Error('recall_memory: `exhaustive: true` requires non-empty `tags`');
      }
      if (args.tag_match && args.tag_match !== 'exact') {
        throw new Error(
          'recall_memory: enumeration mode (`exhaustive: true`) only supports exact tag matching; remove `tag_match: "prefix"`'
        );
      }
      if (args.tag_mode && args.tag_mode !== 'any') {
        throw new Error(
          'recall_memory: enumeration mode (`exhaustive: true`) only supports any-of tag matching; remove `tag_mode: "all"`'
        );
      }
      // A ranked-only param would silently change the meaning of the query:
      // `{ tags, exhaustive: true, time_query: "last 7 days" }` would list every
      // tagged memory and ignore the window.
      const conflicting = RANKED_ONLY_RECALL_PARAMS.filter((key) => {
        const v = args[key];
        if (v === undefined || v === null) return false;
        if (Array.isArray(v)) return v.length > 0;
        return true;
      });
      if (conflicting.length > 0) {
        throw new Error(
          `recall_memory: enumeration mode (\`exhaustive: true\`) only accepts \`tags\`, \`limit\`, \`offset\`, \`tag_mode: "any"\`, \`tag_match: "exact"\`, and \`format\`. Remove ranked-only param(s): ${conflicting.join(', ')}.`
        );
      }
      return this.listMemoriesByTag(cleanTags, args.limit, args.offset, options);
    }

    // Mode 3, ranked retrieval: GET /recall.
    if (args.offset !== undefined && args.offset > 0) {
      throw new Error('recall_memory: `offset` only pages enumeration mode (`exhaustive: true` with `tags`); ranked recall has no offset. Remove `offset`, or raise `limit` for more ranked results.');
    }
    const p = new URLSearchParams();
    if (args.query) p.set('query', args.query);
    if (Array.isArray(args.queries) && args.queries.length > 0) {
      args.queries.filter((q) => q && q.trim()).forEach((q) => p.append('queries', q));
    }
    if (args.limit) p.set('limit', String(args.limit));
    if (Array.isArray(args.embedding)) p.set('embedding', args.embedding.join(','));
    if (args.time_query) p.set('time_query', args.time_query);
    if (args.start) p.set('start', args.start);
    if (args.end) p.set('end', args.end);
    if (Array.isArray(args.tags)) args.tags.forEach((tag) => p.append('tags', tag));
    if (Array.isArray(args.exclude_tags) && args.exclude_tags.length > 0) {
      args.exclude_tags.forEach((tag) => p.append('exclude_tags', tag));
    }
    if (args.tag_mode === 'any' || args.tag_mode === 'all') p.set('tag_mode', args.tag_mode);
    if (args.tag_match === 'exact' || args.tag_match === 'prefix') p.set('tag_match', args.tag_match);

    // Graph expansion
    if (typeof args.expand_relations === 'boolean') p.set('expand_relations', String(args.expand_relations));
    if (typeof args.expand_respect_tags === 'boolean') {
      p.set('expand_respect_tags', String(args.expand_respect_tags));
    }
    if (typeof args.expand_entities === 'boolean') p.set('expand_entities', String(args.expand_entities));
    if (typeof args.auto_decompose === 'boolean') p.set('auto_decompose', String(args.auto_decompose));
    if (typeof args.expansion_limit === 'number') p.set('expansion_limit', String(args.expansion_limit));
    if (typeof args.relation_limit === 'number') p.set('relation_limit', String(args.relation_limit));
    if (typeof args.expand_min_importance === 'number') {
      p.set('expand_min_importance', String(args.expand_min_importance));
    }
    if (typeof args.expand_min_strength === 'number') {
      p.set('expand_min_strength', String(args.expand_min_strength));
    }

    // Current-state filtering, recency and score floors
    if (typeof args.current_only === 'boolean') p.set('current_only', String(args.current_only));
    if (typeof args.state_debug === 'boolean') p.set('state_debug', String(args.state_debug));
    if (args.state_mode === 'current' || args.state_mode === 'history') p.set('state_mode', args.state_mode);
    if (['auto', 'on', 'off'].includes(args.recency_bias)) p.set('recency_bias', args.recency_bias);
    if (typeof args.scope_fallback === 'boolean') p.set('scope_fallback', String(args.scope_fallback));
    if (typeof args.min_score === 'number') p.set('min_score', String(args.min_score));
    if (typeof args.adaptive_floor === 'boolean') p.set('adaptive_floor', String(args.adaptive_floor));

    // Context hints
    if (args.context) p.set('context', args.context);
    if (args.language) p.set('language', args.language);
    if (args.active_path) p.set('active_path', args.active_path);
    if (Array.isArray(args.context_tags) && args.context_tags.length > 0) {
      args.context_tags.forEach((tag) => p.append('context_tags', tag));
    }
    if (Array.isArray(args.context_types) && args.context_types.length > 0) {
      args.context_types.forEach((t) => p.append('context_types', t));
    }
    if (Array.isArray(args.priority_ids) && args.priority_ids.length > 0) {
      args.priority_ids.forEach((id) => p.append('priority_ids', id));
    }

    // Output control. Ranked recall rejects offset because the API ignores it.
    if (args.per_query_limit !== undefined && args.per_query_limit > 0) {
      p.set('per_query_limit', String(args.per_query_limit));
    }
    if (args.sort) p.set('sort', args.sort);
    if (args.format) p.set('format', args.format);

    const path = p.toString() ? `recall?${p.toString()}` : 'recall';
    const response = await this._request('GET', path, undefined, options);
    return {
      results: (response.results || []).map((result) => ({
        id: result.id,
        match_type: result.match_type,
        match_score: result.match_score,
        relation_score: result.relation_score,
        final_score: result.final_score ?? result.score ?? 0,
        score_components: result.score_components || {},
        source: result.source,
        // Servers may send either key; normalize to one so the formatter never
        // serializes the same relation list twice.
        relations: result.relations || result.related_to || [],
        deduped_from: result.deduped_from,
        expanded_from_entity: result.expanded_from_entity,
        outside_tag_scope: result.outside_tag_scope,
        jit_enriched: result.jit_enriched,
        state_replaces: result.state_replaces,
        memory: {
          memory_id: result.id,
          content: result.memory?.content || '',
          summary: result.memory?.summary,
          tags: result.memory?.tags || [],
          importance: result.memory?.importance ?? 0,
          created_at: result.memory?.timestamp || result.memory?.created_at || '',
          updated_at: result.memory?.updated_at || result.memory?.timestamp || '',
          metadata: result.memory?.metadata || {},
          type: result.memory?.type,
          confidence: result.memory?.confidence,
          last_accessed: result.memory?.last_accessed,
          ...memoryStateFields(result.memory),
        },
      })),
      count: response.count || (response.results ? response.results.length : 0),
      mode: 'ranked',
      dedup_removed: response.dedup_removed,
      query: response.query,
      sort: response.sort,
      keywords: response.keywords,
      time_window: response.time_window,
      tags: response.tags,
      exclude_tags: response.exclude_tags,
      tag_mode: response.tag_mode,
      tag_match: response.tag_match,
      state_mode: response.state_mode,
      tag_scope: response.tag_scope,
      scope_fallback: response.scope_fallback,
      recency_bias: response.recency_bias,
      score_filter: response.score_filter,
      queries: response.queries,
      vector_search: response.vector_search,
      jit_enriched_count: response.jit_enriched_count,
      query_time_ms: response.query_time_ms,
      entities: response.entities,
      expansion: response.expansion,
      entity_expansion: response.entity_expansion,
      context_priority: response.context_priority,
      state_filter: response.state_filter,
    };
  }
  async fetchMemoryById(memoryId, options) {
    // Checked here, with the API's own rule and message, because the id lands in
    // the URL path, where an id the API would reject can reach another route
    // first: "by-tag" hits GET /memory/by-tag (a different 400), and ".."
    // normalizes to GET / (a 404 that reads as an unknown id).
    if (!isUuidAcceptedByApi(memoryId)) {
      throw new Error(INVALID_MEMORY_ID_MESSAGE);
    }
    try {
      const response = await this._request('GET', `memory/${encodeURIComponent(memoryId)}`, undefined, options);
      return response?.memory ?? response ?? null;
    } catch (error) {
      // A missing ID is an empty result, not an error.
      if (error?.status === 404) {
        return null;
      }
      throw error;
    }
  }
  async listMemoriesByTag(tags, limit, offset, options) {
    const p = new URLSearchParams();
    tags.forEach((tag) => p.append('tags', tag));
    if (typeof limit === 'number' && limit > 0) {
      p.set('limit', String(Math.min(Math.floor(limit), 200)));
    }
    if (typeof offset === 'number' && offset > 0) {
      p.set('offset', String(Math.floor(offset)));
    }
    const response = await this._request('GET', `memory/by-tag?${p.toString()}`, undefined, options);
    const memories = Array.isArray(response.memories) ? response.memories : [];
    return {
      results: memories.map((m) => wrapMemoryAsRecallResult(m)),
      count: typeof response.count === 'number' ? response.count : memories.length,
      mode: 'enumeration',
      tags: response.tags ?? tags,
      limit: response.limit,
      offset: response.offset,
      has_more: typeof response.has_more === 'boolean' ? response.has_more : undefined,
    };
  }
  async associateMemories(args = {}, options) {
    const { associations, ...singleAssociation } = args;
    const body = Array.isArray(associations)
      ? { associations }
      : stripUndefinedValues(singleAssociation);
    const r = await this._request('POST', 'associate', body, options);
    return { success: true, message: formatAssociationResultMessage(r), response: r };
  }
  async updateMemory(args, options) {
    const { memory_id, ...updates } = args;
    if (typeof memory_id !== 'string' || !isUuidAcceptedByApi(memory_id)) {
      throw new Error(INVALID_MEMORY_ID_MESSAGE);
    }
    const r = await this._request('PATCH', `memory/${encodeURIComponent(memory_id)}`, updates, options);
    return { memory_id: r.memory_id || memory_id, message: r.message || 'Memory updated successfully' };
  }
  async deleteMemory(args, options) {
    const memoryId = args.memory_id;
    if (typeof memoryId !== 'string' || !isUuidAcceptedByApi(memoryId)) {
      throw new Error(INVALID_MEMORY_ID_MESSAGE);
    }
    const r = await this._request('DELETE', `memory/${encodeURIComponent(memoryId)}`, undefined, options);
    return { memory_id: r.memory_id || memoryId, message: r.message || 'Memory deleted successfully' };
  }
  async checkHealth(options = {}) {
    return this._request('GET', 'health', undefined, {
      requestId: options.requestId,
      timeoutMs: options.timeoutMs ?? readIntEnv('HEALTH_TIMEOUT_MS', DEFAULT_HEALTH_TIMEOUT_MS),
      maxRetries: options.maxRetries ?? 0,
    });
  }
}

// Response budgeting: recall responses must stay comfortably under MCP client
// tool-response caps (~25k tokens in Claude Code). Budgeted formats
// (text/items/detailed) show a content preview (default 400 chars), keep any
// server summary as an additive field, collapse relations to compact stubs,
// and collapse metadata to its key list. The global budget is measured in
// estimated tokens — dense recall JSON tokenizes at ~2.5 chars/token
// (empirical: a 64.8k-char response was rejected by Claude Code's 25k-token
// cap), so the old 80k-char budget overflowed despite firing. `format: "json"`
// keeps raw per-field passthrough (escape hatch) but the global budget still
// applies. The budget bounds the whole serialized response (structuredContent
// plus every text block, JSON-escaped), not just the results: diagnostics that
// do not fit even with no results are dropped, and a json result too large to
// show whole falls back to the compact shape. ID fetches (`memory_id`) are never
// truncated — that is the documented way to retrieve a full record.
const RECALL_CONTENT_PREVIEW_CHARS = 400;
const RECALL_MAX_RELATIONS = 3;
const RECALL_RELATION_SUMMARY_CHARS = 100;
const RECALL_CHARS_PER_TOKEN = 2.5;
const DEFAULT_RECALL_TOKEN_BUDGET = 18_000;
// Diagnostics the budget drops, in this order, when the response does not fit even
// with no results. Never dropped: results, count, mode, the paging fields and
// truncation. state_filter keeps its counts, which the text notes read.
const ENVELOPE_DROP_ORDER = [
    'state_filter.suppressed',
    'state_filter.replacements',
    'entities',
    'entity_expansion',
    'expansion',
    'context_priority',
    'vector_search',
    'tag_scope',
    'score_filter',
    'keywords',
    'queries',
    'query',
    'exclude_tags',
    'tags',
    'time_window',
];
function resolveTokenBudget() {
    const raw = process.env.AUTOMEM_RECALL_TOKEN_BUDGET;
    if (raw) {
        // Strict parse: reject non-numeric suffixes ("1200foo") and fractions.
        const parsed = Number(raw.trim());
        if (Number.isInteger(parsed) && parsed > 0) {
            return parsed;
        }
    }
    return DEFAULT_RECALL_TOKEN_BUDGET;
}
function capContent(content, budgeted) {
    const text = content ?? '';
    if (!budgeted || text.length <= RECALL_CONTENT_PREVIEW_CHARS) {
        return { preview: text, truncated: false, chars: text.length };
    }
    return {
        preview: `${text.slice(0, RECALL_CONTENT_PREVIEW_CHARS)}…`,
        truncated: true,
        chars: text.length,
    };
}
function metadataKeyList(metadata) {
    if (!metadata || typeof metadata !== 'object' || Array.isArray(metadata)) {
        return undefined;
    }
    const keys = Object.keys(metadata);
    return keys.length > 0 ? keys : undefined;
}
// A relation as stored on a recall result embeds a full nested memory record.
// Budgeted formats keep only what makes the edge meaningful: the target id,
// edge type/strength, and a short summary of the target. Recall's own relation
// entries name their other end in `from` instead (the seed for expanded results,
// the suppressed memory for state replacements) and may carry a `kind`.
function relationStub(rel) {
    const memory = rel?.memory && typeof rel.memory === 'object' ? rel.memory : undefined;
    const id = memory?.id ?? rel?.id ?? rel?.memory_id;
    const rawSummary = memory?.summary ?? memory?.content ?? rel?.summary ?? rel?.content;
    const summary = typeof rawSummary === 'string' && rawSummary.length > 0
        ? rawSummary.length > RECALL_RELATION_SUMMARY_CHARS
            ? `${rawSummary.slice(0, RECALL_RELATION_SUMMARY_CHARS)}…`
            : rawSummary
        : undefined;
    return {
        ...(id !== undefined ? { id } : {}),
        ...(typeof rel?.from === 'string' ? { from: rel.from } : {}),
        ...(rel?.type !== undefined ? { type: rel.type } : {}),
        ...(typeof rel?.strength === 'number' ? { strength: rel.strength } : {}),
        ...(typeof rel?.kind === 'string' ? { kind: rel.kind } : {}),
        ...(summary !== undefined ? { summary } : {}),
    };
}
function compactRelations(value) {
    if (!Array.isArray(value) || value.length === 0) {
        return {};
    }
    return {
        relations: value.slice(0, RECALL_MAX_RELATIONS).map(relationStub),
        ...(value.length > RECALL_MAX_RELATIONS ? { relations_total: value.length } : {}),
    };
}
function buildStructuredRecallItem(item, isRichFormat, budgeted, keepScoreComponents) {
    const memory = item.memory;
    const summary = typeof memory.summary === 'string' && memory.summary.trim().length > 0
        ? memory.summary
        : undefined;
    const { preview, truncated, chars } = capContent(memory.content, budgeted);
    // Empty content still happens on some records; fall back to summary so the
    // text channel is not a blank line. Structured `content` stays the preview
    // (possibly empty) so callers can tell the fields apart.
    const displayText = preview.trim().length > 0 ? preview : (summary ?? preview);
    const base = {
        memory_id: memory.memory_id,
        content: preview,
        ...(truncated ? { content_truncated: true, content_chars: chars } : {}),
        ...(summary !== undefined ? { summary } : {}),
        tags: memory.tags,
        importance: memory.importance,
        created_at: memory.created_at,
        updated_at: memory.updated_at,
        final_score: item.final_score,
        match_type: item.match_type,
        // Node state that explains why an audit recall returned this memory. The
        // unbudgeted outputs (json, ID fetch) carry it; budgeted ones stay compact.
        ...(budgeted
            ? {}
            : { t_valid: memory.t_valid, t_invalid: memory.t_invalid, archived: memory.archived }),
    };
    if (!isRichFormat) {
        return { structuredItem: base, displayText, contentTruncated: truncated };
    }
    const metadataFields = budgeted
        ? (() => {
            const keys = metadataKeyList(memory.metadata);
            return keys ? { metadata_keys: keys } : {};
        })()
        : { metadata: memory.metadata };
    const structuredItem = {
        ...base,
        last_accessed: memory.last_accessed,
        ...metadataFields,
        type: memory.type,
        confidence: memory.confidence,
        ...(budgeted
            ? {}
            : {
                match_score: item.match_score,
                relation_score: item.relation_score,
                source: item.source,
            }),
        ...(keepScoreComponents ? { score_components: item.score_components } : {}),
        ...(budgeted ? compactRelations(item.relations) : { relations: item.relations }),
        deduped_from: item.deduped_from,
        expanded_from_entity: item.expanded_from_entity,
        outside_tag_scope: item.outside_tag_scope,
        jit_enriched: item.jit_enriched,
        state_replaces: item.state_replaces,
    };
    return { structuredItem, displayText, contentTruncated: truncated };
}
// `returned` is how many results the response keeps. An enumeration page the budget
// trimmed reports itself as a page of that size with more to come, so a pager that
// continues at offset + limit, or at next_offset, still sees every record.
function buildStructuredEnvelope(recallResult, returned) {
    const results = recallResult.results || [];
    const isEnumeration = recallResult.mode === 'enumeration';
    const trimmedPage = isEnumeration && returned < results.length;
    const hasMore = trimmedPage ? true : recallResult.has_more;
    const limit = trimmedPage ? returned : recallResult.limit;
    const offset = recallResult.offset;
    return {
        count: trimmedPage ? returned : (recallResult.count ?? results.length),
        ...(recallResult.mode ? { mode: recallResult.mode } : {}),
        ...(typeof hasMore === 'boolean' ? { has_more: hasMore } : {}),
        ...(typeof limit === 'number' ? { limit } : {}),
        ...(typeof offset === 'number' ? { offset } : {}),
        ...(isEnumeration && hasMore === true ? { next_offset: (offset ?? 0) + returned } : {}),
        ...(typeof recallResult.dedup_removed === 'number'
            ? { dedup_removed: recallResult.dedup_removed }
            : {}),
        ...(recallResult.query ? { query: recallResult.query } : {}),
        ...(recallResult.sort ? { sort: recallResult.sort } : {}),
        ...(recallResult.keywords ? { keywords: recallResult.keywords } : {}),
        ...(recallResult.time_window ? { time_window: recallResult.time_window } : {}),
        ...(recallResult.tags ? { tags: recallResult.tags } : {}),
        ...(recallResult.exclude_tags ? { exclude_tags: recallResult.exclude_tags } : {}),
        ...(recallResult.tag_mode ? { tag_mode: recallResult.tag_mode } : {}),
        ...(recallResult.tag_match ? { tag_match: recallResult.tag_match } : {}),
        ...(recallResult.state_mode ? { state_mode: recallResult.state_mode } : {}),
        ...(recallResult.tag_scope ? { tag_scope: recallResult.tag_scope } : {}),
        ...(typeof recallResult.scope_fallback === 'boolean'
            ? { scope_fallback: recallResult.scope_fallback }
            : {}),
        ...(recallResult.recency_bias ? { recency_bias: recallResult.recency_bias } : {}),
        ...(recallResult.score_filter ? { score_filter: recallResult.score_filter } : {}),
        ...(recallResult.queries ? { queries: recallResult.queries } : {}),
        ...(recallResult.vector_search ? { vector_search: recallResult.vector_search } : {}),
        ...(typeof recallResult.jit_enriched_count === 'number'
            ? { jit_enriched_count: recallResult.jit_enriched_count }
            : {}),
        ...(typeof recallResult.query_time_ms === 'number'
            ? { query_time_ms: recallResult.query_time_ms }
            : {}),
        ...(recallResult.entities ? { entities: recallResult.entities } : {}),
        ...(recallResult.expansion ? { expansion: recallResult.expansion } : {}),
        ...(recallResult.entity_expansion ? { entity_expansion: recallResult.entity_expansion } : {}),
        ...(recallResult.context_priority ? { context_priority: recallResult.context_priority } : {}),
        ...(recallResult.state_filter ? { state_filter: recallResult.state_filter } : {}),
    };
}
// Drops one ENVELOPE_DROP_ORDER entry ("field" or "field.nested") without touching
// the recall result it was copied from. Returns false when the field is absent.
function omitEnvelopeField(envelope, field) {
    const [key, nested] = field.split('.');
    const value = envelope[key];
    if (value === undefined)
        return false;
    if (nested === undefined) {
        delete envelope[key];
        return true;
    }
    if (!value || typeof value !== 'object' || !(nested in value))
        return false;
    const { [nested]: _omitted, ...rest } = value;
    envelope[key] = rest;
    return true;
}
function buildNotes(envelope) {
    const env = envelope;
    const notes = [];
    if ((env.dedup_removed || 0) > 0) {
        notes.push(`${env.dedup_removed} duplicates removed`);
    }
    if (env.entity_expansion?.enabled && env.entity_expansion.expanded_count > 0) {
        notes.push(`${env.entity_expansion.expanded_count} via entity expansion (${env.entity_expansion.entities_found?.join(', ') || 'entities found'})`);
    }
    if (env.expansion?.enabled && env.expansion.expanded_count > 0) {
        notes.push(`${env.expansion.expanded_count} via relation expansion`);
    }
    if (env.state_filter) {
        notes.push(`state filter suppressed ${env.state_filter.suppressed_count}, replacements ${env.state_filter.replacement_count}`);
    }
    if (env.scope_fallback) {
        notes.push('scope fallback included outside-scope results');
    }
    const filteredCount = env.score_filter?.filtered_count;
    if (typeof filteredCount === 'number' && filteredCount > 0) {
        notes.push(`score filter removed ${filteredCount}`);
    }
    if (env.mode === 'enumeration') {
        const pageSuffix = env.has_more
            ? ` — more pages available, next offset ${env.next_offset}`
            : '';
        notes.push(`enumeration page: offset ${env.offset ?? 0}, limit ${env.limit ?? env.count}${pageSuffix}`);
    }
    return notes;
}
// scope_fallback appends unscoped fills after the scoped results; mark them so a
// reader of the text channel can tell them apart.
const OUTSIDE_SCOPE_NOTE = ' [outside tag scope]';
function scopeNote(item) {
    return item.outside_tag_scope ? OUTSIDE_SCOPE_NOTE : '';
}
function renderTextBlock(item, preview, index) {
    const memory = item.memory;
    const tags = memory.tags?.length ? ` [${memory.tags.join(', ')}]` : '';
    const importance = typeof memory.importance === 'number' ? ` (importance: ${memory.importance})` : '';
    const score = typeof item.final_score === 'number' ? ` score=${item.final_score.toFixed(3)}` : '';
    const matchType = item.match_type ? ` [${item.match_type}]` : '';
    const relationNote = Array.isArray(item.relations) && item.relations.length
        ? ` relations=${item.relations.length}`
        : '';
    const dedupNote = Array.isArray(item.deduped_from) && item.deduped_from.length
        ? ` (deduped x${item.deduped_from.length})`
        : '';
    const entityNote = item.expanded_from_entity ? ` [via entity: ${item.expanded_from_entity}]` : '';
    const updatedNote = memory.updated_at ? `  Updated: ${memory.updated_at}` : '';
    return `${index + 1}. ${preview}${tags}${importance}${score}${matchType}${relationNote}${entityNote}${dedupNote}${scopeNote(item)}\n   ID: ${memory.memory_id}\n   Created: ${memory.created_at}${updatedNote}`;
}
function renderDetailedBlock(item, preview) {
    const memory = item.memory;
    const lines = [preview, `  ID: ${memory.memory_id}`];
    if (memory.type)
        lines.push(`  Type: ${memory.type}`);
    lines.push(`  Created: ${memory.created_at}`);
    if (memory.updated_at)
        lines.push(`  Updated: ${memory.updated_at}`);
    if (memory.last_accessed)
        lines.push(`  Accessed: ${memory.last_accessed}`);
    if (typeof memory.importance === 'number') {
        lines.push(`  Importance: ${memory.importance.toFixed(3)}`);
    }
    if (typeof memory.confidence === 'number') {
        lines.push(`  Confidence: ${memory.confidence.toFixed(3)}`);
    }
    if (memory.tags?.length)
        lines.push(`  Tags: ${memory.tags.join(', ')}`);
    if (typeof item.final_score === 'number') {
        lines.push(`  Score: ${item.final_score.toFixed(3)}`);
    }
    if (item.match_type)
        lines.push(`  Match: ${item.match_type}`);
    if (item.outside_tag_scope)
        lines.push('  Outside tag scope: true');
    return lines.join('\n');
}
// Estimated characters a result adds to the serialized response: its structured
// item, plus its text block JSON-escaped (json repeats the item pretty-printed,
// four spaces deeper inside `results`). The final size check is exact; this only
// has to be close.
function estimateItemCost(format, structuredItem, textBlock) {
    const structured = (JSON.stringify(structuredItem)?.length ?? 0) + 1;
    if (format === 'json') {
        const nested = (JSON.stringify(structuredItem, null, 2) ?? '').replace(/^/gm, '    ');
        return structured + JSON.stringify(nested).length + 1;
    }
    if (format === 'items') {
        return structured + JSON.stringify({ type: 'text', text: textBlock }).length + 1;
    }
    return structured + JSON.stringify(textBlock).length + 2;
}
function buildItemOutput(item, index, format, isRichFormat, budgeted, keepScoreComponents) {
    const { structuredItem, displayText, contentTruncated } = buildStructuredRecallItem(item, isRichFormat, budgeted, keepScoreComponents);
    let textBlock = '';
    if (format === 'items') {
        textBlock = `[${item.memory.memory_id}] ${displayText}${scopeNote(item)}`;
    }
    else if (format === 'detailed') {
        textBlock = renderDetailedBlock(item, displayText);
    }
    else if (format !== 'json') {
        textBlock = renderTextBlock(item, displayText, index);
    }
    const cost = estimateItemCost(format, structuredItem, textBlock);
    return { structuredItem, textBlock, cost, contentTruncated };
}
// The whole response as it goes over the wire: what the budget bounds.
function responseChars(response) {
    return JSON.stringify(response).length;
}
function renderRecallResponse(recallResult, format, kept, cuts) {
    const total = (recallResult.results || []).length;
    const omitted = total - kept.length;
    const envelope = buildStructuredEnvelope(recallResult, kept.length);
    for (const field of cuts.omittedFields) {
        omitEnvelopeField(envelope, field);
    }
    const truncated = omitted > 0 || cuts.omittedFields.length > 0 || cuts.compactedResults > 0;
    const structuredContent = {
        results: kept.map((entry) => entry.structuredItem),
        ...envelope,
        ...(truncated
            ? {
                truncation: {
                    applied: true,
                    omitted_results: omitted,
                    ...(cuts.omittedFields.length > 0 ? { omitted_fields: cuts.omittedFields } : {}),
                    ...(cuts.compactedResults > 0 ? { compacted_results: cuts.compactedResults } : {}),
                    reason: 'response_token_budget',
                },
            }
            : {}),
    };
    if (total === 0) {
        return {
            content: [
                {
                    type: 'text',
                    text: 'No memories found matching your query.',
                },
            ],
            structuredContent,
        };
    }
    if (format === 'json') {
        return {
            content: [
                {
                    type: 'text',
                    text: JSON.stringify(structuredContent, null, 2),
                },
            ],
            structuredContent,
        };
    }
    const notes = buildNotes(envelope);
    const trailerParts = [];
    if (omitted > 0) {
        trailerParts.push(`Response budget: showing ${kept.length} of ${total} results; ${omitted} omitted.`);
    }
    if (cuts.omittedFields.length > 0) {
        trailerParts.push(`Response budget: omitted ${cuts.omittedFields.join(', ')}.`);
    }
    if (kept.some((entry) => entry.contentTruncated)) {
        trailerParts.push('Content shown as previews — fetch full records with recall_memory({ memory_id: "<id>" }).');
    }
    if (format === 'items') {
        const itemBlocks = kept.map((entry) => ({
            type: 'text',
            text: entry.textBlock,
        }));
        // items has no header, so its notes ride in the trailing block, after the
        // per-memory blocks, which keep their one-to-one order with `results`.
        const itemsTrailerParts = notes.length > 0 ? [`Notes: ${notes.join('; ')}.`, ...trailerParts] : trailerParts;
        if (itemsTrailerParts.length > 0) {
            itemBlocks.push({ type: 'text', text: `[${itemsTrailerParts.join(' ')}]` });
        }
        return {
            content: itemBlocks,
            structuredContent,
        };
    }
    const notesSuffix = notes.length > 0 ? ` (${notes.join('; ')})` : '';
    const showingSuffix = omitted > 0 ? ` (showing ${kept.length})` : '';
    const joinedBlocks = kept.map((entry) => entry.textBlock).join('\n\n');
    const trailer = trailerParts.length > 0 ? `\n\n[${trailerParts.join(' ')}]` : '';
    return {
        content: [
            {
                type: 'text',
                text: `Found ${total} memories${showingSuffix}${notesSuffix}:\n\n${joinedBlocks}${trailer}`,
            },
        ],
        structuredContent,
    };
}
export async function buildRecallMemoryResponse(client, recallArgs, options) {
    const recallResult = await client.recallMemory(recallArgs, options);
    const results = recallResult.results || [];
    const format = recallArgs.format || 'text';
    const isRichFormat = format === 'detailed' || format === 'json';
    const isIdFetch = recallResult.mode === 'id_fetch' || Boolean(recallArgs.memory_id);
    // json keeps raw per-field passthrough; id fetches are never truncated.
    const budgeted = !isIdFetch && format !== 'json';
    const keepScoreComponents = format === 'json' || isIdFetch;
    const perItem = results.map((item, index) => buildItemOutput(item, index, format, isRichFormat, budgeted, keepScoreComponents));
    const cuts = { omittedFields: [], compactedResults: 0 };
    if (isIdFetch) {
        return renderRecallResponse(recallResult, format, perItem, cuts);
    }
    const tokenBudget = resolveTokenBudget();
    const budgetChars = tokenBudget * RECALL_CHARS_PER_TOKEN;
    const render = (kept) => renderRecallResponse(recallResult, format, kept, cuts);
    // 1. Everything but the results must fit on its own: drop diagnostics until it does.
    const probe = buildStructuredEnvelope(recallResult, 0);
    for (const field of ENVELOPE_DROP_ORDER) {
        if (responseChars(render([])) <= budgetChars)
            break;
        if (omitEnvelopeField(probe, field)) {
            cuts.omittedFields.push(field);
        }
    }
    // What is left (counts, mode, paging, the header) is the smallest response there is.
    // A budget below it is misconfigured: say so rather than break the bound.
    const emptyChars = responseChars(render([]));
    if (emptyChars > budgetChars) {
        throw new Error(`recall_memory: AUTOMEM_RECALL_TOKEN_BUDGET=${tokenBudget} is too small for even an empty recall response (about ${Math.ceil(emptyChars / RECALL_CHARS_PER_TOKEN)} tokens); raise it`);
    }
    // 2. Results in rank order while the whole response fits. The per-item costs are
    // estimates (headers and counts change with what is kept), so the assembled
    // response is measured and trimmed from the tail until it really fits.
    const kept = [];
    let used = emptyChars;
    for (const entry of perItem) {
        if (used + entry.cost > budgetChars) {
            // Near the edge the estimate runs high (it still counts the truncation notes
            // that go away once everything fits), so measure the real candidate first.
            const exact = responseChars(render([...kept, entry]));
            if (exact > budgetChars)
                break;
            kept.push(entry);
            used = exact;
            continue;
        }
        kept.push(entry);
        used += entry.cost;
    }
    let response = render(kept);
    while (kept.length > 0 && responseChars(response) > budgetChars) {
        kept.pop();
        response = render(kept);
    }
    // 3. A json result too large to show whole falls back to the compact shape
    // (preview, metadata keys, relation stubs) rather than leaving nothing: the
    // caller still gets its id and can fetch the full record with memory_id.
    if (kept.length === 0 && results.length > 0 && format === 'json') {
        const compact = buildItemOutput(results[0], 0, format, true, true, false);
        cuts.compactedResults = 1;
        const compacted = render([compact]);
        if (responseChars(compacted) <= budgetChars) {
            kept.push(compact);
            response = compacted;
        }
        else {
            // `response` is still step 2's empty render, made before this flag was set.
            cuts.compactedResults = 0;
        }
    }
    // An enumeration page that shows nothing would send a pager back to the same
    // offset forever, so refuse it with what the caller can do instead.
    if (kept.length === 0 && results.length > 0 && recallResult.mode === 'enumeration') {
        throw new Error(`recall_memory: the record at offset ${recallResult.offset ?? 0} does not fit the response budget (AUTOMEM_RECALL_TOKEN_BUDGET=${tokenBudget}); fetch it with recall_memory({ memory_id: "${results[0].memory.memory_id}" }) or raise the budget`);
    }
    return response;
}

// Ported from mcp-automem 0.19.3; the parity guard compares the published surface.
const RECALL_MEMORY_TOOL = {
    name: 'recall_memory',
    title: 'Recall Memory',
    description: `Recall memories from AutoMem in one of three modes. The mode is selected by which params you pass.

**Mode 1 — ID fetch:** pass \`memory_id\` to retrieve a single memory by ID. All other params are ignored. Routes to GET /memory/{id} and updates last_accessed.

**Mode 2 — Tag enumeration:** pass \`tags\` + \`exhaustive: true\` for paginated exact-match listing (NOT ranked retrieval). Use this for cleanup/audit workflows where ranked retrieval silently undercounts large tag sets. Pair with \`limit\` (≤200) and \`offset\`. Returns \`has_more\`/\`limit\`/\`offset\` page metadata; next page at \`next_offset\`. Tag matching is exact, case-insensitive, any-of mode — \`tag_match: "prefix"\` and \`tag_mode: "all"\` are rejected in this mode.

**Mode 3 — Ranked retrieval (default):** hybrid search across vector, keyword, tags, recency, and optional graph expansion. The primary tool for finding relevant context. By default, ranked recall requests current active memories only; set \`current_only: false\` for audits.

**When to use ranked (mode 3):**
- At conversation start: recall context about the current project/topic
- Before making decisions: check for past decisions on similar topics
- When debugging: search for similar past errors and their solutions
- For complex questions: use \`expand_entities\` for multi-hop reasoning

**When to use enumeration (mode 2):** when you need to know *how many* memories carry a tag, or to walk all of them for cleanup/migration. Ranked recall ignores low-importance hits — enumeration does not.

**Examples:**
- recall_memory({ query: "database architecture decisions", tags: ["my-project"], limit: 5 })
- recall_memory({ memory_id: "8f3a2c1e-5b7d-4e9a-a1c3-2d4f6b8e0a91" })  // Mode 1
- recall_memory({ tags: ["benchmark-test"], exhaustive: true, limit: 50 })  // Mode 2 (add offset for later pages)
- recall_memory({ query: "auth", exclude_tags: ["deprecated"] })  // Mode 3 with exclusion
- recall_memory({ query: "What is Sarah's sister's job?", expand_entities: true })  // Mode 3 multi-hop`,
    annotations: {
        title: 'Recall Memory',
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: false,
    },
    _meta: { 'anthropic/alwaysLoad': true },
    inputSchema: {
        type: 'object',
        properties: {
            memory_id: {
                type: 'string',
                description: 'ID fetch mode: returns this one memory and ignores every other param.',
            },
            exhaustive: {
                type: 'boolean',
                description: 'Tag enumeration mode: requires `tags`; exact any-of match, `limit` ≤200, pages with `offset`. Rejects `tag_match: "prefix"` and `tag_mode: "all"`.',
            },
            exclude_tags: {
                type: 'array',
                items: { type: 'string' },
                description: 'Ranked-mode only. Any match excludes.',
            },
            query: {
                type: 'string',
                description: 'Natural-language search query.',
            },
            queries: {
                type: 'array',
                items: { type: 'string' },
                description: 'Several queries; results are deduplicated.',
            },
            embedding: {
                type: 'array',
                items: { type: 'number' },
                description: 'Vector for direct similarity search.',
            },
            limit: {
                type: 'integer',
                minimum: 1,
                maximum: 200,
                description: 'Defaults to 5 in ranked mode and 20 in enumeration mode. Ranked is clamped to ~50 server-side.',
            },
            time_query: {
                type: 'string',
                description: 'e.g. "today", "last week", "last 30 days"',
            },
            start: {
                type: 'string',
                description: 'ISO lower bound (alternative to time_query)',
            },
            end: {
                type: 'string',
                description: 'ISO upper bound',
            },
            tags: {
                type: 'array',
                items: { type: 'string' },
                description: 'Filter by tags, e.g. the project slug.',
            },
            tag_mode: {
                type: 'string',
                enum: ['any', 'all'],
                description: 'Default "any".',
            },
            tag_match: {
                type: 'string',
                enum: ['exact', 'prefix'],
                description: '"prefix" (ranked default) also matches child tags split at ":" or "/" (`auth` matches `auth:login`); it does not match across hyphens. "exact" matches whole tags. Enumeration mode is always exact.',
            },
            expand_entities: {
                type: 'boolean',
                description: 'Multi-hop: also recall memories about entities in the seed results.',
            },
            expand_relations: {
                type: 'boolean',
                description: 'Follow graph relations from seed results.',
            },
            expand_respect_tags: {
                type: 'boolean',
                description: 'Ranked-mode only. Keep graph/entity expansion inside the tag scope.',
            },
            auto_decompose: {
                type: 'boolean',
                description: 'Add searches for entities and topics extracted from the query.',
            },
            expansion_limit: {
                type: 'integer',
                minimum: 1,
                maximum: 500,
                default: 25,
                description: 'Max expanded memories in total.',
            },
            relation_limit: {
                type: 'integer',
                minimum: 1,
                maximum: 200,
                default: 5,
                description: 'Max relations followed per seed.',
            },
            expand_min_importance: {
                type: 'number',
                minimum: 0,
                maximum: 1,
                description: 'Drop expanded results below this importance; seeds are never filtered.',
            },
            expand_min_strength: {
                type: 'number',
                minimum: 0,
                maximum: 1,
                description: 'Follow only relations at least this strong. Not used by entity expansion.',
            },
            current_only: {
                type: 'boolean',
                default: true,
                description: 'Ranked-mode only. Hide archived, not-yet-valid, expired, invalidated or superseded memories.',
            },
            state_debug: {
                type: 'boolean',
                default: false,
                description: 'Ranked-mode only. Add suppression IDs and reasons to `state_filter`.',
            },
            state_mode: {
                type: 'string',
                enum: ['current', 'history'],
                description: 'Ranked-mode only. "history" includes superseded/invalidated memories. Prefer over current_only.',
            },
            recency_bias: {
                type: 'string',
                enum: ['auto', 'on', 'off'],
                description: 'Ranked-mode only. "auto" lets the service decide.',
            },
            scope_fallback: {
                type: 'boolean',
                description: 'Ranked-mode only. Fill from outside the tag scope when scoped evidence is weak.',
            },
            min_score: {
                type: 'number',
                minimum: 0,
                maximum: 1,
                description: 'Ranked-mode only. Minimum final score.',
            },
            adaptive_floor: {
                type: 'boolean',
                description: "Ranked-mode only. Apply the service's adaptive score floor.",
            },
            context: {
                type: 'string',
                description: 'Context label; boosts matching preferences.',
            },
            language: {
                type: 'string',
                description: 'Programming language; boosts language-specific memories.',
            },
            active_path: {
                type: 'string',
                description: 'Current file path, for language detection.',
            },
            context_tags: {
                type: 'array',
                items: { type: 'string' },
                description: 'Tags to boost.',
            },
            context_types: {
                type: 'array',
                items: { type: 'string' },
                description: 'Memory types to boost.',
            },
            priority_ids: {
                type: 'array',
                items: { type: 'string' },
                description: 'Memory IDs to always include.',
            },
            per_query_limit: {
                type: 'integer',
                minimum: 1,
                maximum: 50,
                description: 'Per-query limit with `queries` (default 5).',
            },
            sort: {
                type: 'string',
                enum: ['score', 'time_desc', 'time_asc', 'updated_desc', 'updated_asc'],
                description: 'time_* for chronological recaps',
            },
            format: {
                type: 'string',
                enum: ['text', 'items', 'detailed', 'json'],
                default: 'text',
                description: 'text, items (one block per memory) and detailed (adds type, confidence, metadata keys, relation stubs) show a 400-char content preview; fetch the full record by memory_id. json returns full fields. Every format stays within the response token budget.',
            },
            offset: {
                type: 'integer',
                minimum: 0,
                description: 'Enumeration mode only (`exhaustive: true`). Ranked recall rejects it; raise `limit` instead.',
            },
        },
    },
    outputSchema: {
        type: 'object',
        properties: {
            count: { type: 'integer' },
            mode: { type: 'string', enum: ['ranked', 'enumeration', 'id_fetch'] },
            has_more: {
                type: 'boolean',
                description: 'Enumeration: more records exist; continue at `next_offset`.',
            },
            limit: {
                type: 'integer',
                description: 'Enumeration: page size. A budget-trimmed page shrinks `count` and `limit` to what was returned, so `offset + limit` still starts the next page.',
            },
            offset: { type: 'integer', description: 'Enumeration.' },
            next_offset: {
                type: 'integer',
                description: 'Enumeration, while `has_more`: the next page offset.',
            },
            results: {
                type: 'array',
                items: {
                    type: 'object',
                    properties: {
                        memory_id: { type: 'string' },
                        summary: { type: 'string', description: 'Stored summary; additive to content.' },
                        content: { type: 'string', description: 'A preview outside json and ID fetch.' },
                        content_truncated: {
                            type: 'boolean',
                            description: 'Content is a preview; fetch the full record by memory_id.',
                        },
                        content_chars: { type: 'integer', description: 'Full length when previewed.' },
                        tags: { type: 'array', items: { type: 'string' } },
                        importance: { type: 'number' },
                        final_score: { type: 'number' },
                        match_type: { type: 'string' },
                        created_at: { type: 'string' },
                        updated_at: { type: 'string' },
                        t_valid: { type: 'string', description: 'json and ID fetch only.' },
                        t_invalid: {
                            type: 'string',
                            description: 'json and ID fetch only; set when superseded.',
                        },
                        archived: { type: 'boolean', description: 'json and ID fetch only.' },
                        deduped_from: {
                            type: 'array',
                            items: { type: 'string' },
                            description: 'IDs merged into this result by multi-query dedup.',
                        },
                        outside_tag_scope: { type: 'boolean', description: 'Admitted by scope_fallback.' },
                        jit_enriched: { type: 'boolean' },
                        state_replaces: {
                            type: 'string',
                            description: 'ID of the suppressed memory this result replaced.',
                        },
                    },
                },
            },
            truncation: {
                type: 'object',
                description: 'Present when the response budget cut anything: applied, omitted_results, reason, omitted_fields (diagnostics dropped), compacted_results (json results shown compact).',
            },
            dedup_removed: { type: 'integer' },
            query: { type: 'string' },
            sort: { type: 'string' },
            exclude_tags: { type: 'array', items: { type: 'string' } },
            state_filter: {
                type: 'object',
                description: 'Counts; IDs and reasons only with state_debug.',
            },
            state_mode: { type: 'string', enum: ['current', 'history'] },
            tag_scope: { type: 'object' },
            scope_fallback: { type: 'boolean' },
            recency_bias: { type: 'string', enum: ['auto', 'on', 'off'] },
            score_filter: { type: 'object' },
            queries: { type: 'array', items: { type: 'string' } },
            vector_search: { type: 'object' },
            jit_enriched_count: { type: 'integer' },
            query_time_ms: { type: 'number' },
            entities: { type: 'array', items: { type: 'object' } },
        },
        required: ['count', 'results'],
    },
};

// Build a new MCP Server instance with AutoMem tool handlers
// What a read-only OAuth grant may use. Listed by name, so a tool added
// later stays out until someone puts it here.
const READ_ONLY_TOOLS = new Set(['recall_memory', 'check_database_health']);

export function buildMcpServer(client, { readOnly = false } = {}) {
  const server = new Server({ name: 'automem-mcp-sse', version: '0.1.0' }, { capabilities: { tools: {} } });

  // Authorable relationship types must stay in sync with automem/config.py AUTHORABLE_RELATIONS
  const RELATION_TYPES = [
    'RELATES_TO', 'LEADS_TO', 'OCCURRED_BEFORE',
    'PREFERS_OVER', 'EXEMPLIFIES', 'CONTRADICTS', 'REINFORCES', 'INVALIDATED_BY',
    'EVOLVED_INTO', 'DERIVED_FROM', 'PART_OF',
  ];

  const MEMORY_TYPES = ['Decision', 'Pattern', 'Preference', 'Style', 'Habit', 'Insight', 'Context'];

  const tools = [
    {
      name: 'store_memory',
      description: 'Store a memory with optional tags, importance, metadata, timestamps, and embedding',
      annotations: { readOnlyHint: false, destructiveHint: false },
      inputSchema: {
        type: 'object',
        properties: {
          content: { type: 'string', description: 'Memory content text' },
          type: { type: 'string', enum: MEMORY_TYPES, description: 'Memory type for classification' },
          confidence: { type: 'number', minimum: 0, maximum: 1, description: 'Classification confidence (0-1, default 0.9 when type provided)' },
          tags: { type: 'array', items: { type: 'string' }, description: 'Tags for categorization and filtering' },
          importance: { type: 'number', minimum: 0, maximum: 1, description: 'Importance score (0-1, default 0.5)' },
          metadata: { type: 'object', description: 'Arbitrary key-value metadata' },
          timestamp: { type: 'string', description: 'ISO 8601 creation timestamp (defaults to now)' },
          id: { type: 'string', description: 'Custom memory ID (auto-generated if omitted)' },
          t_valid: { type: 'string', description: 'ISO 8601 timestamp when the memory becomes valid' },
          t_invalid: { type: 'string', description: 'ISO 8601 timestamp when the memory expires' },
          embedding: { type: 'array', items: { type: 'number' }, description: 'Pre-computed embedding vector (auto-generated if omitted)' },
          updated_at: { type: 'string', description: 'ISO 8601 last-updated timestamp' },
          last_accessed: { type: 'string', description: 'ISO 8601 last-accessed timestamp' },
        },
        required: ['content']
      }
    },
    RECALL_MEMORY_TOOL,
    {
      name: 'associate_memories',
      description: 'Create one association or a batch of associations between memories',
      annotations: { readOnlyHint: false, destructiveHint: false },
      inputSchema: {
        type: 'object',
        properties: {
          memory1_id: { type: 'string', description: 'ID of the first memory (source)' },
          memory2_id: { type: 'string', description: 'ID of the second memory (target)' },
          type: {
            type: 'string',
            enum: RELATION_TYPES,
            description: 'Relationship type between the two memories',
          },
          strength: { type: 'number', minimum: 0, maximum: 1, description: 'Relationship strength (0-1)' },
          associations: {
            type: 'array',
            minItems: 1,
            maxItems: 500,
            description: 'Batch of associations to create. Each item uses memory1_id, memory2_id, type, and strength.',
            items: {
              type: 'object',
              properties: {
                memory1_id: { type: 'string', description: 'ID of the source memory' },
                memory2_id: { type: 'string', description: 'ID of the target memory' },
                type: {
                  type: 'string',
                  enum: RELATION_TYPES,
                  description: 'Relationship type between the two memories',
                },
                strength: {
                  type: 'number',
                  minimum: 0,
                  maximum: 1,
                  description: 'Relationship strength (0-1)',
                },
              },
              required: ['memory1_id', 'memory2_id', 'type', 'strength'],
              additionalProperties: true,
            },
          },
        },
        anyOf: [
          { required: ['memory1_id', 'memory2_id', 'type', 'strength'] },
          { required: ['associations'] },
        ],
        additionalProperties: true,
      }
    },
    {
      name: 'update_memory',
      description: 'Update an existing memory (content, tags, metadata, timestamps, importance, type, confidence)',
      annotations: { readOnlyHint: false, destructiveHint: false },
      inputSchema: {
        type: 'object',
        properties: {
          memory_id: { type: 'string', description: 'ID of the memory to update' },
          content: { type: 'string', description: 'Updated memory content' },
          type: { type: 'string', enum: MEMORY_TYPES, description: 'Updated memory type' },
          confidence: { type: 'number', minimum: 0, maximum: 1, description: 'Updated classification confidence (0-1)' },
          tags: { type: 'array', items: { type: 'string' }, description: 'Updated tags (replaces existing)' },
          importance: { type: 'number', minimum: 0, maximum: 1, description: 'Updated importance score (0-1)' },
          metadata: { type: 'object', description: 'Replaces the stored metadata object. To change one key, fetch the memory first and send the full object. Omit metadata to preserve it.' },
          timestamp: { type: 'string', description: 'Updated ISO 8601 creation timestamp' },
          embedding: { type: 'array', items: { type: 'number' }, description: 'Updated embedding vector' },
          updated_at: { type: 'string', description: 'ISO 8601 last-updated timestamp' },
          last_accessed: { type: 'string', description: 'ISO 8601 last-accessed timestamp' },
        },
        required: ['memory_id']
      }
    },
    {
      name: 'delete_memory',
      description: 'Delete a memory by ID',
      annotations: { readOnlyHint: false, destructiveHint: true },
      inputSchema: {
        type: 'object',
        properties: {
          memory_id: { type: 'string', description: 'ID of the memory to delete' },
        },
        required: ['memory_id']
      }
    },
    {
      name: 'check_database_health',
      description: 'Check AutoMem service health (FalkorDB, Qdrant, embedding provider)',
      annotations: { readOnlyHint: true, destructiveHint: false },
      inputSchema: { type: 'object', properties: {} }
    }
  ];

  const offered = readOnly ? tools.filter((tool) => READ_ONLY_TOOLS.has(tool.name)) : tools;
  server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: offered }));

  server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args } = request.params;
    const requestId = currentRequestId() ?? randomUUID();
    if (readOnly && !READ_ONLY_TOOLS.has(name)) {
      log('warn', 'tool_refused_read_only', { reqId: requestId, tool: String(name).slice(0, 64) });
      return {
        content: [{ type: 'text', text: 'This connection is read-only. Reconnect with read and write access to change memories.' }],
        isError: true,
      };
    }
    try {
      switch (name) {
        case 'store_memory': {
          const r = await client.storeMemory(args || {}, { requestId });
          return { content: [{ type: 'text', text: `Memory stored: ${r.memory_id}` }] };
        }
        case 'recall_memory': {
          return await buildRecallMemoryResponse(client, args || {}, { requestId });
        }
        case 'associate_memories': {
          const r = await client.associateMemories(args || {}, { requestId });
          return { content: [{ type: 'text', text: r.message }] };
        }
        case 'update_memory': {
          const r = await client.updateMemory(args || {}, { requestId });
          return { content: [{ type: 'text', text: `Updated ${r.memory_id}` }] };
        }
        case 'delete_memory': {
          const r = await client.deleteMemory(args || {}, { requestId });
          return { content: [{ type: 'text', text: `Deleted ${r.memory_id}` }] };
        }
        case 'check_database_health': {
          const r = await client.checkHealth({ requestId });
          return { content: [{ type: 'text', text: JSON.stringify(r) }] };
        }
        default:
          throw new Error(`Unknown tool: ${name}`);
      }
    } catch (e) {
      log('error', 'tool_request_failed', {
        reqId: requestId,
        tool: name,
        error: e?.message || String(e),
        status: e?.status,
        kind: e?.kind,
      });
      return { content: [{ type: 'text', text: formatToolError(e, requestId) }], isError: true };
    }
  });

  return server;
}

export function createApp({ fetchClientDocument } = {}) {
  const app = express();
  app.disable('x-powered-by');
  const trustProxyHops = readIntEnv('TRUST_PROXY_HOPS', 1);
  if (trustProxyHops > 0) app.set('trust proxy', trustProxyHops);
  app.use((req, res, next) => {
    res.set('X-Content-Type-Options', 'nosniff');
    res.set('X-Frame-Options', 'DENY');
    next();
  });
  app.use((req, res, next) => {
    const supplied = req.headers['x-request-id'];
    const requestId = typeof supplied === 'string' && REQUEST_ID_RE.test(supplied)
      ? supplied
      : randomUUID();
    req.requestId = requestId;
    res.set('X-Request-Id', requestId);
    next();
  });

  const upstreamEndpoint = () =>
    process.env.AUTOMEM_API_URL || process.env.AUTOMEM_ENDPOINT || 'http://127.0.0.1:8001';
  // Null unless MCP_OAUTH_SECRET is set. Header auth works either way.
  const oauth = createOAuth({
    env: process.env,
    log,
    verifyApiToken: createApiTokenVerifier(upstreamEndpoint),
    fetchClientDocument,
  });

  const hosts = allowedHostnames();
  if (oauth && !hosts.includes(oauth.host)) hosts.push(oauth.host);
  const allowedOrigins = csvEnv('MCP_ALLOWED_ORIGINS');
  const transportSecurity = {
    enableDnsRebindingProtection: true,
    ...(allowedOrigins.length ? { allowedOrigins } : {}),
  };
  app.use(hostHeaderValidation(hosts));
  app.use(originValidation(hosts, allowedOrigins, oauth?.origin));

  const rateWindowMs = Math.max(1, readIntEnv('RATE_LIMIT_WINDOW_MS', DEFAULT_RATE_LIMIT_WINDOW_MS));
  const readyLimiter = makeRateLimiter(rateWindowMs, Math.max(1, readIntEnv('RATE_LIMIT_READY_MAX', 30)));
  const sseLimiter = makeRateLimiter(rateWindowMs, Math.max(1, readIntEnv('RATE_LIMIT_SSE_MAX', 20)));
  app.use(makeRateLimiter(rateWindowMs, Math.max(1, readIntEnv('RATE_LIMIT_MAX', 300))));
  app.use(express.json({ limit: process.env.JSON_BODY_LIMIT || DEFAULT_JSON_BODY_LIMIT }));

  // Expose Mcp-Session-Id header for browser-based clients
  app.use((req, res, next) => {
    res.set('Access-Control-Expose-Headers', 'Mcp-Session-Id');
    next();
  });

  if (oauth) {
    oauth.mount(app, {
      signInLimiter: makeRateLimiter(rateWindowMs, Math.max(1, readIntEnv('RATE_LIMIT_OAUTH_SIGNIN_MAX', 10))),
    });
    log('info', 'oauth_enabled', { issuer: oauth.origin });
  }

  // In-memory session store for legacy SSE only.
  const sessions = new Map();
  const maxSseSessions = Math.max(1, readIntEnv('MAX_SSE_SESSIONS', DEFAULT_MAX_SSE_SESSIONS));
  const readyCacheTtlMs = readIntEnv('READY_CACHE_TTL_MS', DEFAULT_READY_CACHE_TTL_MS);

  // Sweep abandoned SSE sessions every 5 minutes (1-hour idle TTL).
  // A quiet but connected stream is still live; disconnects clean up immediately.
  const SESSION_TTL_MS = 60 * 60 * 1000;
  const sessionSweep = setInterval(() => {
    const now = Date.now();
    for (const [sid, session] of sessions.entries()) {
      const connected = session.res && !session.res.writableEnded && !session.res.destroyed;
      if (session.type === 'sse' && !connected && now - session.lastAccess > SESSION_TTL_MS) {
        log('info', 'mcp_session_swept', { sessionId: sid, transport: 'sse' });
        // Delete first so transport.onclose guard (sessions.has) becomes a no-op
        sessions.delete(sid);
        clearInterval(session.heartbeat);
        // close() returns a Promise — catch async rejections to avoid unhandled rejection crashes
        if (session.transport) {
          Promise.resolve(session.transport.close()).catch(() => {});
        }
        if (session.server) {
          Promise.resolve(session.server.close()).catch(() => {});
        }
        session.eventStore?.removeStream(sid);
        session.eventStore?.stopCleanup();
      }
    }
  }, 5 * 60 * 1000);
  sessionSweep.unref?.();

  const healthState = {
    checked_at: null,
    status: 'starting',
    upstream: 'unknown',
    details: null,
    error: null,
    probedAt: null,
  };
  let healthProbePromise = null;

  async function probeUpstreamHealth(trigger = 'request') {
    if (healthProbePromise) return healthProbePromise;

    healthProbePromise = (async () => {
      const endpoint = upstreamEndpoint();
      const requestId = `health-${randomUUID()}`;

      // Upstream /health is exempt from API auth, so the probe must not send a
      // service token. The bridge does not keep AUTOMEM_API_TOKEN at all.
      try {
        const client = new BridgeAutoMemClient({ endpoint, log, requestId: () => requestId });
        // The package reports a failed check as a result; it never throws.
        const result = await client.checkHealth();
        if (result.status === 'error') {
          throw new Error(result.error || 'AutoMem health check failed');
        }

        healthState.checked_at = new Date().toISOString();
        healthState.status = result?.status === 'healthy' ? 'healthy' : 'degraded';
        healthState.upstream = 'reachable';
        healthState.details = result;
        healthState.error = null;
        log('info', 'health_probe_ok', {
          reqId: requestId,
          trigger,
          upstreamStatus: result?.status || 'unknown',
        });
      } catch (error) {
        healthState.checked_at = new Date().toISOString();
        healthState.status = 'degraded';
        healthState.upstream = 'unreachable';
        healthState.details = null;
        healthState.error = error?.message || String(error);
        log('warn', 'health_probe_failed', { reqId: requestId, trigger, error: healthState.error });
      }

      healthState.probedAt = Date.now();
      return healthState;
    })();

    try {
      return await healthProbePromise;
    } finally {
      healthProbePromise = null;
    }
  }

  const healthProbeTimer = setInterval(() => {
    void probeUpstreamHealth('interval');
  }, readIntEnv('HEALTH_PROBE_INTERVAL_MS', DEFAULT_HEALTH_PROBE_INTERVAL_MS));
  healthProbeTimer.unref?.();
  void probeUpstreamHealth('startup');

  function publicProbeStatus() {
    return healthState.status === 'healthy' ? 'ok' : 'degraded';
  }

  // Liveness probe: 200 whenever this process can serve HTTP. The body is only
  // ok or degraded — upstream DB details stay in the server log.
  // For strict upstream-gated readiness, point your orchestrator at /ready.
  app.get('/health', async (req, res) => {
    if (!healthState.checked_at) {
      void probeUpstreamHealth('request');
    }

    res.status(200).json({ status: publicProbeStatus() });
  });

  // Readiness probe: 200 iff upstream is healthy, 503 otherwise.
  // Not recommended as Railway's healthcheckPath for this bridge.
  app.get('/ready', readyLimiter, async (req, res) => {
    const fresh = typeof healthState.probedAt === 'number'
      && Date.now() - healthState.probedAt < readyCacheTtlMs;
    if (!fresh) {
      await probeUpstreamHealth('request');
    }

    const status = publicProbeStatus();
    res.status(status === 'ok' ? 200 : 503).json({ status });
  });

// Helper: validate and extract token from request headers only.
/**
 * Resolve the API token from headers.
 * Order: Bearer Authorization -> X-API-Key / X-API-Token.
 * Query-string tokens are ignored so they cannot land in access logs or Referer.
 */
function getAuthToken(req) {
  const normalize = (v) => (typeof v === 'string' ? v.trim() : undefined);
  const auth = normalize(req.headers['authorization'] || '');
  const m = auth ? auth.match(/^Bearer\s+(.+)$/i) : null;
  const bearer = m ? normalize(m[1]) : undefined;
  const headerKey = normalize(req.headers['x-api-key'] || req.headers['x-api-token']);
  return bearer || headerKey;
}

const MISSING_TOKEN_MESSAGE = 'Missing API token (use Authorization: Bearer or X-API-Key)';
const URL_TOKEN_NAMES = ['api_key', 'apiKey', 'api_token', 'apiToken', 'token', 'access_token'];

// Says why an old "token in the URL" connector stopped working. Only the
// parameter's presence is checked; its value is never read.
function missingTokenMessage(req) {
  if (!URL_TOKEN_NAMES.some((name) => req.query?.[name] !== undefined)) return MISSING_TOKEN_MESSAGE;
  return oauth
    ? 'Tokens in the URL are not accepted. Remove the token from the connector URL, then sign in when your app asks, or send the token in an Authorization: Bearer or X-API-Key header.'
    : 'Tokens in the URL are not accepted. Remove the token from the connector URL and send it in an Authorization: Bearer or X-API-Key header.';
}

/**
 * Works out which AutoMem API token a /mcp request acts with.
 * A bridge-issued OAuth access token carries the API token sealed inside it.
 * Any other header token is the API token itself and is passed through.
 * Returns { apiKey } or { status, body, challenge } for a refusal.
 */
function resolveCaller(req) {
  const token = getAuthToken(req);
  if (!token) {
    return { status: 401, body: { error: missingTokenMessage(req) }, challenge: oauth?.challenge() };
  }
  if (!oauth?.isIssuedToken(token)) return { apiKey: token };

  const caller = oauth.verifyAccessToken(token);
  if (!caller) {
    return {
      status: 401,
      body: { error: 'invalid_token', error_description: 'Access token is invalid, expired or revoked' },
      challenge: oauth.challenge('invalid_token'),
    };
  }
  return { apiKey: caller.apiKey, readOnly: caller.readOnly };
}

// Streamable HTTP endpoint (MCP 2025-03-26 protocol)
  app.all('/mcp', async (req, res) => {
    log('info', 'mcp_request', { reqId: req.requestId, method: req.method, path: req.path });
    res.set('X-Accel-Buffering', 'no');
    res.set('Cache-Control', 'no-cache, no-transform');

    try {
      const sessionId = req.headers['mcp-session-id'];
      if (sessionId) {
        log('info', 'mcp_session_header_ignored', {
          reqId: req.requestId,
          method: req.method,
          path: req.path,
          sessionId,
        });
      }

      const caller = resolveCaller(req);
      if (!caller.apiKey) {
        if (caller.challenge) res.set('WWW-Authenticate', caller.challenge);
        return res.status(caller.status).json(caller.body);
      }

      const client = new AutoMemClient({ endpoint: upstreamEndpoint(), apiKey: caller.apiKey });
      const server = buildMcpServer(client, { readOnly: caller.readOnly === true });
      const transport = new StreamableHTTPServerTransport({
        sessionIdGenerator: undefined,
        enableJsonResponse: true,
        ...transportSecurity,
      });

      res.on('close', () => {
        Promise.resolve(transport.close()).catch(() => {});
      });

      await server.connect(transport);
      await requestContext.run({ requestId: req.requestId }, () =>
        transport.handleRequest(req, res, req.body));
    } catch (e) {
      log('error', 'mcp_request_failed', {
        reqId: req.requestId,
        method: req.method,
        path: req.path,
        error: e?.message || String(e),
      });
      if (!res.headersSent) {
        res.status(500).json({
          jsonrpc: '2.0',
          error: { code: -32603, message: `Internal server error (request_id: ${req.requestId})` },
          id: null
        });
      }
    }
  });

// SSE endpoint (deprecated HTTP+SSE protocol 2024-11-05)
  app.get('/mcp/sse', sseLimiter, async (req, res) => {
  try {
    const endpoint = upstreamEndpoint();
    const token = getAuthToken(req);
    if (!endpoint) return res.status(500).json({ error: 'AUTOMEM_API_URL not configured' });
    if (!token) return res.status(401).json({ error: missingTokenMessage(req) });
    // OAuth tokens are issued for /mcp. Here one would only be forwarded to
    // AutoMem as if it were an API token, so refuse it by name.
    if (oauth?.isIssuedToken(token)) {
      return res.status(401).json({ error: 'OAuth access tokens are accepted on /mcp only' });
    }
    if (sessions.size >= maxSseSessions) {
      return res.status(503).json({ error: 'SSE session limit reached', request_id: req.requestId });
    }

    const client = new AutoMemClient({ endpoint, apiKey: token });
    const server = buildMcpServer(client);
    // Help with proxy buffering before SSE headers are written
    res.set('X-Accel-Buffering', 'no');
    res.set('Cache-Control', 'no-cache, no-transform');
    const transport = new SSEServerTransport('/mcp/messages', res, transportSecurity);
    await server.connect(transport);

    // Prepare session and lifecycle BEFORE sending the endpoint event to avoid race
    const heartbeat = setInterval(() => {
      try { res.write(': ping\n\n'); } catch (_) { /* ignore */ }
    }, 20000);
    res.on('close', () => {
      clearInterval(heartbeat);
      sessions.delete(transport.sessionId);
    });
    sessions.set(transport.sessionId, {
      transport,
      server,
      res,
      heartbeat,
      type: 'sse',
      lastAccess: Date.now(),
      tokenHash: hashAuthToken(token),
    });
    log('info', 'mcp_session_initialized', { reqId: req.requestId, sessionId: transport.sessionId, transport: 'sse' });

    // Server.connect() starts the SSE transport in current MCP SDK versions.
  } catch (e) {
    log('error', 'mcp_sse_failed', { reqId: req.requestId, error: e?.message || String(e) });
    try { res.status(500).json({ error: 'Internal server error', request_id: req.requestId }); } catch (_) { /* ignore */ }
  }
  });

// Message POST endpoint
  app.post('/mcp/messages', async (req, res) => {
  const sessionId = req.query.sessionId;
  if (!sessionId || typeof sessionId !== 'string') return res.status(400).send('Missing sessionId');
  const s = sessions.get(sessionId);
  if (!s) {
    log('warn', 'mcp_unknown_session', { reqId: req.requestId, sessionId });
    return res.status(404).send('Session not found');
  }
  if (!authTokenMatches(getAuthToken(req), s.tokenHash)) {
    return res.status(401).json({ error: 'Unauthorized', request_id: req.requestId });
  }
  s.lastAccess = Date.now();
  try {
    await requestContext.run({ requestId: req.requestId }, () =>
      s.transport.handlePostMessage(req, res, req.body));
  } catch (e) {
    log('error', 'mcp_message_failed', { reqId: req.requestId, sessionId, error: e?.message || String(e) });
    try { res.status(400).json({ error: 'Bad request', request_id: req.requestId }); } catch (_) { /* ignore */ }
  }
  });

  app.use((err, req, res, next) => {
    if (err?.status === 413 || err?.type === 'entity.too.large') {
      res.status(413).json({ error: 'Payload too large', request_id: req.requestId });
      return;
    }
    next(err);
  });

  return app;
}

const port = process.env.PORT || 8080;

// Avoid side effects on import (tests/tools may import this module).
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const app = createApp();
  app.listen(port, () => {
    log('info', 'mcp_bridge_listening', { port });
  });
}
