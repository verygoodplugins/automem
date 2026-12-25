// MCP server that bridges to AutoMem HTTP API
// Supports both Streamable HTTP (2025-03-26) and deprecated SSE (2024-11-05) transports
// Exposes:
//   ALL  /mcp           -> Streamable HTTP (POST to init, GET/POST/DELETE with Mcp-Session-Id)
//   GET  /mcp/sse       -> SSE stream (deprecated, clients POST JSON-RPC to /mcp/messages)
//   POST /mcp/messages  -> Accepts JSON-RPC messages for SSE sessions
//   GET  /health        -> Health probe

import express from 'express';
import { rateLimit } from 'express-rate-limit';
import { hostHeaderValidation } from '@modelcontextprotocol/sdk/server/middleware/hostHeaderValidation.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { createAutoMemMcpServer, tools } from '@verygoodplugins/mcp-automem/dist/mcp-surface.js';
import { AsyncLocalStorage } from 'node:async_hooks';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { guardClient, offeredTools } from './grants.js';
import { createApiTokenVerifier, createOAuth } from './oauth.js';
import { BridgeAutoMemClient, readIntEnv } from './upstream.js';

const { version } = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8'));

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

const REQUEST_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;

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

// Builds an MCP server for one caller. The tools, their instructions and their
// output come from the shared package; the bridge decides what the caller may use.
export function buildMcpServer(client, { readOnly = false } = {}) {
  const server = createAutoMemMcpServer({
    client: guardClient(client, { readOnly, log, requestId: currentRequestId }),
    name: 'automem-mcp-sse',
    version,
    requestIdProvider: currentRequestId,
  });
  if (readOnly) {
    server.setRequestHandler(ListToolsRequestSchema, async () => ({
      tools: offeredTools(tools, { readOnly }),
    }));
  }
  return server;
}

// MCP lets a client leave out `arguments`; the package reads them without checking.
function withDefaultArguments(body) {
  if (Array.isArray(body)) return body.map(withDefaultArguments);
  const params = body?.method === 'tools/call' ? body.params : undefined;
  if (!params || typeof params !== 'object' || params.arguments !== undefined) return body;
  return { ...body, params: { ...params, arguments: {} } };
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

      const client = new BridgeAutoMemClient({
        endpoint: upstreamEndpoint(),
        apiKey: caller.apiKey,
        log,
        requestId: currentRequestId,
      });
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
        transport.handleRequest(req, res, withDefaultArguments(req.body)));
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

    const client = new BridgeAutoMemClient({ endpoint, apiKey: token, log, requestId: currentRequestId });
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
      s.transport.handlePostMessage(req, res, withDefaultArguments(req.body)));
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
