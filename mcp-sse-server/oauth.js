// OAuth 2.1 authorization server for the AutoMem MCP bridge.
//
// Clients that cannot send a static header (ChatGPT, Grok Bot) and clients
// that prefer OAuth (Claude) discover these endpoints from the 401 on /mcp.
// The owner signs in once by pasting the AutoMem API token; the bridge checks
// it against the API and hands the client its own tokens.
//
// Nothing is stored. Every value the bridge issues (client ids, sign-in
// tickets, codes, access and refresh tokens) is an AES-256-GCM envelope keyed
// from MCP_OAUTH_SECRET. The envelope carries the API token encrypted, so the
// client never sees it and the bridge still holds no upstream credential at
// rest: a request with no valid envelope has nothing to fall back to.
//
// The SDK handlers imported below are the only SDK v1 auth surface used here.

import express from 'express';
import { createCipheriv, createDecipheriv, createHash, createHmac, hkdfSync, randomBytes, randomUUID } from 'node:crypto';
import { authorizationHandler } from '@modelcontextprotocol/sdk/server/auth/handlers/authorize.js';
import { metadataHandler } from '@modelcontextprotocol/sdk/server/auth/handlers/metadata.js';
import { clientRegistrationHandler } from '@modelcontextprotocol/sdk/server/auth/handlers/register.js';
import { revocationHandler } from '@modelcontextprotocol/sdk/server/auth/handlers/revoke.js';
import { tokenHandler } from '@modelcontextprotocol/sdk/server/auth/handlers/token.js';
import {
  InvalidClientMetadataError,
  InvalidGrantError,
  InvalidTargetError,
  ServerError,
} from '@modelcontextprotocol/sdk/server/auth/errors.js';
import { createClientMetadataResolver, parseClientIdUrl } from './client-metadata.js';

const MIN_SECRET_LENGTH = 32;
const TICKET_TTL_MS = 10 * 60 * 1000;
const CODE_TTL_MS = 60 * 1000;
const DEFAULT_ACCESS_TTL_SECONDS = 60 * 60;
const DEFAULT_REFRESH_TTL_DAYS = 90;
const DAY_MS = 24 * 60 * 60 * 1000;
const VERIFY_TIMEOUT_MS = 8000;
const MAX_REDIRECT_URIS = 10;
const MAX_REDIRECT_URI_LENGTH = 512;
const MAX_CLIENT_NAME_LENGTH = 100;
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]']);
// Schemes a redirect must never use: they run script, read local files, or
// are not navigations at all. App schemes such as cursor:// stay allowed.
const BLOCKED_REDIRECT_SCHEMES = new Set([
  'javascript:', 'data:', 'vbscript:', 'file:', 'blob:', 'about:', 'ftp:', 'ws:', 'wss:',
]);
// A tag nothing carries: the probe reads no memories and writes none.
const PROBE_PATH = 'memory/by-tag?tags=automem-oauth-signin-probe&limit=1';

// Each kind of envelope has its own key and prefix, so one kind can never be
// replayed as another.
const KIND = {
  client: { prefix: 'amci_', purpose: 'client-id' },
  ticket: { prefix: 'amtk_', purpose: 'signin-ticket' },
  code: { prefix: 'amac_', purpose: 'authorization-code' },
  access: { prefix: 'amat_', purpose: 'access-token' },
  refresh: { prefix: 'amrt_', purpose: 'refresh-token' },
};

const ISSUED_PREFIXES = Object.values(KIND).map((kind) => kind.prefix);

function csv(value) {
  return (value || '').split(',').map((part) => part.trim()).filter(Boolean);
}

function positiveInt(value, fallback, minimum) {
  const parsed = Number.parseInt(value || '', 10);
  return Number.isFinite(parsed) && parsed >= minimum ? parsed : fallback;
}

function parseNotBefore(value) {
  const raw = (value || '').trim();
  if (!raw) return 0;
  if (/^\d+$/.test(raw)) {
    const number = Number(raw);
    return raw.length >= 13 ? number : number * 1000;
  }
  const parsed = Date.parse(raw);
  if (Number.isNaN(parsed)) {
    throw new Error('MCP_OAUTH_NOT_BEFORE must be an ISO 8601 time or a Unix timestamp');
  }
  return parsed;
}

function parsePublicUrl(raw) {
  let url;
  try {
    url = new URL(raw);
  } catch {
    throw new Error('MCP_PUBLIC_URL must be a full URL such as https://memory.example.com');
  }
  if (url.protocol !== 'https:' && !(url.protocol === 'http:' && LOOPBACK_HOSTS.has(url.hostname))) {
    throw new Error('MCP_PUBLIC_URL must use https (http is allowed for localhost only)');
  }
  return url;
}

/**
 * Reads the OAuth settings. Returns null when OAuth is off. Throws on a
 * setting that is present but unusable, so a typo fails the deploy instead of
 * quietly weakening or disabling a control.
 */
export function resolveOAuthConfig(env, log) {
  const secret = (env.MCP_OAUTH_SECRET || '').trim();
  if (!secret) return null;
  if (secret.length < MIN_SECRET_LENGTH) {
    throw new Error(`MCP_OAUTH_SECRET must be at least ${MIN_SECRET_LENGTH} characters`);
  }
  const notBefore = parseNotBefore(env.MCP_OAUTH_NOT_BEFORE);

  const railwayDomain = (env.RAILWAY_PUBLIC_DOMAIN || '').trim();
  const rawUrl = (env.MCP_PUBLIC_URL || '').trim() || (railwayDomain ? `https://${railwayDomain}` : '');
  if (!rawUrl) {
    // A service with no public domain cannot be reached by an OAuth client
    // anyway. Header auth keeps working until it gets one.
    log('warn', 'oauth_disabled', {
      reason: 'MCP_OAUTH_SECRET is set but there is no public URL; set MCP_PUBLIC_URL or give the service a domain',
    });
    return null;
  }
  const publicUrl = parsePublicUrl(rawUrl);

  return {
    secret,
    notBefore,
    origin: publicUrl.origin,
    host: publicUrl.hostname,
    issuer: `${publicUrl.origin}/`,
    resource: `${publicUrl.origin}/mcp`,
    accessTtlMs: positiveInt(env.MCP_OAUTH_ACCESS_TTL_SECONDS, DEFAULT_ACCESS_TTL_SECONDS, 60) * 1000,
    refreshTtlMs: positiveInt(env.MCP_OAUTH_REFRESH_TTL_DAYS, DEFAULT_REFRESH_TTL_DAYS, 1) * DAY_MS,
    revokedGrants: csv(env.MCP_OAUTH_REVOKED_GRANTS),
  };
}

function createSealer(secret) {
  const keys = new Map();
  const keyFor = (purpose) => {
    let key = keys.get(purpose);
    if (!key) {
      key = Buffer.from(hkdfSync('sha256', secret, 'automem-mcp-oauth/v1', purpose, 32));
      keys.set(purpose, key);
    }
    return key;
  };

  return {
    seal(kind, payload) {
      const iv = randomBytes(12);
      const cipher = createCipheriv('aes-256-gcm', keyFor(kind.purpose), iv);
      cipher.setAAD(Buffer.from(kind.prefix));
      const body = Buffer.concat([cipher.update(JSON.stringify(payload), 'utf8'), cipher.final()]);
      return kind.prefix + Buffer.concat([iv, body, cipher.getAuthTag()]).toString('base64url');
    },
    open(kind, value) {
      if (typeof value !== 'string' || !value.startsWith(kind.prefix)) return null;
      const encoded = value.slice(kind.prefix.length);
      const raw = Buffer.from(encoded, 'base64url');
      // Node decodes leniently; only the canonical spelling of an envelope is one.
      if (raw.length < 12 + 16 + 2 || raw.toString('base64url') !== encoded) return null;
      try {
        const decipher = createDecipheriv('aes-256-gcm', keyFor(kind.purpose), raw.subarray(0, 12));
        decipher.setAAD(Buffer.from(kind.prefix));
        decipher.setAuthTag(raw.subarray(raw.length - 16));
        const text = Buffer.concat([
          decipher.update(raw.subarray(12, raw.length - 16)),
          decipher.final(),
        ]).toString('utf8');
        const payload = JSON.parse(text);
        return payload && typeof payload === 'object' ? payload : null;
      } catch {
        return null;
      }
    },
    mac(purpose, value) {
      return createHmac('sha256', keyFor(purpose)).update(value).digest('base64url');
    },
  };
}

// Binds a token to a client or resource without carrying the whole value.
function tagOf(value) {
  return createHash('sha256').update(value).digest('base64url').slice(0, 22);
}

function sameResource(a, b) {
  const normalize = (value) => value.replace(/#.*$/, '').replace(/\/$/, '');
  return normalize(a) === normalize(b);
}

function validateRedirectUris(value) {
  if (!Array.isArray(value) || value.length === 0 || value.length > MAX_REDIRECT_URIS) {
    throw new InvalidClientMetadataError(`redirect_uris must list between 1 and ${MAX_REDIRECT_URIS} URIs`);
  }
  return value.map((uri) => {
    if (typeof uri !== 'string' || uri.length > MAX_REDIRECT_URI_LENGTH || uri.includes('#')) {
      throw new InvalidClientMetadataError('redirect_uris must be URIs without a fragment');
    }
    let parsed;
    try {
      parsed = new URL(uri);
    } catch {
      throw new InvalidClientMetadataError('redirect_uris must be absolute URIs');
    }
    if (BLOCKED_REDIRECT_SCHEMES.has(parsed.protocol)) {
      throw new InvalidClientMetadataError(`redirect_uris cannot use the ${parsed.protocol} scheme`);
    }
    if (parsed.protocol === 'http:' && !LOOPBACK_HOSTS.has(parsed.hostname)) {
      throw new InvalidClientMetadataError('http redirect_uris must point at localhost');
    }
    return uri;
  });
}

// Where the browser goes after sign-in, as the owner should read it.
function describeRedirect(uri) {
  try {
    const parsed = new URL(uri);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') return parsed.host;
    return `${parsed.protocol}//${parsed.host}`;
  } catch {
    return uri;
  }
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

const PAGE_STYLE = `
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; background: #f5f5f4; color: #1c1917; }
main { width: 100%; max-width: 420px; padding: 28px; border-radius: 14px; background: #fff;
  border: 1px solid #e7e5e4; }
h1 { margin: 0 0 12px; font-size: 20px; }
p { margin: 0 0 12px; }
.where { color: #57534e; font-size: 14px; }
.error { padding: 10px 12px; border-radius: 8px; background: #fef2f2; color: #991b1b; font-size: 14px; }
label { display: block; margin: 18px 0 6px; font-size: 14px; font-weight: 600; }
input[type=password] { width: 100%; padding: 10px 12px; border: 1px solid #a8a29e; border-radius: 8px;
  font: inherit; background: transparent; color: inherit; }
fieldset { margin: 18px 0 0; padding: 0; border: 0; }
legend { padding: 0; font-size: 14px; font-weight: 600; }
label.choice { display: flex; gap: 8px; align-items: baseline; margin: 6px 0 0; font-weight: 400; }
button { width: 100%; margin-top: 16px; padding: 11px; border: 0; border-radius: 8px; font: inherit;
  font-weight: 600; background: #1c1917; color: #fff; cursor: pointer; }
.hint { margin: 16px 0 0; color: #78716c; font-size: 13px; }
code { font-size: 12px; }
@media (prefers-color-scheme: dark) {
  body { background: #0c0a09; color: #f5f5f4; }
  main { background: #1c1917; border-color: #292524; }
  .where { color: #a8a29e; }
  .hint { color: #a8a29e; }
  .error { background: #450a0a; color: #fecaca; }
  button { background: #f5f5f4; color: #1c1917; }
}
`;

// The style is allowed by hash, so the page needs no 'unsafe-inline'. There is
// no form-action directive on purpose: Chrome applies it to the redirect that
// follows the POST, which would block the hop back to the client.
const PAGE_CSP = [
  "default-src 'none'",
  `style-src 'sha256-${createHash('sha256').update(PAGE_STYLE).digest('base64')}'`,
  "frame-ancestors 'none'",
  "base-uri 'none'",
].join('; ');

function sendPage(res, status, body) {
  res.status(status);
  res.set('Content-Type', 'text/html; charset=utf-8');
  res.set('Content-Security-Policy', PAGE_CSP);
  res.set('Cache-Control', 'no-store');
  // same-origin, not no-referrer: with no-referrer the form POST would carry
  // "Origin: null" and fail the bridge's own Origin check.
  res.set('Referrer-Policy', 'same-origin');
  res.send(
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    + '<meta name="robots" content="noindex">\n<title>Connect to AutoMem</title>\n'
    + `<style>${PAGE_STYLE}</style>\n</head>\n<body>\n<main>\n${body}\n</main>\n</body>\n</html>\n`,
  );
}

function sendMessagePage(res, status, title, message) {
  sendPage(res, status, `<h1>${escapeHtml(title)}</h1>\n<p>${escapeHtml(message)}</p>`);
}

// A URL client id shows which host published the name. A registered client
// only has what it said about itself.
function describeApp(clientName, clientId) {
  const publisher = parseClientIdUrl(clientId)?.host;
  if (publisher) {
    return `<strong>${escapeHtml(clientName)}</strong>, published by <strong>${escapeHtml(publisher)}</strong>,`;
  }
  return clientName ? `An app calling itself <strong>${escapeHtml(clientName)}</strong>` : 'An app';
}

function sendSignInPage(res, status, { clientName, clientId, redirectUri, ticket, error, readOnly }) {
  const choice = (value, checked, text) => '<label class="choice">'
    + `<input type="radio" name="access" value="${value}"${checked ? ' checked' : ''}> ${text}</label>`;
  const app = describeApp(clientName, clientId);
  const where = escapeHtml(describeRedirect(redirectUri));
  sendPage(res, status, [
    '<h1>Connect to AutoMem</h1>',
    `<p>${app} wants to connect to your AutoMem memories.</p>`,
    `<p class="where">After you sign in you go back to <strong>${where}</strong>. `
      + 'Only continue if you started this from that app.</p>',
    error ? `<p class="error" role="alert">${escapeHtml(error)}</p>` : '',
    '<form method="post" action="/oauth/consent">',
    `<input type="hidden" name="ticket" value="${escapeHtml(ticket)}">`,
    '<label for="api_token">AutoMem API token</label>',
    '<input id="api_token" name="api_token" type="password" required autofocus '
      + 'autocomplete="off" autocapitalize="off" spellcheck="false">',
    '<fieldset>',
    '<legend>What this app may do</legend>',
    choice('full', !readOnly, 'Read and write: recall, store, update and delete memories'),
    choice('read', readOnly, 'Read only: recall memories, nothing else'),
    '</fieldset>',
    '<button type="submit">Connect</button>',
    '</form>',
    '<p class="hint">This is <code>AUTOMEM_API_TOKEN</code> from your AutoMem service. '
      + 'The app never sees it. It gets its own tokens, which you can revoke.</p>',
  ].filter(Boolean).join('\n'));
}

/**
 * Checks an API token against AutoMem with one cheap authenticated read.
 * Resolves to 'valid', 'invalid' (AutoMem refused it) or 'unavailable'.
 */
export function createApiTokenVerifier(getEndpoint) {
  return async function verifyApiToken(apiToken) {
    const url = `${getEndpoint().replace(/\/$/, '')}/${PROBE_PATH}`;
    try {
      const res = await fetch(url, {
        headers: { Authorization: `Bearer ${apiToken}` },
        signal: AbortSignal.timeout(VERIFY_TIMEOUT_MS),
      });
      if (!res.ok) {
        // Release the connection; the body is not needed.
        await res.body?.cancel().catch(() => {});
        return res.status === 401 || res.status === 403 ? 'invalid' : 'unavailable';
      }
      // A 200 from something that is not AutoMem must not count as a sign-in.
      const body = await res.json().catch(() => null);
      return Array.isArray(body?.memories) ? 'valid' : 'unavailable';
    } catch {
      return 'unavailable';
    }
  };
}

/**
 * Builds the OAuth server, or returns null when OAuth is off.
 *
 * @param {object} options
 * @param {NodeJS.ProcessEnv} options.env
 * @param {(level: string, msg: string, extra?: object) => void} options.log
 * @param {(apiToken: string) => Promise<'valid'|'invalid'|'unavailable'>} options.verifyApiToken
 * @param {(clientId: string) => Promise<{body: string, maxAge: number|null}>} [options.fetchClientDocument]
 *   Reads a client metadata document. Defaults to the guarded https fetch.
 */
export function createOAuth({ env, log, verifyApiToken, fetchClientDocument }) {
  const config = resolveOAuthConfig(env, log);
  if (!config) return null;

  const sealer = createSealer(config.secret);
  const resourceTag = tagOf(config.resource);
  // Grants ended at runtime (revoke, code replay) join the configured list
  // until the next restart. MCP_OAUTH_REVOKED_GRANTS is the durable list.
  const revokedGrants = new Set(config.revokedGrants);
  const usedCodes = new Map();

  const grantUsable = (payload) => !revokedGrants.has(payload.g) && payload.s >= config.notBefore;

  const clientSecretFor = (clientId) => sealer.mac('client-secret', clientId);

  const resolveUrlClient = createClientMetadataResolver({ fetchDocument: fetchClientDocument, validateRedirectUris });

  // A client that names itself with a metadata document URL. It is always a
  // public client: its document may not ask for a shared secret.
  async function urlClient(clientId) {
    try {
      const found = await resolveUrlClient(clientId);
      return {
        ...found,
        token_endpoint_auth_method: 'none',
        grant_types: ['authorization_code', 'refresh_token'],
        response_types: ['code'],
      };
    } catch (error) {
      log('warn', 'oauth_client_document_rejected', {
        clientId: clientId.slice(0, 200),
        reason: error?.message || String(error),
      });
      // Its host being down is not the client being unknown: let it retry.
      if (error?.transient) {
        throw new ServerError('The client metadata document could not be read right now; try again');
      }
      return undefined;
    }
  }

  const clientsStore = {
    async getClient(clientId) {
      if (typeof clientId === 'string' && clientId.startsWith('https://')) return urlClient(clientId);
      const payload = sealer.open(KIND.client, clientId);
      if (!payload || !Array.isArray(payload.r)) return undefined;
      const client = {
        client_id: clientId,
        client_name: payload.n || undefined,
        redirect_uris: payload.r,
        token_endpoint_auth_method: payload.m,
        grant_types: ['authorization_code', 'refresh_token'],
        response_types: ['code'],
        client_id_issued_at: payload.i,
      };
      if (payload.m !== 'none') {
        client.client_secret = clientSecretFor(clientId);
        client.client_secret_expires_at = 0;
      }
      return client;
    },
    registerClient(metadata) {
      const redirectUris = validateRedirectUris(metadata.redirect_uris);
      const name = typeof metadata.client_name === 'string'
        ? metadata.client_name.trim().slice(0, MAX_CLIENT_NAME_LENGTH)
        : '';
      const method = metadata.token_endpoint_auth_method === 'none' ? 'none' : 'client_secret_post';
      const clientId = sealer.seal(KIND.client, {
        r: redirectUris,
        n: name,
        m: method,
        i: Math.floor(Date.now() / 1000),
      });
      return clientsStore.getClient(clientId);
    },
  };

  // r marks a read-only grant. It is copied from the code into every token
  // and on through each refresh, so a grant never gains access later.
  function issueTokens({ g: grantId, c: clientTag, t: apiToken, s: signedInAt, r }) {
    const now = Date.now();
    const claims = { g: grantId, c: clientTag, a: resourceTag, t: apiToken, s: signedInAt };
    if (r === 1) claims.r = 1;
    return {
      access_token: sealer.seal(KIND.access, { ...claims, e: now + config.accessTtlMs }),
      token_type: 'Bearer',
      expires_in: Math.floor(config.accessTtlMs / 1000),
      refresh_token: sealer.seal(KIND.refresh, { ...claims, e: now + config.refreshTtlMs }),
    };
  }

  function openCode(client, code) {
    const payload = sealer.open(KIND.code, code);
    if (!payload || payload.e < Date.now() || payload.c !== tagOf(client.client_id)) {
      throw new InvalidGrantError('Authorization code is invalid or expired');
    }
    return payload;
  }

  function rememberUsedCode(id, expiresAt) {
    const now = Date.now();
    for (const [usedId, usedExpiry] of usedCodes) {
      if (usedExpiry < now) usedCodes.delete(usedId);
    }
    usedCodes.set(id, expiresAt);
  }

  function requireThisResource(resource) {
    if (resource && !sameResource(resource.href, config.resource)) {
      log('warn', 'oauth_resource_mismatch', { requested: resource.href, expected: config.resource });
      throw new InvalidTargetError(`resource must be ${config.resource}`);
    }
  }

  const provider = {
    get clientsStore() {
      return clientsStore;
    },

    // Called by the SDK once client_id, redirect_uri and PKCE parameters check
    // out. Nothing is granted here: the page it renders posts to /oauth/consent.
    async authorize(client, params, res) {
      requireThisResource(params.resource);
      const ticket = sealer.seal(KIND.ticket, {
        c: client.client_id,
        n: client.client_name,
        u: params.redirectUri,
        k: params.codeChallenge,
        st: params.state,
        e: Date.now() + TICKET_TTL_MS,
      });
      sendSignInPage(res, 200, {
        clientName: client.client_name,
        clientId: client.client_id,
        redirectUri: params.redirectUri,
        ticket,
      });
    },

    async challengeForAuthorizationCode(client, authorizationCode) {
      return openCode(client, authorizationCode).k;
    },

    async exchangeAuthorizationCode(client, authorizationCode, _codeVerifier, redirectUri, resource) {
      const payload = openCode(client, authorizationCode);
      if (redirectUri !== undefined && redirectUri !== payload.u) {
        throw new InvalidGrantError('redirect_uri does not match the authorization request');
      }
      requireThisResource(resource);
      if (usedCodes.has(payload.j)) {
        // A second use means the code leaked. End everything issued from it.
        revokedGrants.add(payload.g);
        log('warn', 'oauth_code_replayed', { grantId: payload.g });
        throw new InvalidGrantError('Authorization code was already used');
      }
      rememberUsedCode(payload.j, payload.e);
      if (!grantUsable(payload)) {
        throw new InvalidGrantError('Authorization code is invalid or expired');
      }
      return issueTokens(payload);
    },

    async exchangeRefreshToken(client, refreshToken, _scopes, resource) {
      const payload = sealer.open(KIND.refresh, refreshToken);
      if (
        !payload
        || payload.e < Date.now()
        || payload.c !== tagOf(client.client_id)
        || payload.a !== resourceTag
        || !grantUsable(payload)
      ) {
        throw new InvalidGrantError('Refresh token is invalid, expired or revoked');
      }
      requireThisResource(resource);

      // Refresh is where a rotated API token gets noticed: invalid_grant makes
      // the client ask the owner to sign in again. An outage must not do that.
      const verdict = await verifyApiToken(payload.t);
      if (verdict === 'invalid') {
        log('info', 'oauth_grant_ended', { grantId: payload.g, reason: 'api_token_rejected' });
        throw new InvalidGrantError('The AutoMem API token behind this grant is no longer accepted');
      }
      if (verdict !== 'valid') {
        throw new ServerError('AutoMem is not reachable right now; retry the refresh');
      }
      return issueTokens(payload);
    },

    async revokeToken(client, request) {
      const payload = sealer.open(KIND.refresh, request.token) || sealer.open(KIND.access, request.token);
      if (!payload || payload.c !== tagOf(client.client_id)) return;
      revokedGrants.add(payload.g);
      log('info', 'oauth_grant_revoked', {
        grantId: payload.g,
        note: 'holds until restart; add the grant id to MCP_OAUTH_REVOKED_GRANTS to keep it revoked',
      });
    },
  };

  async function handleConsent(req, res) {
    // The ticket was sealed after the client checked out at /authorize, so it
    // is the record of who asked. Nothing is looked up again here.
    const ticket = sealer.open(KIND.ticket, req.body?.ticket);
    if (!ticket || ticket.e < Date.now()) {
      sendMessagePage(res, 400, 'This sign-in link has expired', 'Go back to your app and connect again.');
      return;
    }
    const readOnly = req.body.access === 'read';
    const page = {
      clientName: ticket.n,
      clientId: ticket.c,
      redirectUri: ticket.u,
      ticket: req.body.ticket,
      readOnly,
    };
    const apiToken = typeof req.body.api_token === 'string' ? req.body.api_token.trim() : '';
    if (!apiToken) {
      sendSignInPage(res, 400, { ...page, error: 'Enter your AutoMem API token.' });
      return;
    }

    const verdict = await verifyApiToken(apiToken);
    if (verdict === 'invalid') {
      log('warn', 'oauth_signin_rejected', { reqId: req.requestId, redirect: describeRedirect(ticket.u) });
      sendSignInPage(res, 401, { ...page, error: 'AutoMem did not accept that token. Check it and try again.' });
      return;
    }
    if (verdict !== 'valid') {
      log('warn', 'oauth_signin_unavailable', { reqId: req.requestId });
      sendSignInPage(res, 503, { ...page, error: 'AutoMem is not reachable right now. Try again in a minute.' });
      return;
    }

    const now = Date.now();
    const grantId = randomUUID();
    const code = sealer.seal(KIND.code, {
      j: randomUUID(),
      g: grantId,
      c: tagOf(ticket.c),
      u: ticket.u,
      k: ticket.k,
      t: apiToken,
      s: now,
      e: now + CODE_TTL_MS,
      ...(readOnly ? { r: 1 } : {}),
    });
    log('info', 'oauth_grant_issued', {
      reqId: req.requestId,
      grantId,
      clientName: ticket.n || null,
      access: readOnly ? 'read' : 'full',
      redirect: describeRedirect(ticket.u),
    });

    const target = new URL(ticket.u);
    target.searchParams.set('code', code);
    if (typeof ticket.st === 'string') target.searchParams.set('state', ticket.st);
    target.searchParams.set('iss', config.issuer);
    res.set('Cache-Control', 'no-store');
    res.redirect(303, target.href);
  }

  const resourceMetadataUrl = `${config.origin}/.well-known/oauth-protected-resource/mcp`;

  const protectedResourceMetadata = {
    resource: config.resource,
    authorization_servers: [config.issuer],
    bearer_methods_supported: ['header'],
    resource_name: 'AutoMem',
  };

  const authorizationServerMetadata = {
    issuer: config.issuer,
    authorization_endpoint: `${config.origin}/authorize`,
    token_endpoint: `${config.origin}/token`,
    registration_endpoint: `${config.origin}/register`,
    revocation_endpoint: `${config.origin}/revoke`,
    response_types_supported: ['code'],
    grant_types_supported: ['authorization_code', 'refresh_token'],
    code_challenge_methods_supported: ['S256'],
    token_endpoint_auth_methods_supported: ['none', 'client_secret_post'],
    revocation_endpoint_auth_methods_supported: ['none', 'client_secret_post'],
    client_id_metadata_document_supported: true,
    authorization_response_iss_parameter_supported: true,
  };

  // RFC 9207: every authorization response names the issuer, and that
  // includes the error redirects the SDK handler builds.
  function nameIssuer(req, res, next) {
    const redirect = res.redirect.bind(res);
    res.redirect = (...args) => {
      const target = new URL(args.pop());
      target.searchParams.set('iss', config.issuer);
      return redirect(...args, target.href);
    };
    next();
  }

  return {
    /** Hostname of the public URL, for the Host allowlist. */
    host: config.host,
    /** Origin of the public URL: the sign-in form posts from it. */
    origin: config.origin,

    /**
     * True for anything shaped like a value this bridge issued. Such a value is
     * either a valid access token or refused; it is never forwarded to AutoMem
     * as if it were an API token.
     */
    isIssuedToken(token) {
      return typeof token === 'string' && ISSUED_PREFIXES.some((prefix) => token.startsWith(prefix));
    },

    /** Returns the caller behind a bridge-issued access token, or null. */
    verifyAccessToken(token) {
      const payload = sealer.open(KIND.access, token);
      if (!payload || payload.e < Date.now() || payload.a !== resourceTag || !grantUsable(payload)) {
        return null;
      }
      return { apiKey: payload.t, grantId: payload.g, readOnly: payload.r === 1 };
    },

    /** WWW-Authenticate value for a 401 on /mcp. */
    challenge(error) {
      const metadata = `resource_metadata="${resourceMetadataUrl}"`;
      return error ? `Bearer error="${error}", ${metadata}` : `Bearer ${metadata}`;
    },

    /** Mounts the OAuth endpoints. Call after the app's own middleware. */
    mount(app, { signInLimiter }) {
      app.use('/.well-known/oauth-protected-resource/mcp', metadataHandler(protectedResourceMetadata));
      app.use('/.well-known/oauth-protected-resource', metadataHandler(protectedResourceMetadata));
      app.use('/.well-known/oauth-authorization-server', metadataHandler(authorizationServerMetadata));
      app.use('/register', clientRegistrationHandler({
        clientsStore,
        clientSecretExpirySeconds: 0,
        clientIdGeneration: false,
      }));
      app.use('/authorize', nameIssuer, authorizationHandler({ provider }));
      app.use('/token', tokenHandler({ provider }));
      app.use('/revoke', revocationHandler({ provider }));
      app.post(
        '/oauth/consent',
        signInLimiter,
        express.urlencoded({ extended: false, limit: '32kb' }),
        (req, res) => {
          handleConsent(req, res).catch((error) => {
            log('error', 'oauth_consent_failed', { reqId: req.requestId, error: error?.message || String(error) });
            if (!res.headersSent) sendMessagePage(res, 500, 'Something went wrong', 'Go back to your app and connect again.');
          });
        },
      );
    },
  };
}
