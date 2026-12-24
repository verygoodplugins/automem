// Client ID Metadata Documents: a client names itself with an https URL, and
// the JSON document at that URL says who it is and where it may be sent back.
//
// Fetching a URL a stranger supplied is the risk here. The fetch goes only to
// public addresses, connects to the exact address that was checked, follows
// no redirects, and reads a small, time-boxed response.

import dns from 'node:dns';
import https from 'node:https';
import net from 'node:net';

const FETCH_TIMEOUT_MS = 5000;
// The draft recommends reading 5 KB. This leaves room for inline keys.
const MAX_DOCUMENT_BYTES = 16 * 1024;
const MAX_CLIENT_ID_LENGTH = 512;
const MAX_CLIENT_NAME_LENGTH = 100;
const DEFAULT_CACHE_SECONDS = 15 * 60;
const MAX_CACHE_SECONDS = 24 * 60 * 60;
const MAX_CACHED_CLIENTS = 200;
const SHARED_SECRET_METHODS = new Set(['client_secret_post', 'client_secret_basic', 'client_secret_jwt']);

// Special-use ranges (RFC 6890 and later registrations): loopback, private,
// link-local, transition mechanisms that can wrap a private address, and
// ranges that are not unicast destinations at all.
const SPECIAL_USE = new net.BlockList();
for (const [prefix, bits] of [
  ['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8], ['169.254.0.0', 16],
  ['172.16.0.0', 12], ['192.0.0.0', 24], ['192.0.2.0', 24], ['192.88.99.0', 24], ['192.168.0.0', 16],
  ['198.18.0.0', 15], ['198.51.100.0', 24], ['203.0.113.0', 24], ['224.0.0.0', 3],
]) SPECIAL_USE.addSubnet(prefix, bits, 'ipv4');
for (const [prefix, bits] of [
  ['::', 127], ['64:ff9b::', 96], ['64:ff9b:1::', 48], ['100::', 64],
  ['2001::', 23], ['2001:db8::', 32], ['2002::', 16], ['fc00::', 7], ['fe80::', 10], ['ff00::', 8],
]) SPECIAL_USE.addSubnet(prefix, bits, 'ipv6');
// An IPv4 address written as IPv6. It is kept apart because the list above
// also judges plain IPv4 addresses against its IPv6 rules.
const IPV4_MAPPED = new net.BlockList();
IPV4_MAPPED.addSubnet('::ffff:0:0', 96, 'ipv6');

/** A refusal to use a client's document. `transient` means "try again later". */
export class ClientDocumentError extends Error {
  constructor(message, transient = false) {
    super(message);
    this.name = 'ClientDocumentError';
    this.transient = transient;
  }
}

export function isPublicAddress(address) {
  const family = net.isIP(address);
  if (family === 0) return false;
  if (family === 6 && IPV4_MAPPED.check(address, 'ipv6')) return false;
  return !SPECIAL_USE.check(address, family === 6 ? 'ipv6' : 'ipv4');
}

/**
 * Returns the URL for a client id that is a metadata document URL, else null.
 * The id is compared as a plain string everywhere, so it must already be
 * written the way the URL parser writes it: no dot segments, no default port,
 * lower-case host.
 */
export function parseClientIdUrl(clientId) {
  if (typeof clientId !== 'string' || clientId.length > MAX_CLIENT_ID_LENGTH || !clientId.startsWith('https://')) {
    return null;
  }
  let url;
  try {
    url = new URL(clientId);
  } catch {
    return null;
  }
  if (url.href !== clientId || clientId.includes('#') || url.username || url.password || url.pathname === '/') {
    return null;
  }
  return url;
}

function maxAgeOf(cacheControl) {
  const value = String(cacheControl || '').toLowerCase();
  if (/\bno-(store|cache)\b/.test(value)) return 0;
  const match = value.match(/\bmax-age=(\d+)/);
  return match ? Number(match[1]) : null;
}

/**
 * Reads the document at a client id URL. Resolves to { body, maxAge }, where
 * maxAge is the host's cache lifetime in seconds or null if it gave none.
 */
export async function fetchClientDocument(
  clientId,
  { lookup = dns.promises.lookup, request = https.request, timeoutMs = FETCH_TIMEOUT_MS } = {},
) {
  const url = new URL(clientId);
  // One time limit for the whole read, name resolution included.
  const signal = AbortSignal.timeout(timeoutMs);
  const tooSlow = () => new ClientDocumentError('the client id URL took too long to answer', true);
  let addresses;
  try {
    addresses = await Promise.race([
      lookup(url.hostname.replace(/^\[|\]$/g, ''), { all: true, verbatim: true }),
      new Promise((_, reject) => signal.addEventListener('abort', () => reject(tooSlow()), { once: true })),
    ]);
  } catch (error) {
    throw error instanceof ClientDocumentError ? error : new ClientDocumentError('could not resolve the client id host', true);
  }
  // One private answer among public ones is enough to refuse.
  if (!addresses.length || !addresses.every((entry) => isPublicAddress(entry.address))) {
    throw new ClientDocumentError('the client id host does not resolve to public addresses only');
  }
  const preferred = addresses.find((entry) => entry.family === 4) || addresses[0];

  return new Promise((resolve, reject) => {
    let settled = false;
    let req;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      req.destroy();
      if (error) reject(error);
      else resolve(value);
    };

    req = request({
      protocol: 'https:',
      hostname: url.hostname,
      port: url.port || 443,
      path: url.pathname + url.search,
      method: 'GET',
      agent: false,
      headers: { Accept: 'application/json', 'User-Agent': 'automem-mcp-bridge' },
      signal,
      // Connect only to addresses that were checked, whatever DNS answers now.
      // Offering all of them lets a host with no IPv6 route fall back to IPv4.
      lookup: (_hostname, options, callback) => (
        options?.all ? callback(null, addresses) : callback(null, preferred.address, preferred.family)
      ),
    }, (res) => {
      res.on('error', () => finish(new ClientDocumentError('reading the client metadata document failed', true)));
      if (res.statusCode !== 200) {
        // A redirect ends here too: it is never followed.
        const retry = res.statusCode >= 500 || res.statusCode === 429;
        finish(new ClientDocumentError(`the client id URL answered ${res.statusCode}`, retry));
        return;
      }
      if (!/^application\/([\w.-]+\+)?json\b/i.test(res.headers['content-type'] || '')) {
        finish(new ClientDocumentError('the client id URL did not return JSON'));
        return;
      }
      const chunks = [];
      let size = 0;
      res.on('data', (chunk) => {
        size += chunk.length;
        if (size > MAX_DOCUMENT_BYTES) finish(new ClientDocumentError('the client metadata document is too large'));
        else chunks.push(chunk);
      });
      res.on('end', () => finish(null, {
        body: Buffer.concat(chunks).toString('utf8'),
        maxAge: maxAgeOf(res.headers['cache-control']),
      }));
    });
    req.on('error', () => finish(
      signal.aborted ? tooSlow() : new ClientDocumentError('could not reach the client id URL', true),
    ));
    req.end();
  });
}

function clientFromDocument(clientId, body, validateRedirectUris) {
  let document;
  try {
    document = JSON.parse(body);
  } catch {
    throw new ClientDocumentError('the client metadata document is not JSON');
  }
  if (!document || typeof document !== 'object' || Array.isArray(document)) {
    throw new ClientDocumentError('the client metadata document is not a JSON object');
  }
  if (document.client_id !== clientId) {
    throw new ClientDocumentError('client_id in the document does not match its URL');
  }
  if ('client_secret' in document || 'client_secret_expires_at' in document) {
    throw new ClientDocumentError('the document must not carry a client secret');
  }
  const methods = [].concat(document.token_endpoint_auth_methods_supported ?? [], document.token_endpoint_auth_method ?? []);
  if (methods.some((method) => SHARED_SECRET_METHODS.has(method))) {
    throw new ClientDocumentError('shared-secret client authentication is not allowed for a URL client id');
  }
  // No method listed means "none". The bridge checks no client keys, so the
  // client has to be able to act as a public client.
  if (methods.length && !methods.includes('none')) {
    throw new ClientDocumentError('the client does not allow the "none" token endpoint auth method');
  }
  const name = typeof document.client_name === 'string' ? document.client_name.trim() : '';
  if (!name) throw new ClientDocumentError('client_name is required');
  let redirectUris;
  try {
    redirectUris = validateRedirectUris(document.redirect_uris);
  } catch (error) {
    throw new ClientDocumentError(error.message);
  }
  return { client_id: clientId, client_name: name.slice(0, MAX_CLIENT_NAME_LENGTH), redirect_uris: redirectUris };
}

/**
 * Returns resolveClient(clientId): the checked contents of a client's
 * document, or a thrown ClientDocumentError. Valid documents are kept for as
 * long as their host allows; failures and invalid documents are never kept.
 */
export function createClientMetadataResolver({ fetchDocument = fetchClientDocument, validateRedirectUris }) {
  const cache = new Map();
  return async function resolveClient(clientId) {
    if (!parseClientIdUrl(clientId)) throw new ClientDocumentError('the client id is not a usable https URL');
    const cached = cache.get(clientId);
    if (cached && cached.expiresAt > Date.now()) return cached.client;
    cache.delete(clientId);

    const { body, maxAge } = await fetchDocument(clientId);
    const client = clientFromDocument(clientId, body, validateRedirectUris);
    const seconds = Math.min(maxAge ?? DEFAULT_CACHE_SECONDS, MAX_CACHE_SECONDS);
    if (seconds > 0) {
      if (cache.size >= MAX_CACHED_CLIENTS) cache.delete(cache.keys().next().value);
      cache.set(clientId, { client, expiresAt: Date.now() + seconds * 1000 });
    }
    return client;
  };
}
