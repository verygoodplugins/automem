// What a sign-in may use: the tools it is shown and the client methods it can
// reach. The tool code comes from a package, so the second check does not
// depend on which tools that package has.

// What a read-only OAuth grant may use. Listed by name, so a tool added
// later stays out until someone puts it here.
export const READ_ONLY_TOOLS = new Set(['recall_memory', 'check_database_health']);

export const READ_ONLY_REFUSAL =
  'This connection is read-only. Reconnect with read and write access to change memories.';

const METHOD_TOOLS = new Map([
  ['storeMemory', 'store_memory'],
  ['recallMemory', 'recall_memory'],
  ['associateMemories', 'associate_memories'],
  ['updateMemory', 'update_memory'],
  ['deleteMemory', 'delete_memory'],
  ['checkHealth', 'check_database_health'],
]);

export function offeredTools(tools, { readOnly }) {
  return readOnly ? tools.filter((tool) => READ_ONLY_TOOLS.has(tool.name)) : tools;
}

/**
 * The client the tool code receives. It exposes only methods, never the config
 * that holds the caller's API key. Read-only callers reach the two reads; any
 * other method, including one a later package adds, is refused.
 */
export function guardClient(client, { readOnly, log, requestId }) {
  // The target is an empty object, so nothing leaks through a missing trap.
  return new Proxy(Object.create(null), {
    get(_target, method) {
      // Without `then`, awaiting the proxy does not call it as a promise.
      if (typeof method === 'symbol' || method === 'then') return undefined;
      if (method in client && typeof client[method] !== 'function') return undefined;

      const tool = METHOD_TOOLS.get(method) ?? method.slice(0, 64);
      if (readOnly && !READ_ONLY_TOOLS.has(METHOD_TOOLS.get(method))) {
        return async () => {
          log('warn', 'tool_refused_read_only', { reqId: requestId?.(), tool });
          throw new Error(READ_ONLY_REFUSAL);
        };
      }
      return async (...args) => {
        try {
          // Called on the real client, so its internal `this` calls are not guarded.
          return await client[method](...args);
        } catch (error) {
          log('error', 'tool_request_failed', {
            reqId: requestId?.(),
            tool,
            error: error?.message || String(error),
            status: error?.status,
            kind: error?.kind,
          });
          throw error;
        }
      };
    },
  });
}
