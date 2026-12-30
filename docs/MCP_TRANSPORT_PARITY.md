# MCP Transport Parity

AutoMem ships its MCP surface over two transports:

| Transport  | Implementation                              | Package / path                                |
| ---------- | ------------------------------------------- | --------------------------------------------- |
| **stdio**  | `@verygoodplugins/mcp-automem` (TypeScript) | [verygoodplugins/mcp-automem](https://github.com/verygoodplugins/mcp-automem) |
| **remote** | Streamable HTTP + SSE bridge (ESM JS)       | `mcp-sse-server/` (this repo), serving the same package |

`mcp-automem`'s `server.json` publishes stdio, streamable-HTTP, and SSE as **one
server with one shared 6-tool array**. That is the contract: a client that picks
"AutoMem" out of the registry must get the same tools, the same request mapping,
and the same rendered output regardless of which transport it connected over.

This document records the audit that established where the two had drifted, and
the short list of differences that remain intentional.

## Why this exists

[PR #224](https://github.com/verygoodplugins/automem/pull/224) fixed one symptom:
the remote bridge's compact recall block dropped the memory's stored date. An
agent replaying that text read a two-week-old itinerary as today's plan, because
nothing in the output said how old the memory was. AutoHub's parser already
looked for a `Created:` line — the remote transport simply never emitted one,
while the stdio package always had.

That single missing line turned out to be one instance of a much wider split. A
manual schema sync had already been attempted once
(`d99b86d fix(mcp-sse): sync tool schemas for SSE/MCP parity (#104)`) and had
since drifted again, which is the case against maintaining two hand-synced
copies.

## Audit: where the transports had diverged

> **History.** Every gap in this audit is closed. See [Status](#status-all-six-tools-are-at-parity).

Snapshot taken against `mcp-automem` 0.15.0 and `mcp-sse-server` at
`4b5eaaf`. Both transports registered the same six tool names in the same order —
`store_memory`, `recall_memory`, `associate_memories`, `update_memory`,
`delete_memory`, `check_database_health`. Everything below that differed.

### Tool definitions

| Axis                              | stdio                                                                | remote                                                      |
| --------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------- |
| `description`                     | Multi-paragraph: modes, "When to use", "Examples"                     | One line each                                                |
| `title`                           | Present (and duplicated in `annotations.title`)                       | Absent                                                       |
| `outputSchema`                    | On all 6                                                              | On none                                                      |
| `annotations`                     | `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`  | `readOnlyHint`, `destructiveHint` only                       |
| `_meta['anthropic/alwaysLoad']`   | On `store_memory`, `recall_memory`, `associate_memories`              | Absent                                                       |
| server `instructions`             | Set (~450 chars)                                                      | Not set                                                      |
| `serverInfo`                      | `mcp-automem` / package version                                       | `automem-mcp-sse` / `0.1.0`, disagreeing with its own `0.2.0` |

### Capability missing on the remote transport

- **`recall_memory`** — 38 params vs 27. Absent remotely: `memory_id` (ID-fetch
  mode), `exhaustive` + `offset` (tag-enumeration mode), `exclude_tags`,
  `current_only`, `state_mode`, `state_debug`, `recency_bias`, `min_score`,
  `adaptive_floor`, `expand_respect_tags`. `limit` capped at 50 remotely vs 200
  on stdio. stdio declared defaults (`expansion_limit: 25`, `relation_limit: 5`,
  `current_only: true`); remote declared none.
- **`store_memory`** — no `memories[]` batch mode, and no supersede mode
  (`supersedes_memory_id` / `supersede_relation` / `supersede_reason`, a
  four-call sequence with a compensating delete on partial failure).
- **`delete_memory`** — no bulk-delete-by-tag.
- **`associate_memories`** — none of the nine relation-specific properties
  (`context`, `reason`, `pattern_type`, `confidence`, `resolution`,
  `observations`, `timestamp`, `transformation`, `role`). `additionalProperties:
  true` let them through unvalidated, but an agent reading the schema never
  learned to send them.
- **`update_memory`** — remote advertised `embedding` and forwarded it;
  `PATCH /memory/<id>` (`automem/api/memory.py:789`) never reads it. Dead field.

### Response rendering

| Call                    | stdio                                                                                                                                   | remote                                                          |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| recall `text`           | `1. <preview>[tags] (importance: raw) score=0.123 [match] relations=N`, `   ID:`, `   Created: … Updated: …`; summary-first, 400-char preview, 18k-token budget, trailer | `1. <full content> [tags] score=0.123`, `   ID:` — no date, no budget, no summary |
| recall `detailed`       | 2-space indent, no numbering, `Created:`                                                                                                  | no indent, numbered, `Timestamp:`                                |
| recall `items`          | `[<id>] <text>` blocks, no header                                                                                                         | `Found N memories:` header block plus compact blocks             |
| recall `json`           | own structured envelope                                                                                                                   | raw upstream response                                            |
| recall empty            | `No memories found matching your query.`                                                                                                  | `No memories found.`                                             |
| `store_memory`          | `Memory stored successfully!\n\nMemory ID: <id>`                                                                                           | `Memory stored: <id>`                                            |
| `update_memory`         | `Memory <id> updated successfully!`                                                                                                       | `Updated <id>`                                                   |
| `delete_memory`         | `Memory <id> deleted successfully!`                                                                                                       | `Deleted <id>`                                                   |
| `check_database_health` | formatted block with a status emoji                                                                                                       | `JSON.stringify(r)`                                              |
| error                   | `Error: <msg>`                                                                                                                            | `AutoMem error: <msg> (request_id: …)`                           |
| `structuredContent`     | on all six successes                                                                                                                      | never                                                            |

### Not a parity gap: `store_memory.id`

Both transports advertised an `id` parameter, and
`automem/api/memory.py:475` mints a server-side UUID unconditionally ("Always
generate server-side UUID to prevent collision/overwrite attacks"). Neither
transport could honor it. Rather than copy the lie into parity, `id` was dropped
from the shared schema.

## Status: all six tools are at parity

The bridge serves all six tools from the published
[`@verygoodplugins/mcp-automem`](https://www.npmjs.com/package/@verygoodplugins/mcp-automem)
package, the same code the local MCP server runs. That covers the definitions,
server instructions, validation, API requests and rendered output, on both `/mcp`
and `/mcp/sse`.

This is the standing decision:

- **The package owns the tools.** Change a tool in the
  [mcp-automem](https://github.com/verygoodplugins/mcp-automem) repository, release
  it, then [update the package here](#updating-the-package). Never copy tool code
  into the bridge.
- **The bridge owns transport, auth, OAuth and grants.** `server.js` serves HTTP
  and signs callers in. `upstream.js` is the package's API client with a hosted
  service's timeouts, retries, error text and logs. `grants.js` decides which
  tools a sign-in sees and which client methods it can reach.

## Accepted transport-level differences

These are intentional and are **not** parity violations.

| Difference             | remote                                                                                | stdio                        | Why                                                                                                                  |
| ---------------------- | ------------------------------------------------------------------------------------- | ---------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `serverInfo.name`      | `automem-mcp-sse`                                                                       | `mcp-automem`                | Clients must be able to tell the transports apart.                                                                    |
| `serverInfo.version`   | the bridge's `package.json`                                                             | the published package's      | Two packages version independently. Each side must still report its **own** package version — the harness pins that self-consistency, which is how the remote's stale `0.1.0` is caught. |
| Auth mechanisms        | `Authorization: Bearer`, `X-API-Key` / `X-API-Token`                                            | `Authorization: Bearer` only | Query-string tokens are rejected so they cannot leak via logs or Referer.                                             |
| Error text suffix      | ` (request_id: <id>)`, the same id as the `X-Request-Id` response header                | none                         | Observability on a hosted service. Same code path — the bridge supplies a `requestIdProvider`, stdio does not. Both start error text with `Error: `. |
| Timeouts               | `UPSTREAM_TIMEOUT_MS` (15 s); health checks `HEALTH_TIMEOUT_MS` (5 s)                   | 25 s                         | Tuned per deployment.                                                                                                 |
| Retries                | `UPSTREAM_MAX_RETRIES` (2) on 408, 429, 502, 503, 504 and network errors. A `POST` is sent again only after a 429, or when no connection could be opened. A bulk delete by tag is never sent again. Health checks are not retried. | 3, on network errors and any 5xx | A store that timed out, or that a gateway answered with an error, may still have been saved, and a second one would duplicate it. A second bulk delete would report 0 deleted after the first one had worked. In both cases the error says that the call may have gone through, and to check before sending it again. |
| Failed supersede       | Keeps the new memory when the update of the old one may have been saved                 | Always deletes the new memory | If the update was saved, deleting the new memory would lose both. |
| `404` on an ID fetch   | An empty result only for the API's own "Memory not found"; any other `404` is an error  | Any JSON `404` is an empty result | A hosting edge answers `404` while the API is down. |
| API failure wording    | Says that the service is slow or unavailable                                           | Adds setup hints, such as which key to check | The hints name settings of a local process, which a remote caller does not have. |
| Read-only grants       | A read-only OAuth sign-in sees `recall_memory` and `check_database_health`; the bridge refuses every other tool | none, always full access | Only the bridge has sign-ins.                                        |
| Log format             | One JSON object per line, with the request id and no query strings                      | Plain text on stderr         | Hosted logs are collected and searched; recall queries must not end up in them.                                        |
| Transport surface      | `/mcp`, `/mcp/sse`, `/mcp/messages`, `/health`, `/ready`                                 | stdio only                   | Not part of the MCP tool surface.                                                                                      |

Everything else — tool names, order, `title`, `description`, `inputSchema`,
`outputSchema`, `annotations`, `_meta`, server `instructions`, and every byte of
rendered `tools/call` text — must be identical.

## How parity is enforced

### Required PR contract checks

CI's required `node-test` job runs `npm test` in `mcp-sse-server` on every PR.
Three files hold the contract. None needs a live AutoMem stack, because they use a
canned API (`mcp-sse-server/parity/fake-automem.js`):

- `test/package-contract.test.js`: what the bridge relies on in the package,
  including the exact list of tools, and which files the image needs.
- `test/tool-contract.test.js`: what a remote client gets on `/mcp` and
  `/mcp/sse`. The whole tool list, the instructions, the API requests behind each
  write, and the text of the answers.
- `test/recall-parity.test.js`: `recall_memory` through the bridge next to the
  package's own server. Same definition, same API requests, same result.

### Manual live parity audit

The broader differential harness drives stdio and Streamable HTTP against a
single docker-compose AutoMem and diffs them:

```bash
make test-parity
```

It lives in `mcp-sse-server/parity/` with its entry point at
`mcp-sse-server/test/parity.test.js`, and it asserts these things:

1. `tools/list` is deep-equal across transports after key-order normalization.
2. Server capabilities and `instructions` match; `serverInfo.name` is allowlisted
   to differ.
3. A 29-scenario `tools/call` matrix renders identical text on both, after
   redacting values that legitimately vary per run (UUIDs, timestamps, scores,
   `query_time_ms`, the per-transport tag namespace, and which earlier memories
   the automatic `PRECEDED_BY` links point at).
4. The `recall_memory` entry in `tools/list` is identical, and every
   `recall_memory` call in that matrix gets the same outcome on both
   transports. An outcome is the error message, or the mode, the paging, and
   which of the scenario's fixtures came back in what order. This covers:
   - ID fetch: valid, unknown and non-UUID ids, and `memory_id` overriding
     every other argument;
   - enumeration paging and rejections;
   - `exclude_tags`;
   - the state and score params.

   This check exists because check 3 can fail on recall without a fault in the
   bridge. The rendered text shows the results of background work: enrichment
   summaries, JIT enrichment and temporal edges. The harness waits for that work
   to finish before each recall, by reading the queue counts in `/health`, but
   another client writing to the same service can still change the text.
   `test/recall-parity.test.js` compares the rendering byte for byte without a
   live service.

The harness is gated on `AUTOMEM_RUN_PARITY_TESTS=1` because it needs a live
service. Without the gate only the live audit skips; the deterministic contract
tests still run in CI's `node-test` job. Expect all four checks to pass on a stack
that nothing else uses. The audit does not run on PRs because it needs that stack.

To run it in GitHub Actions, manually dispatch **MCP Transport Parity Audit**
(`.github/workflows/mcp-parity.yml`) on the branch to audit:

```bash
gh workflow run mcp-parity.yml --ref develop
```

The manual workflow starts its own stack and reports test failures as failures.
A difference in recall text alone, with check 4 passing, can come from another
client of the same service; run it again on a stack of its own. If it stays, or
is in any other tool, it is a bug. It is not a PR readiness gate.

It brings its own stack up on port **8011**, not the usual 8001. The harness
writes fixtures and bulk-deletes by tag, and a developer running a local
AutoMem install (`~/.automem/server`) already holds 8001 — pointing the harness
at that instance would seed test data into a real memory store.

**There is no scheduled drift run.** The bridge runs the version in its lockfile,
so its tools change only in a pull request, and the required contract tests run
there. Run the live audit by hand when you update the package.

## Updating the package

The range `^0.19.3` allows 0.19.x only, and `npm ci` installs exactly what the
lockfile says. So **every** update is a pull request in this repository. There is no
Dependabot config here, so someone has to open it.

Run these in `mcp-sse-server/`:

| Update | Command |
| ------ | ------- |
| Patch (0.19.x) | `npm update @verygoodplugins/mcp-automem` |
| Minor (0.20.0, for example) | `npm install --save-prod @verygoodplugins/mcp-automem@^0.20.0` |

Then run `npm test`. A failure in `test/package-contract.test.js` is a decision to
review, not a number to update:

- **A new or renamed tool.** Decide whether read-only sign-ins may use it. They
  cannot until its name is added to `READ_ONLY_TOOLS` in `grants.js`.
- **A changed client call.** The bridge applies its timeouts, retries and logs by
  overriding `makeRequest`. A request that no longer goes through it gets none of
  them.

Expect a failure on the next minor version. The unreleased client checks health
outside `makeRequest`, so the health logs and the expected number of calls need a
look.
