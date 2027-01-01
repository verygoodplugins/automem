# Synthetic recall on pull requests

The [hosted check](../.github/workflows/synthetic-recall.yml) compares GitHub's proposed merge with its first parent, the base commit GitHub merged onto. It uses the same [probe](../tests/ci_recall_probe.py) on both revisions. Each side imports its own Flask application and test doubles in a fresh Python process. The processes disable dotenv discovery and just-in-time enrichment and use a fixed two-dimensional vector. The workflow needs read-only contents access. It never uses a private dataset, service endpoint, shared cache or persistent runner.

Each revision receives ten repetitions of each case. The small suite covers temporal filtering, historical recovery and invalidation. Changes to the Python package, application, consolidation, tests, benchmark scripts, requirements or this workflow add a supersession chain, scoped inline relations, historical links and expansion.

Read the table in the Actions job summary. Complete evidence is the fraction of requests containing every required ID and payload. The proposed merge must recover all required evidence and show zero stale or future responses in current mode, wrong-scope responses or duplicate ranked IDs. The stale and scope checks allow only a bare ID for redacted inline memories. The expansion case requires a ranked neighbor from a single synthetic vector hit. If the base probe cannot run, the table marks it unavailable and enforces the same absolute candidate requirements. The counts measure repeated synthetic requests, not independent samples. Response size is the mean JSON body size in bytes. Nearest-rank p95 includes Flask request handling and serialization. Neither measurement blocks a PR.

To reproduce, use a clean checkout of the candidate, activate the Python 3.12 development environment, and run from the root with a locally available base.

```sh
BASE_SHA=$(git rev-parse origin/develop) bash scripts/bench/check_synthetic_recall.sh
python -m pytest -q tests/test_recall_summary.py
```

This is a deterministic contract test using in-memory stores. It does not measure embedding quality, MCP tokens or database latency. Official benchmark results remain in the benchmark experiment log. Larger synthetic experiments run separately on operator-approved revisions. PRs cannot enqueue work there.

## PR reports

After this workflow lands on `develop`, a separate [reporter](../.github/workflows/recall-report.yml)
posts a synthetic verdict, measured deltas, source revisions and the run link on same-repository
PRs to `develop`. The original comparison still runs read-only. The reporter runs trusted
default-branch code on a new hosted runner. It reads only an aggregate check annotation
from the corresponding job attempt. It never downloads PR artifacts or runs PR code.
Treat numbers from PR code as diagnostics. Inspect changes to the probe before relying on them.

A pass requires both revisions, a successful comparison and all absolute candidate checks.
A missing baseline or ambiguous metrics cannot pass. A cancelled run, a changed head or base,
a closed PR, a fork or a run without a unique PR association gets no comment. A rerun
can add another dated comment. The original comparison job remains the PR check.
Neither the report nor its status satisfies a judged benchmark requirement.

## Operator-submitted results

A maintainer can separately submit the same 70-request comparison from an approved,
disposable lab. This is a manual transfer of numeric aggregates by a trusted operator.
The operator is responsible for provenance. A receipt does not authenticate the machine.
The existing CPU lab only allows its pinned jobs. This workflow grants no lab access
and cannot turn an annual replay into a PR comparison.

In an approved clean checkout of a reviewed two-parent merge, use the same test
environment as the hosted probe. The receipt is written outside the repo. Compare both
parent SHAs and inspect the aggregate values before submission. A measured regression
returns a nonzero exit and can still produce a report. A failed setup cannot pass.

```sh
out=$(mktemp -d)
BASE_SHA=$(git rev-parse HEAD^1) RECALL_PR=282 RECALL_RECEIPT="$out/metrics.json" \
    bash scripts/bench/check_synthetic_recall.sh
```

From an authenticated operator workstation, after review, submit only the approved
aggregate receipt. Keep GitHub credentials off the lab host.

```sh
gh workflow run recall-report.yml --repo verygoodplugins/automem --ref develop \
    -f receipt="$(cat "$out/metrics.json")"
```
