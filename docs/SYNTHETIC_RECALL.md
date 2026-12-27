# Synthetic recall on pull requests

The [hosted check](../.github/workflows/synthetic-recall.yml) compares the pull request base with GitHub's proposed merge. It uses the same [probe](../tests/ci_recall_probe.py) on both revisions. Each side imports its own Flask application and test doubles in a fresh Python process. The processes disable dotenv discovery and just-in-time enrichment and use a fixed two-dimensional vector. The workflow needs read-only contents access. It never uses a private dataset, service endpoint, shared cache or persistent runner.

Each revision receives ten repetitions of each case. The small suite covers temporal filtering, historical recovery and invalidation. Changes to the Python package, application, consolidation, tests, benchmark scripts, requirements or this workflow add a supersession chain, scoped inline relations, historical links and expansion.

Read the table in the Actions job summary. Complete evidence is the fraction of requests containing every required ID and payload. The proposed merge must recover all required evidence and show zero stale or future responses in current mode, wrong-scope responses or duplicate ranked IDs. The stale and scope checks allow only a bare ID for redacted inline memories. The expansion case requires a ranked neighbor from a single synthetic vector hit. If the base probe cannot run, the table marks it unavailable and enforces the same absolute candidate requirements. The counts measure repeated synthetic requests, not independent samples. Response size is the mean JSON body size in bytes. Nearest-rank p95 includes Flask request handling and serialization. Neither measurement blocks a PR.

To reproduce, use a clean checkout of the candidate, activate the Python 3.12 development environment, and run from the root with a locally available base.

```sh
BASE_SHA=$(git rev-parse origin/develop) bash scripts/bench/check_synthetic_recall.sh
python -m pytest -q tests/test_recall_summary.py
```

This is a deterministic contract test using in-memory stores. It does not measure embedding quality, MCP tokens or database latency. Official benchmark results remain in the benchmark experiment log. Larger synthetic experiments run separately on operator-approved revisions. PRs cannot enqueue work there.
