# Testing Guide

This document describes the testing setup for AutoMem and how to run tests against different environments.

## Test Suite Overview

AutoMem has a comprehensive test suite covering:
- API endpoints
- Core functionality
- Consolidation engine
- Enrichment pipeline
- Integration tests

## Quick Commands

```bash
# Unit tests only (fast, no services required)
make test

# Integration tests (local Docker)
make test-integration

# Integration tests (live Railway server)
make test-live
```

## Pytest Markers

The suite now uses explicit markers:

- `unit`: Fast mocked tests (default classification).
- `integration`: Docker-backed local integration tests.
- `live`: Benchmarks/live-environment tests (opt-in).

Marker behavior:

- Any test not explicitly marked `integration` or `live` is auto-classified as `unit`.
- `make test` runs `-m unit`.
- `make test-integration` runs `-m integration` with the existing env-based gate.

## Test Types

```mermaid
flowchart TD
    Start{What are you<br/>testing?}

    Start -->|Code changes| CodeCheck{Changed<br/>API/DB logic?}
    Start -->|Pre-commit| PreCommit[Run: make test<br/>✅ Unit tests only<br/>⚡ Fast 10s]
    Start -->|Before deploy| PreDeploy{Have Railway<br/>deployed?}
    Start -->|Benchmarking| Benchmark[Run: make test-locomo<br/>📊 LoCoMo benchmark<br/>⏱️ 15-25 min]

    CodeCheck -->|No just refactor| PreCommit
    CodeCheck -->|Yes API/DB changes| Integration{Need real<br/>services?}

    Integration -->|Yes| Docker{Have Docker<br/>running?}
    Integration -->|No mock is fine| PreCommit

    Docker -->|Yes| LocalIntegration[Run: make test-integration<br/>🐳 Local Docker stack<br/>⏱️ 60s]
    Docker -->|No| LiveCheck{Have Railway<br/>access?}

    PreDeploy -->|Yes| LiveIntegration[Run: make test-live<br/>☁️ Test against Railway<br/>⏱️ 90s]
    PreDeploy -->|No| LocalIntegration

    LiveCheck -->|Yes| LiveIntegration
    LiveCheck -->|No| SetupDocker[Set up Docker first<br/>docker compose up]

    SetupDocker --> LocalIntegration

    LocalIntegration --> Success{Tests pass?}
    LiveIntegration --> Success
    PreCommit --> Success
    Benchmark --> BenchSuccess{Score acceptable?}

    Success -->|Yes| Commit[✅ Safe to commit/deploy]
    Success -->|No| Debug[🔍 Debug failures<br/>Check logs]

    BenchSuccess -->|Yes| Commit
    BenchSuccess -->|No| Optimize[🔧 Optimize recall logic]
```

### 1. Unit Tests
**Command**: `make test`

- Fast, isolated tests using mock/stub implementations
- No external services required
- Tests API logic, validation, edge cases
- Safe to run anytime
- Internally runs: `pytest -m unit`
- Ignores `.env` files, API tokens and provider settings such as `VOYAGE_API_KEY`, and uses placeholder embeddings. A test that needs a setting sets it itself.
- Fails a test that calls another machine, even if the code under test hides the error. See `tests/support/isolation.py`.

Tests marked `integration` or `live` keep the shell's settings and the `.env` files that the code loads, and may use the network.

### 2. Integration Tests (Local)
**Command**: `make test-integration`

- Tests against real Docker services (FalkorDB + Qdrant + API)
- Automatically starts services with test credentials
- Creates test memories tagged with `["test", "integration"]`
- Cleans up all test data after completion
- Requires: Docker, Docker Compose
- Internally runs: `pytest -m integration`

**What it does:**
1. Starts Docker services with `AUTOMEM_API_TOKEN=test-token`
2. Waits for services to be ready (5s)
3. Runs full integration test suite
4. Tests real database operations, embeddings, associations

### 3. Live Server Tests (Railway)
**Command**: `make test-live`

- Tests against the production Railway deployment
- Verifies local and live environments have matching behavior
- Prompts for confirmation before running (safety measure)
- Automatically fetches Railway credentials
- Requires: Railway CLI, linked project (`railway link`)

**Safety features:**
- Interactive confirmation required
- Only creates/modifies test memories with unique UUIDs
- All test data is cleaned up immediately
- Read-only operations for health checks and recalls

## Test Scripts

### Interactive Live Testing
```bash
./test-live-server.sh
```
Prompts for confirmation before running against production.

### Automated Live Testing
```bash
./test-live-server.sh --non-interactive
```
Non-interactive flag for CI/automation. The legacy `test-live-server-auto.sh` wraps this flag for backward compatibility.

### Manual Integration Testing
```bash
./run-integration-tests.sh
```
Runs integration tests with proper environment setup.

## Environment Variables

### Required for Integration Tests
- `AUTOMEM_RUN_INTEGRATION_TESTS=1` - enables integration tests
- `AUTOMEM_TEST_API_TOKEN` - API authentication token
- `AUTOMEM_TEST_ADMIN_TOKEN` - admin authentication token (optional for some tests)

### Optional Configuration
- `AUTOMEM_TEST_BASE_URL` - override API endpoint (default: `http://localhost:8001`)
- `AUTOMEM_ALLOW_LIVE=1` - required to test against non-localhost URLs
- `AUTOMEM_START_DOCKER=1` - auto-start Docker services
- `AUTOMEM_STOP_DOCKER=1` - auto-stop Docker after tests (default)

## Test Results

All tests are designed to pass cleanly with no unexpected warnings (filtered via `pytest.ini`). Use `make test`, `make test-integration`, or `make test-live` and rely on the `pytest` summary for the current counts.

## Comparing Local vs Live

To verify local Docker environment matches production:

```bash
# Run tests locally
make test-integration

# Run same tests against live
make test-live
```

Both should produce identical results, confirming:
- API responses match
- Authentication works correctly
- Database operations behave the same
- Embeddings are generated consistently

## Troubleshooting

### "API not available" error
The integration tests wait up to 10 seconds for the API to be ready. If services take longer:
- Check `docker compose ps` to see service status
- Check `docker compose logs flask-api` for startup errors
- Manually verify health: `curl http://localhost:8001/health`

### "Unauthorized" errors (401)
Ensure environment variables match:
- Local: `AUTOMEM_API_TOKEN=test-token`
- Docker: Set via `docker-compose.yml` environment section
- Railway: Check with `railway variables`

### Railway CLI issues
```bash
# Install Railway CLI
npm install -g @railway/cli

# Link to project
railway link

# Verify connection
railway status
```

## CI/CD Integration

For automated testing in CI:

```bash
# Unit tests (always safe)
make test

# Integration tests (if Docker available)
make test-integration

# Live tests (if Railway credentials available)
./test-live-server.sh --non-interactive
```

## LoCoMo Benchmark

AutoMem can be evaluated against the **LoCoMo benchmark** (ACL 2024), which tests long-term conversational memory across 10 conversations and 1,986 questions.

> **Evidence-assisted diagnostic, not QA accuracy.** This internal harness (`tests/benchmarks/test_locomo.py`) fetches each question's gold evidence dialogs by ID and scores answer overlap against them, together with whatever recall returned. The category-5 judge also sees that evidence. Its score is a regression signal between runs of this harness only. Do not cite it as accuracy or compare it with published LoCoMo QA results. The neutral Agent Memory Benchmark LoCoMo result is a separate measurement; see [`benchmarks/EXPERIMENT_LOG.md`](../benchmarks/EXPERIMENT_LOG.md).

### LoCoMo Cat-5 Judge

Category 5 uses evidence-grounded complex reasoning and is opt-in for cost reasons.

```bash
# Default: categories 1-4 scored, category 5 skipped
make bench-eval BENCH=locomo-mini CONFIG=baseline

# Enable cat-5 judge with env var
BENCH_JUDGE_MODEL=gpt-5.4-mini-2026-03-17 make bench-eval BENCH=locomo-mini CONFIG=baseline

# Direct runner: 1 conversation, judge enabled
./test-locomo-benchmark.sh --conversations 0 --judge --output benchmarks/results/locomo-smoke.json

# Direct runner: mini mode (same 2 conversations as locomo-mini)
./test-locomo-benchmark.sh --conversations 0,1 --judge --output benchmarks/results/locomo-mini.json
```

Relevant flags for `./test-locomo-benchmark.sh`:

- `--conversations I,J,...` runs only the selected **0-based** conversation indices from `locomo10.json`. Default: all 10 conversations. Example: `0` runs the first conversation only; `0,1` is the same 2-conversation scope as `locomo-mini`.
- `--judge` enables category-5 judging. Default: disabled.
- `--judge-model MODEL` enables category-5 judging and uses `MODEL`. Default when judge is enabled: `gpt-5.4-mini-2026-03-17`, unless overridden by `BENCH_JUDGE_MODEL`.
- `--output PATH` saves JSON results to `PATH`. Default: no output file is written.
- `--recall-limit N` sets memories recalled per question. Default: `10`.
- `--live` runs against Railway instead of local Docker. Default: local Docker.
- `--no-cleanup` keeps benchmark test data after the run. Default: cleanup enabled.

`make bench-eval` wraps the snapshot-based benchmark flow and always writes results to `benchmarks/results/<bench>_<config>_<timestamp>.json`.

If the judge is disabled, category 5 remains `N/A`. If the judge is enabled but evidence is missing or the LLM response is invalid, the affected category-5 questions are skipped rather than counted wrong.

### What is LoCoMo?

LoCoMo evaluates AI systems' ability to remember and reason across very long conversations (300+ turns). It measures performance across 5 categories:

1. **Single-hop Recall** (Category 1) - Simple fact retrieval: "What is Caroline's identity?"
2. **Temporal Understanding** (Category 2) - Time-based queries: "When did Caroline move to Sweden?"
3. **Multi-hop Reasoning** (Category 3) - Connecting multiple memories: "What fields would Caroline pursue in education?"
4. **Open Domain** (Category 4) - General knowledge questions
5. **Complex Reasoning** (Category 5) - Advanced inference tasks

Published LoCoMo QA results such as CORE's **88.24%** are not comparable with this harness, because its score is evidence-assisted (see the note above).

Dated results for this harness live in one place: [`benchmarks/EXPERIMENT_LOG.md`](../benchmarks/EXPERIMENT_LOG.md). The [README benchmark table](../README.md#proven-where-long-context-gets-hard) lists the current headline numbers.

### Running the Benchmark

```bash
# Quick commands
make test-locomo              # Run locally against Docker
make test-locomo-live         # Run against Railway deployment

# With options
./test-locomo-benchmark.sh --recall-limit 20 --output results.json
./test-locomo-benchmark.sh --live --no-cleanup
```

### What the Benchmark Tests

1. **Memory Storage**: Loads ~10,000 dialog turns from 10 conversations
2. **Hybrid Recall**: Tests semantic + keyword + tag-based retrieval
3. **Graph Relationships**: Evaluates multi-hop reasoning via relationship traversal
4. **Temporal Queries**: Tests time-based memory filtering
5. **Answer matching**: Checks whether the expected answer appears in the recalled memories plus the question's gold evidence dialogs, which the harness fetches by ID. This makes the score an evidence-assisted diagnostic, not QA accuracy.

### Performance Expectations

The benchmark takes approximately:
- **Local Docker**: 10–20 minutes
- **Railway**: 15–25 minutes (network latency)

Memory usage:
- **FalkorDB**: ~6,000–10,000 nodes
- **Qdrant**: ~6,000–10,000 vectors (1024 dimensions by default with `voyage-4`; older/OpenAI setups may use 768 or 3072)

### Interpreting Results

Example benchmark output:
```text
📊 FINAL RESULTS
Run label: evidence-assisted diagnostic, not QA accuracy
🎯 Overall score (evidence-assisted diagnostic, not QA accuracy): NN.NN% (correct/1986)
⏱️ Total Time: ...
💾 Total Memories Stored: ...

📈 Category Breakdown excerpt:
  Complex Reasoning        : NN.NN% (correct/446)

```

See `benchmarks/EXPERIMENT_LOG.md` for the full per-category table. If you run without the judge, category 5 will show as `N/A`.

Current baselines and methodology notes live in `benchmarks/EXPERIMENT_LOG.md`.

## Current-State Recall Smoke

Use `make bench-current-state` as the no-LLM regression gate for recall state
semantics. It covers active, expired, future, archived, invalidated, evolved,
contradictory, replacement, and tag-gated replacement cases, plus the public
`state_mode=current|history` contract.

The smoke target is deterministic and runs against unit fixtures, so it is
appropriate for every recall contract change. Use LongMemEval or LoCoMo only
when the change affects ranking, scoring, entity expansion, or answer quality.

## LongMemEval Benchmark

AutoMem also includes a LongMemEval harness for milestone validation against the ICLR 2025 long-term memory dataset. Treat prefix slices as smoke tests only; cite the canonical full run or the stratified representative mini for current results.

Reports and result analysis include `task_averaged.accuracy`, the unweighted mean
of the six canonical question-type accuracies, alongside overall accuracy.
Abstention questions contribute to their base type, and unknown types remain in
existing metrics but do not enter this mean. If any canonical type is absent,
including an empty run, this field is JSON `null` and the report prints
`Task-averaged Accuracy: n/a`. Existing metrics and historical results retain
their values. The aggregation formula matches upstream LongMemEval, but
comparisons also require compatible datasets and evaluation policies.

```bash
# Representative judged mini: stratified 5 questions per question type (30 total)
make bench-mini-longmemeval

# Prefix smoke only; biased by dataset order
./test-longmemeval-benchmark.sh --max-questions 20

# Full local run
make test-longmemeval

# Full live Railway run
make test-longmemeval-live
```

Answer-construction prompt variants are harness-only experiments. The
`evidence-answer` config enables an explicit evidence-first answer prompt for
#200 probes; it does not change `/recall`, graph expansion, vector retrieval, or
production API behavior. As of the 2026-07-07 mini A/B, `evidence-answer`
trailed the same-day `temporal-answer` control, so it is not a promoted
LongMemEval default.

Dated LongMemEval results, from both the internal harness and the neutral Agent Memory Benchmark, live in [`benchmarks/EXPERIMENT_LOG.md`](../benchmarks/EXPERIMENT_LOG.md). The [README benchmark table](../README.md#proven-where-long-context-gets-hard) lists the current headline numbers.

For future published LongMemEval results, use the pinned judge policy in [`docs/BENCHMARK_JUDGE_POLICY.md`](BENCHMARK_JUDGE_POLICY.md) so runs remain comparable over time. The primary answerer is `gpt-5-mini`; `gpt-4o` is legacy continuity only and should be labeled as such. Result metadata distinguishes the answer model (`answerer_model` / `llm_model`) from the judge model (`judge_model`, currently `gpt-5.4-mini-2026-03-17` when `--llm-eval` is enabled).

## BEAM Benchmark

BEAM experiments currently live in [`automem-evals`](https://github.com/verygoodplugins/automem-evals), because the harness is exploratory and wraps the upstream memory-benchmarks runner through an AutoMem shim. The durable findings are summarized here because official benchmark claims and docs references belong in this repo.

The neutral Agent Memory Benchmark BEAM results (100k to 10M) are a different setup; see the AMB section of [`benchmarks/EXPERIMENT_LOG.md`](../benchmarks/EXPERIMENT_LOG.md). The exploratory BEAM 100K shim results below are diagnostics only:

| Setup | Scope | Score | Notes |
|------|-------|-------|-------|
| V1 raw-dialogue shim | 20 conversations, 400 questions | **76.25% (305/400)**, avg 0.677 | `gpt-5-mini` answerer/judge, top-k 200, zero errors. |
| V2 fact-extraction shim | 20 conversations, 400 questions | **73.75% (295/400)**, avg 0.653 | -2.50pp vs V1 overall. Abstention and knowledge_update improved; event_ordering and information_extraction regressed. |

Do not read the BEAM 100K number as an apples-to-apples product comparison with mem0's published 1M/10M results. The 100K tier is an easier retrieval setting, and the shim/judge setup differs from the published comparison target. It is useful as a failure-mode and regression signal.

## Benchmark Ownership

`automem` is the canonical home for official benchmark harnesses, published baselines, and any benchmark numbers referenced in docs, CI, or release notes.

Use the separate `automem-evals` repo for:
- ruleset experimentation
- scenario authoring and seeded corpora
- cross-agent or cross-backend comparisons
- bulky timestamped result artifacts and exploratory writeups

Memora/FAMA and WRIT runs remain diagnostic unless their scenario, harness,
and result artifacts are promoted into this repo's official benchmark flow and
recorded in `benchmarks/EXPERIMENT_LOG.md`.

If you are building an external eval harness against local AutoMem, use the contract in [`EVALS_CONTRACT.md`](EVALS_CONTRACT.md) and treat this repo as the system under test.

### AutoMem's Advantages

AutoMem is expected to perform well due to:

1. **Richer Graph**: 11 relationship types, beyond simple temporal-link-only baselines
   - `RELATES_TO`, `LEADS_TO`, `OCCURRED_BEFORE`
   - `PREFERS_OVER`, `EXEMPLIFIES`, `CONTRADICTS`
   - `REINFORCES`, `INVALIDATED_BY`, `EVOLVED_INTO`
   - `DERIVED_FROM`, `PART_OF`

2. **Hybrid Search**: Vector + keyword + tags + importance + time
   - Designed to recover both semantic matches and explicit structured context
   - Useful for testing graph/vector tradeoffs against snapshot-based evals

3. **Background Intelligence**:
   - Entity extraction for structured queries
   - Pattern detection for common themes
   - Consolidation for improved relevance

4. **Dual Storage**: FalkorDB + Qdrant provides redundancy and complementary retrieval

### Benchmark Setup

The LoCoMo benchmark is automatically cloned during first run:
```bash
tests/benchmarks/locomo/
├── data/
│   └── locomo10.json          # 10 conversations, 1,986 questions
├── task_eval/                 # Evaluation utilities
└── README.MD                  # Benchmark documentation
```

### Troubleshooting

**"LoCoMo dataset not found"**
```bash
cd tests/benchmarks
git clone https://github.com/snap-research/locomo.git
```

**Low accuracy scores**
- Check if enrichment pipeline is enabled
- Verify OpenAI API key is set (for embeddings)
- Increase `--recall-limit` (default: 10)
- Review individual question results in output JSON

**Timeout errors**
- Reduce batch size in config
- Increase pause between batches
- Use Railway for better performance

### Research Citation

```bibtex
@article{maharana2024evaluating,
  title={Evaluating very long-term conversational memory of llm agents},
  author={Maharana, Adyasha and Lee, Dong-Ho and Tulyakov, Sergey and Bansal, Mohit and Barbieri, Francesco and Fang, Yuwei},
  journal={arXiv preprint arXiv:2402.17753},
  year={2024}
}
```

---

## Best Practices

1. **Always run unit tests** before committing
2. **Run integration tests** when changing API logic or database operations
3. **Run live tests** before deploying to verify no regressions
4. **Check test coverage** with `pytest --cov` (requires pytest-cov)
5. **Review test output** - integration tests show actual API responses
6. **Run LoCoMo benchmark** before major releases to validate memory performance
