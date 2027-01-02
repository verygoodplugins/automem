# AutoMem Experiment Log

Tracks recall quality experiments with before/after benchmark results.

**Internal-harness baselines** in this log are created with Voyage 4 embeddings
(`EMBEDDING_PROVIDER=voyage`, `VECTOR_SIZE=1024`) on the snapshot-based bench
infrastructure (PR #97, merged 2026-03-02). These are AutoMem's *own* LoCoMo /
LongMemEval harness — engineering baselines, **not** the neutral Agent Memory
Benchmark. For the current outbound/release numbers (the neutral AMB run on
FastEmbed `bge-base-en-v1.5` 768d with a Gemini answerer + judge), see the
**Neutral Agent Memory Benchmark (AMB)** section immediately below.

## Neutral Agent Memory Benchmark (AMB) — 0.16.0

Everything else in this log is AutoMem's **internal** LoCoMo / LongMemEval
harness. For **outbound / release claims**, the current numbers come from the
neutral [Agent Memory Benchmark](https://automem.ai/benchmarks) (AMB, by
vectorize-io) — a third-party harness AutoMem does not control. These supersede
the internal-harness numbers for all outbound use.

**Regime stamp (always cite with the numbers):** AMB neutral harness, Gemini
answerer (`gemini-3.1-pro-preview`) + Gemini judge (`gemini-2.5-flash-lite`),
single-query / RAG mode. AutoMem provider: self-spinning Docker (FalkorDB +
Qdrant), **FastEmbed-local `bge-base-en-v1.5` (768d)**, no embedding API keys,
`ENRICHMENT_ENABLED=false`. Run name `automem-sub`.

**BEAM — the apples-to-apples axis** (same benchmark, same harness vs published
competitors). Rubric-mean (0 / 0.5 / 1 per item, averaged — a different scale
than the pass/fail Core-3 benchmarks):

| Split | AutoMem (95% CI) | Honcho | Δ vs Honcho | Mean ctx tokens |
|-------|------------------|--------|-------------|-----------------|
| beam/100k | 67.5% (×3, spread 1.8pp) | 63.0% | **+4.5pp** | ~3.8k |
| beam/500k | 65.6% ±2.8 (n=700) | 64.9% | +0.7pp | ~3.9k |
| beam/1m | 63.8% ±2.7 (n=700) | 63.1% | +0.7pp | ~3.9k |
| beam/10m | **57.4% ±5.5 (n=200)** | **40.6%** | **+16.8pp** | ~3.9k |

Only the 10M gap (+16.8pp) is larger than AutoMem's 95% CI (±5.5pp). The 500k
and 1M gaps (+0.7pp) sit inside AutoMem's CIs (±2.8pp and ±2.7pp), so those
tiers show no measurable difference from Honcho. The 100k row reports a
three-run spread rather than a CI, so it gets no significance call. Do not
describe AutoMem as ahead of Honcho on every BEAM tier.

AutoMem degrades gracefully (67.5% → 57.4%, −10pp across a 100× haystack
increase) where Honcho collapses (63.0% → 40.6% — flat through 1M, then a cliff
at 10M). Clear **#2 on BEAM** behind vectorize's own Hindsight (~73→64% across
the curve). The **10M result is the centerpiece:** at 10M tokens context-stuffing
is physically impossible, so the score reflects retrieval architecture, not
context window. Efficiency is architectural — AutoMem feeds **~2.6–4.8k** mean
context tokens to the answerer at every scale vs the board leader's 17–27k.

**Core-3 (conversational) — AutoMem trails the leaders (the honest other half):**

| Split | AutoMem (95% CI) | Hindsight (yardstick) |
|-------|------------------|------------------------|
| locomo/locomo10 | 85.1% ±1.8 (n=1540) | 92% |
| longmemeval/s | 74.4% ±3.8 (n=500) | 94.6% |
| personamem/32k | 76.1% ±3.4 (n=589) | 86.6% |

AutoMem's strength is large-context BEAM scaling + token efficiency, **not**
verbatim conversational recall. Honcho's Core-3 numbers are self-reported on its
own harness (directional, not head-to-head) — only BEAM is the clean comparison;
Hindsight is the apples-to-apples Core-3 yardstick (same AMB harness).

**Status — submitted, not official.** AMB results are submitted to the neutral
board; the vectorize-io provider PR ([#24](https://github.com/vectorize-io/agent-memory-benchmark/pull/24))
is **under review**. Frame as "submitted, PR under review" and "run it yourself"
— never "live/official on the leaderboard" until the PR merges. Outputs are committed and public; `AUTOMEM_REPRODUCE.md`
gives one command per split, and the public GHCR image
(`ghcr.io/verygoodplugins/automem:amb-v1`) self-spins the full stack with no API
keys. **No cross-system latency/speed claims** — AMB timings are AutoMem's own
hardware only.

**Canonical homes:** the full per-tier head-to-head and reproducibility recipe
live on [automem.ai/benchmarks](https://automem.ai/benchmarks); the full
per-split run summary lives in `automem-evals`
(`data/results/SUMMARY-amb-submission-2026-06.md`).

## Tiered Benchmarking

| Tier | Benchmark | Runtime | Cost | When to use |
|------|-----------|---------|------|-------------|
| 0 | `make test` (unit) | 30s | free | Every change |
| 0 | `make bench-current-state` (state-aware recall smoke) | <30s | free | Recall state contract changes |
| 1 | `locomo-mini` (2 convos, 304 Qs) | 2-3 min | free / ~$0.20 with judge | Rapid iteration |
| 2 | `locomo` (10 convos, 1986 Qs) | 5-10 min | free / ~$1-3 with judge | Before merge |
| 3 | `longmemeval-mini` (stratified 30 Qs) | 15 min | ~$1 | Scoring/entity changes |
| 4 | `longmemeval` (500 Qs) | 1-2 hr | ~$10 | Milestones only |

## Results

Internal-harness headline results (engineering baselines — superseded for
outbound/release claims by the **Neutral Agent Memory Benchmark (AMB)** section
above). The current internal numbers come from the
[2026-10-22 combined post-merge baseline](#2026-10-22-combined-post-merge-baseline-complete-23-october)
([manifest](baselines/postmerge-20261022.json)):

| Date | Benchmark | Scope | Score | Regime | Notes |
|------|-----------|-------|-------|--------|-------|
| 2026-10-22 | LongMemEval-S | 500 questions | **85.40% (427/500)** QA accuracy | Voyage `voyage-4` 1024d; `gpt-5-mini` answerer; `gpt-5.4-mini-2026-03-17` judge | Six-task macro accuracy 83.60%; any-support Recall@5 97.6% (488/500). |
| 2026-10-22 | LongMemEval mini | 30 questions, stratified 5 per type | **70.00% (21/30)** QA accuracy | Same as LongMemEval-S | Stratified canary; do not compare to legacy prefix slices. |
| 2026-10-22 | LoCoMo full | 10 conversations, 1986 questions | **85.10% (1690/1986)**, evidence-assisted diagnostic, **not QA accuracy** | Voyage `voyage-4` 1024d; no answer model (deterministic matching against recall plus gold evidence dialogs); `gpt-5.4-mini-2026-03-17` judges category 5 only | 444 judge calls, zero errors/skips. See [LoCoMo harness: evidence-assisted diagnostic](#2026-11-14-locomo-harness-evidence-assisted-diagnostic-not-qa-accuracy). |

The May 2026 publication verification runs (LongMemEval 87.00%, LoCoMo
84.74%) stay in the detailed history below as dated historical rows.

Detailed experiment history:

| Date | Issue/PR | Branch | LoCoMo-mini | LoCoMo-full | LME-mini | LME-full | Notes |
|------|----------|--------|-------------|-------------|----------|----------|-------|
| 2026-03-02 | baseline | main | 76.97% (234/304) | 80.06% (1590/1986) | -- | -- | Voyage 4, 1024d. Health: DEGRADED (low score variance) |
| 2026-03-02 | #73 | exp/73-min-score-threshold | 76.97% (+0.0) | -- | -- | -- | min_score + adaptive floor. No regression. Needs #78 for impact |
| 2026-03-02 | PR #80 | jescalan/feat/enhanced-recall | BLOCKED | -- | -- | -- | Merge conflicts with main (recall.py), needs rebase before eval |
| 2026-03-02 | PR #87 | jescalan/feat/write-time-dedup | 76.97% (+0.0) | -- | -- | -- | Write-time dedup gate. Neutral on recall (expected) |
| 2026-03-02 | #78 | exp/78-decay-fix | 76.97% (+0.0) | 79.51% (-0.55) | -- | -- | Decay rate 0.1→0.01, importance floor, archive filter. Within variance. Impact is on production (rehabilitated via rescore) |
| 2026-03-10 | pre-refactor | main (@ 795368a) | 76.97% (+0.0) | -- | -- | -- | Baseline re-confirmed after #73, #78, #115, #116 merged. Stable. Pre-relation-tier-refactor checkpoint. |
| 2026-03-10 | eval-fix | docs/benchmark-agent-guidelines | **89.27% (208/233)** | -- | -- | -- | Fix temporal matching (answer vs memory dates) + skip cat5 (no ground truth). Honest corrected baseline after evaluator fixes. |
| 2026-03-10 | cat5-judge | feat/bench-cat5-judge | **89.80% (273/304)** | **87.56% (1739/1986)** | -- | -- | Opt-in GPT-4o judge for cat5. Full run scored cat5 at 95.74% (427/446) with 0 judge skips/errors; added 90s OpenAI request timeout to prevent stuck full runs. |
| 2026-03-10 | main-refresh (no judge) | main | **89.36% (210/235)** | -- | -- | -- | Fresh current-main rerun before PR #80 experiment. Comparison anchor for judge-off. |
| 2026-03-10 | main-refresh (judge) | main | **90.13% (274/304)** | -- | -- | -- | Fresh current-main rerun with `BENCH_JUDGE_MODEL=gpt-4o`. Comparison anchor for judge-on. |
| 2026-03-11 | PR #80 port (no judge) | exp/pr80-enhanced-recall-v2 | 85.53% (201/235) | -- | -- | -- | BM25 + query expansion + rerank port. Regressed **-3.83pp** vs fresh main. Open-domain -11.4pp. Runtime 7.4x. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | PR #80 port (judge) | exp/pr80-enhanced-recall-v2 | 88.16% (268/304) | -- | -- | -- | Same branch with GPT-4o cat5 judge. Regressed **-1.97pp** vs fresh main. Runtime 10.2x. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | PR #80 BM25-only f10 | exp/pr80-bm25-only-f10 | 88.09% (-1.28) | -- | -- | -- | Best config variant, still regressed. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | PR #80 BM25-only f20 | exp/pr80-bm25-only-f20 | 87.66% (-1.70) | -- | -- | -- | More BM25 results = more dilution. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | PR #80 BM25+rerank top5 | exp/pr80-bm25-rerank-top5 | 87.23% (-2.13) | -- | -- | -- | Reranking didn't recover regression. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | PR #80 BM25+rerank top10 | exp/pr80-bm25-rerank-top10 | 86.81% (-2.55) | -- | -- | -- | Wider rerank window = worse. → [postmortem](postmortems/2026-03-11_pr80_enhanced_recall.md) |
| 2026-03-11 | #74 entity expansion | exp/74-entity-expansion-precision-v1 | 89.36% (+0.0) | -- | -- | -- | Hub-node detection. Zero delta — benchmark doesn't exercise graph expansion. → [postmortem](postmortems/2026-03-11_issue74_entity_expansion_precision.md) |
| 2026-03-12 | #79 (PR #125) | exp/79-priority-ids-fetch-v1 | 89.36% (+0.0) | -- | -- | -- | Bug fix: priority_ids now fetches by ID. Merged. → [postmortem](postmortems/2026-03-12_issue79_priority_ids_fetch.md) |
| 2026-04-23 | #128 | fix/128-recall-keyword-scoring-dead-for-vector-results-adaptive-floor-too-aggressive | **85.53% (201/235)** | -- | -- | -- | Content keyword fallback + gentler adaptive floor. Improved **+3.40pp** vs the same-day baseline (`82.13%`, `193/235`) with no sampled question-level regressions across conv-26/conv-30. |
| 2026-04-23 | #128 full judge | fix/128-recall-keyword-scoring-dead-for-vector-results-adaptive-floor-too-aggressive | -- | **83.99% (1668/1986)** | -- | -- | Full judge-on rerun after harness fixes; category-5 judge model was `gpt-5.1`. Judge preflight passed and cat-5 scored **92.83% (414/446)** with **0 skips**. Improves **+3.93pp** vs full baseline (`80.06%`, `1590/1986`), so #128 is strong enough to move forward to broader validation. |
| 2026-04-23 | #142 | fix/142-expansion-tag-filter | -- | 77.30% (-0.07) | -- | -- | Expansion tag-filter bypass. Effectively flat vs pre-fix `77.37%` — canonical configs don't exercise `expand_relations`. Validated via scoped repro + helper/API tests. |
| 2026-04-26 | LongMemEval harness | fix/longmemeval-harness-resume-and-stratified-mini | -- | -- | **60.0% (18/30)** | **86.20% (431/500)** | Historical canonical milestone. Full recall@5 **97.20% (486/500)**; `judge_errors=0`, `memory_ingest_failures=0`. Superseded for publication claims by the 2026-05-17 verification run. |
| 2026-05-17 | Publication verification | feat/automem-arxiv-publication | **85.20% (259/304)** | **84.74% (1683/1986)** | **70.00% (21/30)** | **87.00% (435/500)** | Fresh local publication reruns. LoCoMo full used pinned `gpt-5.4-mini-2026-03-17` judge, 444 judge calls, 0 skips/errors, estimated judge cost `$0.7909`, artifact `benchmarks/results/locomo_baseline_20260517_193934.json`, sha256 `a75816e9a6d3302c22b34852b75ac19a9d9f5cb27d1a109e0af7e49359330716`. LongMemEval full used `gpt-5-mini` answerer + `gpt-5.4-mini-2026-03-17` judge, recall@5 **97.00% (485/500)**, `memory_ingest_failures=0`, `judge_errors=0`, `publishable=true`, artifact `benchmarks/results/longmemeval-full-publication-20260518.json`, sha256 `ed6f7cf69b7be6fa0050536ec2b0f947f5510afd8c2a374b3fafb9cde009da75`. |
| 2026-06-06 | main-refresh (no judge) | main @ b1df86c | **83.40% (196/235)** | -- | -- | -- | Same local `.env`, snapshot eval after #173. Comparison anchor for PR #124/#72 hardening; cat-5 judge disabled, so 69 complex questions are skipped and the result is directional. |
| 2026-06-06 | PR #124 + #72 hardening | feat/entity-identity-hardening | **83.40% (+0.0)** | **81.71% (1260/1542)** | -- | -- | Entity quality gates, safe Entity-node migration/dedup, current-state identity synthesis, and disabled scheduled synthesis. Flat vs same-env main on LoCoMo-mini; full run is judge-off with 444 cat-5 questions skipped, so focused graph/entity regressions carry the entity-pollution risk. |
| 2026-06-11 | Ranking release (develop) | develop @ 0b522a9 | -- | -- | **43.3% (13/30)**, recall@5 30/30 | **86.00% (430/500)**, recall@5 **96.60% (483/500)** | Full judged run, ship config (`RECALL_RECENCY_BIAS=auto`, harness `temporal-answer`); `gpt-5-mini` answerer + pinned `gpt-5.4-mini-2026-03-17` judge; `judge_errors=0`, `memory_ingest_failures=0`. Artifact `lme_full_ship_20260611.json` (sha256 `1e53f71…`). **Recall is the deterministic signal**; the accuracy delta vs the 2026-05-17 run (87.00%) is within answerer noise (±1pp replicate). Churn attribution shows the April 97.2% recall floor is stale — current main at defaults measures ~97.0% (485/500 est). Mini-floor row (43.3%) is the judge-off develop canary, not comparable to judged rows. → full forensic breakdown: [2026-06-11 ranking release: recall churn attribution](#2026-06-11-ranking-release-recall-churn-attribution). |
| 2026-07-04 | PR #205 infra-gated validation | fix/recall-overfetch-and-artifact-exclusion @ b9d89c2 | -- | **83.98% (1295/1542)** | -- | -- | Candidate-pool sizing + artifact exclusion validation on an isolated production-clone worktree. Directionally above prior main judge-off baseline `81.58% (1258/1542)`, but not a same-run A/B. Recall Quality Lab was non-regressing, not improving: `fix_v1` vs `baseline_pr205_legacy` both NDCG@10 **0.029**, Recall@10 **0.045**, distractor@10 **0.000**; latency 189ms vs 204ms. Sweep `RECALL_VECTOR_OVERFETCH=1,2,4,8`: 1/2/4 tied on quality, 8 slightly lower NDCG **0.028**. Local smoke excluded `MetaPattern` rows, but failed the unscoped positive-id check (`ee830782` absent up to limit 100; rank 2 when scoped to `tags=lennard`). Live PR validation skipped because Railway production was `f207a40` from PR #213 and did not contain `b9d89c2`. |
| 2026-07-07 | #200 evidence-answer prompt probe | fix/200-longmemeval-answer-construction | -- | -- | control `temporal-answer` **80.00% (24/30)**, recall@5 30/30; best `evidence-answer` **73.33% (22/30)**, recall@5 30/30 | -- | Harness-only answer-construction experiment; no server recall/vector/graph changes. Direct Python harness used against healthy local API because the shell wrapper's Docker guard failed while `localhost:8001/health` was healthy. Evidence prompt variants were worse than same-day temporal control (`66.67%`, `66.67%`, then `73.33%`), so full LongMemEval was skipped and #200 should stay open. LLM diagnosis: temporal control answer-construction **5/6** failed-but-retrieved; best evidence prompt **7/8**, with rank-1 abstentions down 2→1 but total misses up. Ignored artifacts under `benchmarks/results/issue200/`. |
| 2026-10-21 | PR #266 control (no judge) | main @ 3caa9d5 | **82.98% (195/235)** | **78.47% (1210/1542)** | -- | -- | Fresh isolated snapshot evaluation, Voyage `voyage-4` 1024d, current official harness; 69/444 category-5 questions excluded. Baseline mini/full wall times 140.622s/671.313s. See [comparison receipt](baselines/pr266-tag-prefix-20261021.json). |
| 2026-10-21 | PR #266 prefix filters (no judge) | fix/tag-prefix-filtering @ e360619 | **82.98% (195/235)** | **78.27% (1207/1542)** | -- | -- | Same settings and fresh snapshots: mini **0.00pp**, full **-0.19pp** (four lost/one gained QA rows). Candidate mini/full 147.051s/685.356s. Controlled shared-store replay with identical Python hash seed matches both refs on all five changed rows; the original full delta accompanies preexisting process-dependent query decomposition. Details below. |
| 2026-11-11 | PR #285 original text (no judge) | develop `1a7ba1a` / candidate `4431d20` mini, `8fb5621` full | **197/235 both** | **1206/1542 → 1207/1542** | -- | -- | Fresh isolated local BGE-768; 69/444 judge-dependent questions skipped, respectively. Strict API and driver audits passed, including zero replacement-query failures or timeouts. Native scorer augments recalled context with labeled evidence. These are directional diagnostics, not official judged scores or buried-text tests. |
| 2026-11-13 | PR #288 expansion limit (no judge) | develop `2a52c48` / candidate `281ac19` | **197/235 both** | **1206/1542 both** | -- | -- | Matched isolated local BGE-768 runs; no paired verdict changes, with 69/444 judge-dependent questions skipped. Strict API and driver audits passed. Gold evidence augmentation and absence of memory relations limit interpretation; see details below. |
| 2026-11-13 | `VOYAGE_INPUT_TYPES=query` default (no judge) | develop `2a52c48` + PR #289 | -- | **78.31% → 78.44% (+0.13)** | -- | -- | Evidence-assisted diagnostic, not QA accuracy (see the 2026-11-14 relabel). automem-evals gated-flag sweep, Voyage `voyage-4` 1024d, LoCoMo10 categories 1-4 (1,542 questions), same-stack `off` vs `query`: 15 gained / 13 lost (sign p = 0.85), equal to the drift-repeat floor. BEAM 100K keyword-bag source MRR@10 +0.020 (95% CI +0.009, +0.032). Details below. |
| 2026-11-14 | Relabel (no new run) | docs/benchmark-claims-accuracy | -- | -- | -- | -- | Every LoCoMo-mini and LoCoMo-full score in this table is an **evidence-assisted diagnostic, not QA accuracy**. `tests/benchmarks/test_locomo.py` fetches the gold evidence dialogs by ID for categories 1-4 and scores answer overlap against them, and the category-5 judge sees them too. Use these columns only for regression deltas between runs of this harness. The harness now prints and stores this label; scoring is unchanged. → [details](#2026-11-14-locomo-harness-evidence-assisted-diagnostic-not-qa-accuracy) |
| 2026-12-28 | Parallel recall (no judge) | main `d8cdaa0` / `perf/parallel-recall` based on `ac91e16` | **194/235 both** | -- | -- | -- | Voyage 4, isolated mini snapshots. Used `--scope-prefix conversation` to match legacy snapshot tags. All 304 verdicts and result counts agreed, including 69 skipped questions. On the candidate, 12 paired three-query requests with `limit=5` and 1 vs 3 workers had median server times of 832 vs 340 ms. All top-five IDs matched in order, and 11/12 were faster. |
| 2026-12-28 | Overlap single-query metadata reads (no judge) | main `d8cdaa0` / `perf/overlap-metadata-recall` based on `c7466df` | **194/235 both** | -- | -- | -- | Voyage 4 and `--scope-prefix conversation` on isolated mini snapshots. All 304 verdicts and result counts agreed, including 69 skipped questions. Replaying six pairs of synthetic vector and metadata delays saved a median 334 ms. This optimistic estimate treats the entire metadata stage as parallelizable. Only the graph scan can actually overlap. |
| 2026-12-30 | Metadata value scoring (#369 subset) | main `d8cdaa0` / `fix/metadata-scoring-only` on `beea989` | **193/235 both** | **1211/1542** initial combined vs 1210/1542 on #372 | -- | -- | Isolated LoCoMo-mini, local Voyage 4 Nano queries on the 1024d snapshot, no judge, 69 skipped. Candidate in shadow mode. The targeted field and token tests cover relevance directly. The initial combined shadow run (tree `bbdeb88`, before review refinements) changed one verdict and no result counts with 444 unjudged skips. See the PR for the final full comparison. LongMemEval metadata-only check had zero score differences on 1,428 sessions from 30 questions (no direct hits or paid judge). |
| 2026-12-30 | Searchable metadata values | `perf/searchable-metadata-values` based on `83801e7` | **193/235 both** vs main `d8cdaa0` | **1210/1542** vs 1209/1542 on #370 | -- | -- | LoCoMo evidence diagnostic with conversation scope and local Voyage 4 Nano. All 304 mini verdicts and counts matched (69 unjudged skips, 456 local queries each). Full run on `2fc3fbc` had 444 unjudged skips, 7 verdict changes and identical result counts. A separate paired scan/index check on the full snapshot found zero direct ranked metadata hits in either arm across all 1,986 questions, so use synthetic cases to evaluate metadata quality. |
| 2026-12-30 | Selective metadata refresh | main `d8cdaa0` / `perf/metadata-selective-refresh` based on `4f75b56` | **193/235 both** | -- | -- | -- | LoCoMo-mini with conversation scope and local Voyage 4 Nano query embeddings. The scan on main and the guarded index on the branch agreed on all 304 verdicts and result counts. The diagnostic skipped 69 questions without a judge. Both runs issued 456 local embeddings. |
| 2026-12-29 | Inline metadata scan | main `d8cdaa0` / `perf/inline-metadata-scoring` based on `baeecd4` | **193/235 both** | -- | -- | -- | Replayed the same local Voyage 4 Nano query vectors on the Voyage 4 mini snapshot with conversation scope. All 304 verdicts and result counts agreed, including 69 skipped without a judge. Direct comparison to `baeecd4` at limit 5 matched ordered IDs and scores on 304/304 mini and 1,986/1,986 full graph scans. Median scan went from 5.09 to 4.53 ms on mini and 6.97 to 6.50 ms on full. Aggregate before filtering misses to protect tied cutoffs. |
| 2026-12-30 | Batch keyword and trending relationships | main `d8cdaa0` / `perf/batch-keyword-relations` on `beea989` | **193/235 both** | **1211/1542** initial combined vs 1210/1542 on #372 | -- | -- | Isolated LoCoMo-mini, local Voyage 4 Nano queries on the 1024d snapshot, no judge, 69 skipped. Candidate in shadow mode. Ordered edge parity tested separately on FalkorDB. The initial combined shadow run (tree `bbdeb88`, before review refinements) changed one verdict and no result counts with 444 unjudged skips. See the PR for the final full comparison. |
| 2026-12-29 | Batch recall graph reads | main `d8cdaa0` / `perf/batch-recall-reads` based on `f856b83` | **193/235 both** | -- | -- | -- | LoCoMo-mini with local Voyage 4 Nano queries, the Voyage 4 snapshot and conversation scope. All 304 verdicts and result counts agreed, including 69 questions skipped without a judge. Both builds completed 456 local embeddings. |

### 2026-12-29 Voyage 4 Nano query trial

On the isolated LoCoMo-mini Voyage 4 snapshot, main `d8cdaa0` with replayed
Nano query vectors and the live local Nano candidate with #355 both scored
193/235. All 304 verdicts and result counts agreed, including 69 questions
skipped without a judge. The candidate performed 456 local embeddings over
520 recall requests, including tag-only reads. Hosted calls were disabled
and there were no fallbacks. The earlier hosted Voyage 4 run scored 194/235.
These evidence-assisted checks test integration and do not establish equal quality.

In a separate 160-message public LoCoMo subset at limit five, switching from
Voyage 4 query replay to live Nano queries against the same hosted document
vectors dropped first-place hits from 35 to 32 and top-five hits from 49 to
47 over 50 questions. Check retrieval on your workload before enabling.

### 2026-11-14 LoCoMo harness: evidence-assisted diagnostic, not QA accuracy

No new run; this entry relabels existing results. For every category 1-4
question, `check_answer_in_memories` in `tests/benchmarks/test_locomo.py` calls
`fetch_evidence_memories`. That fetches the dataset's gold evidence dialogs by
dialog ID and places them ahead of the recalled memories (capped at 80). The
question then counts as correct on deterministic matches against that combined
context: answer dates, at least 30% answer-word overlap with a gold evidence
dialog, substring or word overlap, and embedding similarity for multi-hop
questions. Recall must return at least one memory, but beyond that the gold
evidence arrives regardless of retrieval quality. No answer model writes an
answer unless LLM extraction is explicitly enabled. The category-5 judge also
receives the gold evidence dialogs.

Every LoCoMo-mini and LoCoMo-full number in this log, including 84.74% on
2026-05-17 and 85.10% on 2026-10-22, is therefore a regression diagnostic,
comparable only with other runs of this harness. None is a QA accuracy. Do not
compare them with published LoCoMo QA results (CORE, Hindsight) or with
AutoMem's own AMB `locomo/locomo10` score of 85.1%, which is a QA accuracy from
a Gemini answerer and judge on n=1540. The matching 85.1 figures are a
coincidence of two different measurements. The harness now prints
`Run label: evidence-assisted diagnostic, not QA accuracy` and writes the same
string to `run_label` in its result JSON. Scoring logic is unchanged.

### 2026-11-13 Voyage query input_type: gated-flag sweep

The default flip to `VOYAGE_INPUT_TYPES=query` cites the automem-evals
`EXP-GATED-FLAG-SWEEP` run (`data/results/SUMMARY-20261113-gated-flag-sweep.md`).
The image was develop `2a52c48` plus the PR #289 commit. Each corpus was seeded
once, and only the API container was recreated per arm, with the mode confirmed
from the in-container Voyage log line. Stored vectors stay untyped in `query`
mode, so both arms share one store.

- LoCoMo10, judge off (`OPENAI_API_KEY` blank), categories 1-4, run through
  `tests/benchmarks/test_locomo.py`, so it is an evidence-assisted diagnostic,
  not QA accuracy: 78.31% to 78.44% (+0.13 pt, 95% CI -0.52 to +0.78), 15
  gained and 13 lost. The
  same-stack no-change repeat moved +0.13 pt with 2 flips. Judge-off LoCoMo
  scores word overlap over 50-75 recalled memories, so it cannot see rank moves
  inside the top 10.
- BEAM 100K retrieval proxy, 400 questions: natural-language source MRR@10
  +0.005 (CI spans 0); keyword-bag rewrite +0.020 (CI +0.009 to +0.032), 47
  better and 13 worse.
- Synthetic session-start corpora leaned slightly negative, within noise.

This is not a judged LoCoMo run. The production evidence in PR #289 (131k
memories, blind judge, `/recall` nDCG@10 0.762 to 0.807) supports the same
direction.

### 2026-11-13 expansion limit: isolated no-provider comparison

The baseline `2a52c4824ca20ed5ee84fb7860838ce9fdbf5307` and candidate
`281ac19846e3e942ffa7ce4e75e54a7868d115e2` used separate, fresh,
internal-only stacks and the native LoCoMo evaluator with local FastEmbed BGE
`bge-base-en-v1.5` (768 dimensions), enrichment and judge disabled, and no
paid provider calls. Mini scored 197/235 on each arm, with 69 questions skipped;
full scored 1206/1542 on each arm, with 444 skipped. There were no paired
verdict changes. Full category counts were identical: single-hop 123/282,
temporal 279/321, multi-hop 31/96, open-domain 771/841, and complex 2/2
(444 skipped).

Mini and full corpora matched for 788 and 5,882 content/vector records,
respectively, with no memory-to-memory relations; fresh ingestion timestamps
differed. Both arms passed strict API and driver log audits, including zero
replacement-query failures, timeouts, exceptions, or unexpected HTTP errors.
The evaluator appends labeled evidence to nonempty recalled context, and the
judge-dependent questions are skipped. These scores are directional no-judge
diagnostics, not ranked-retrieval or agent-answer quality measures. A separate
[graph diagnostic](https://github.com/verygoodplugins/automem-evals/pull/99)
tests expansion, scope and history controls; it evaluated combined changes,
not this PR in isolation. The full runs shared the host with another benchmark,
so their durations do not support a latency or performance comparison.

The dataset SHA-256 was
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`;
the model revision was `199291fdd1aa89faf9c20b722dc72ad5e17aa0d0` (model
SHA-256 `4e556722bc4f65716c544c8a931f1e90fb3f866e5741fd93a96f051d673339c7`).
The isolated wrapper SHA-256 was
`23cfb95b5820ae955c6dece08d0238b7c24d0e6036758fc05d1e82ef9ff682e3`;
the exact wrapper, runner sources and aggregate audit receipts are retained
locally in `/tmp/automem-eval-resume-20261113-current/limit-{mini,full}`.

### 2026-11-11 original-text index: no-provider mini comparison

The baseline `1a7ba1a6afe69835f62ad7f6013e33301d1ab83e` and candidate
`b3beabc993e67c92d77f68d8ddc7a1c232e5ca60` were evaluated on separately
created, isolated Docker stacks with fresh ingestion of the same two native
LoCoMo conversations. Both stored 788 matching content/vector records. The
run used local BGE embeddings (768 dimensions), disabled enrichment, background
workers, the judge and answer embedding scoring, and made no paid provider
calls. The product harness adds labeled evidence to nonempty recall context;
therefore the resulting answer scores are not a pure retrieval measure. It
does not exercise ingest-time summarization. Each arm scored 197/235, skipped
69 judge-dependent questions and had no paired verdict changes. A subsequent
full ten-conversation run compared baseline `1a7ba1a6afe69835f62ad7f6013e33301d1ab83e`
with candidate `8fb56211ba7d7e3d146ae067e575bcafa98eeec0`, which differs from
the mini candidate only in a test fixture. Baseline scored 1206/1542 and the
candidate 1207/1542, with 444 judge-dependent questions skipped in each arm;
there was one paired win and no losses. Both fresh 5,882-record corpora had
matching content and vectors, no memory-to-memory relations, and differing
ingestion timestamps. Strict API and driver audits found no replacement-query
failures, timeouts, exceptions, or unexpected HTTP errors in either arm. This
does not test supersession relationships or establish a judged answer-quality
gain. The earlier full `b3beabc` run remains degraded by two query timeouts;
the clean rerun does not retroactively repair it.

The baseline, intermediate candidate and optimized candidate took 107.4,
240.1 and 137.0 seconds respectively for the mini evaluation, under different
concurrent host loads. These observations do not establish a latency effect.
The [buried-fact diagnostic](https://github.com/verygoodplugins/automem-evals/pull/93)
separately tests the original-text path and negative, scope and history controls.

### 2026-10-22 combined post-merge baseline: complete 23 October

Fresh-ingestion engineering baseline: control `01a17aa38e678924c07a51015ef705b8474e2193`,
candidate and official harness `3eaa1f5d4a622db8d85fa9e5f45519fbb67f8876`.
Voyage-4/1024d; LongMemEval canonical `baseline`, `gpt-5-mini` answerer,
`gpt-5.4-mini-2026-03-17` judge; enrichment/JIT/consolidation disabled.
LoCoMo retains canonical retrieval/extraction, auxiliary `text-embedding-3-small`
and category-5 judging. These are internal engineering results; historical and
neutral AMB results above retain their original dates and configurations.

| Stage | Correct / total | Accuracy | Additional result |
| --- | ---: | ---: | --- |
| Control stratified LongMemEval canary | 21/30 | 70.00% | First five questions per type |
| Candidate stratified LongMemEval canary | 21/30 | 70.00% | Identical question IDs and ranked retrieved session IDs |
| Candidate LongMemEval-S | 427/500 | 85.40% | Six-task macro accuracy **83.60%** |
| Candidate LoCoMo | 1690/1986 | 85.10% (evidence-assisted diagnostic, not QA accuracy) | All five categories; 444 judge calls, zero errors/skips |

LongMemEval types: knowledge 65/78, multi-session 108/133, assistant 55/56,
preference 17/30, user 67/70, temporal 115/133. Task average is the unweighted
mean of those six accuracies. Any-support Recall@5 is 488/500 (97.6%);
full unique session IDs cover 904/948 labelled support sessions (95.36%).
Of 73 wrong answers, 51 retrieve all labels, 17 some and 5 none. Label precision
904/5000 is a support-label overlap proxy, not exhaustive relevance or noise.
LoCoMo support coverage and paid stale exposure were unmeasured.

Server recall processing over 501 LongMemEval endpoint calls (including one
unscored retry) has mean 730.36 ms, p50 795.27 ms and p95 939.24 ms. This excludes
answers/judges and client transport. Control and recovered LoCoMo recall timing
are unavailable. Resumed native elapsed timers cover only their final attempt
scopes; the manifest preserves those limits and separate attempt receipts.

All native results pass exact-ID, launch-contract and checkpoint validation.
After a storage shutdown, LoCoMo retained an unchanged 497-row prefix and reran
the quarantined 260-row conversation. Both finalized accepted log windows,
497+1489 questions, contain zero AutoMem errors; the completed driver exited 0.
The shutdown actor is unproven. Original failed evidence and every charge remain
retained; no partial or failed attempt is promoted to a headline score.

Total accounted **$9.809397650**, including **$0.073130570** retained ambiguous
liability, leaves **$10.190602350** of the original shared **$20** ceiling.
All 12 closed ledgers pass integrity and rollover-cap checks; their retained
copies match byte-for-byte. Accounted cost is not a provider invoice.

The [run manifest](baselines/postmerge-20261022.json) binds full revisions,
datasets, model/profile/helper hashes, results, timing, accounting and sealed
local evidence in automem-evals. The [decision report](https://github.com/verygoodplugins/automem-evals/pull/72)
selects [inline obsolete-relation filtering](https://github.com/verygoodplugins/automem-evals/issues/31)
as the next bounded fix, then one precision experiment and matched graph on/off.
Production repair is separate; [#270](https://github.com/verygoodplugins/automem/issues/270)
remains open. New adapters, AMB/BEAM refresh and architecture work stay parked.

### 2026-10-21 PR #266: prefix-filter comparison

The before/after comparison uses main `3caa9d5d396ba4cb303df1fb39da7602126f60c9`
and candidate `e360619f148bef310abb057192aa925fe0a5dc29`, with the candidate's
unmodified official LoCoMo harness for both. Each ref/tier restores the existing
March snapshots into disposable graph/vector stores. The current harness is
scoped through a temporary `conversation` manifest to match legacy snapshot tags;
`--eval-only --no-cleanup --conversations N` runs at most three official processes
concurrently, and totals are weighted by scored questions. No reingestion, judge,
or OpenAI embedding-similarity scorer is used. Voyage query embeddings remain
`voyage-4`, 1024d. Background workers and JIT enrichment are disabled for both refs;
ordinary recall access timestamp updates remain enabled. Mini restores contain
1576 graph rows/1654 vector points (a preexisting mismatch); full restores contain
5882/5882. These no-judge scores are directional and do not replace judged baselines.

The full run changed five QA rows while mini changed none. The existing
`_extract_query_entities` returns `list(set(entities))`, and decomposition takes
only its first two entries. Separate unseeded server processes therefore chose
different supplementary queries. On the same stores, the Tim question used
`California`/`Potter` on main versus `Harry`/`Tim` on the candidate. With
`PYTHONHASHSEED=0` on both server processes, all five changed QA verdicts agree across
refs in three paired repetitions; request traces confirm exact tag matching and
no entity-expansion results. This diagnoses existing hash-order variability,
without changing ranking policy or claiming the original full scores are equal.

The [small comparison receipt](baselines/pr266-tag-prefix-20261021.json) records
refs, snapshot/dataset hashes, settings, totals, and controlled replay results.
Official raw shard outputs, request/order diagnostics, and the disposable runner
are retained under ignored `benchmarks/results/pr266-20261021/`.

### 2026-06-11 ranking release: recall churn attribution

Deep dive for the `2026-06-11` ship-config row above (develop @ `0b522a9`), kept
verbatim out of the table cell for readability. Nothing here is dropped.

- **Server-change vs harness-prompt split.** Recall deltas are server-side only
  (the harness prompt can't move recall). The accuracy delta vs the 2026-05-17
  verification run (87.00%) is within answerer noise: the two identical-config
  reference runs (2026-04-26 vs 2026-05-17) flip 28 answers (12 newly wrong / 16
  newly right) while recall flips just 1 question — so recall is the
  deterministic signal and accuracy ±1pp is replicate noise.
- **Recall churn attribution (17 questions vs the 2026-04-26 canonical).**
  Targeted re-runs of exactly the 17 churned questions on current main at
  defaults and develop at defaults show 8 of the 10 new misses also miss on
  current main (and the 7 newly-fixed questions already hit on current main) —
  i.e. 15 of the 17 churned questions (8 misses + 7 fixes) moved with that week's
  main merges (#191 keyword normalization), making the April canonical 97.2%
  floor stale; current main at defaults measures ~97.0% (485/500 est).
- **Develop vs current main: 1 question.** Develop at defaults differs from
  current main by one question (`9ea5eabc`, a near-tie rank-5/6 flip consistent
  with #187's deterministic timestamp tiebreak). The remaining churned question
  (`00ca467f`) hits at defaults on both codebases and has no recency-trigger
  keyword (likely residual run noise, possibly ship-env).
- **Artifacts.** `lme_churn17_main_defaults.*`, `lme_churn17_dev_defaults.*`,
  `analyze_churn17.py`; primary result
  `benchmarks/results/lme_full_ship_20260611.json` (sha256
  `1e53f715220d2ab4e2666106d56fd954fa4b3e4818a1bce7d060738b1bdd2d4b`).
- **Failure-mode distribution** vs canonical is stable
  (`failure_modes_ship_llm_20260612.json`: answer-construction 39 vs 41,
  retrieval-gap 7 vs 6). Watch item: `missing-date-use` 2→6 in temporal-reasoning
  despite `temporal_answer_hint` (weak evidence given answerer noise).
- **Per-category accuracy vs canonical:** preference 63% vs 60%,
  single-session-user 94% vs 91%, assistant 100% vs 98%, multi-session 81% flat,
  knowledge-update 86% vs 88%, temporal 86% vs 88%.
- **Mini-floor row (43.3% accuracy)** is the judge-off develop canary, not
  comparable to judged rows.

### Category Breakdown (LoCoMo-mini)

Categories 1-4 are scored by word-overlap/date matching against recalled memories plus the gold evidence dialogs, which the harness fetches by ID. Category 5 uses an opt-in LLM judge when `BENCH_JUDGE_MODEL` or `--judge` is enabled, and the judge also sees the gold evidence; otherwise it remains `N/A`. These are evidence-assisted diagnostics, not QA accuracy ([details](#2026-11-14-locomo-harness-evidence-assisted-diagnostic-not-qa-accuracy)).

| Date | Issue/PR | Single-hop | Temporal | Multi-hop | Open Domain | Complex | Overall |
|------|----------|------------|----------|-----------|-------------|---------|---------|
| 2026-03-02 | baseline | 76.7% (33/43) | 22.2%\* (14/63) | 46.2% (6/13) | 96.5% (110/114) | 100%\*\* (71/71) | 76.97% (234/304) |
| 2026-03-10 | pre-refactor | 76.7% (33/43) | 22.2%\* (14/63) | 46.2% (6/13) | 96.5% (110/114) | 100%\*\* (71/71) | 76.97% |
| 2026-03-10 | eval-fix | **79.1% (34/43)** | **92.1% (58/63)** | 46.2% (6/13) | 96.5% (110/114) | N/A (71 skipped) | **89.27% (208/233)** |
| 2026-03-10 | cat5-judge | **79.1% (34/43)** | **92.1% (58/63)** | 46.2% (6/13) | 96.5% (110/114) | **91.5% (65/71)** | **89.80% (273/304)** |
| 2026-03-10 | main-refresh (no judge) | **79.1% (34/43)** | **92.1% (58/63)** | 46.2% (6/13) | **96.5% (110/114)** | 100.0% (2/2, 69 skipped) | **89.36% (210/235)** |
| 2026-03-10 | main-refresh (judge) | **79.1% (34/43)** | **92.1% (58/63)** | 46.2% (6/13) | **96.5% (110/114)** | **93.0% (66/71)** | **90.13% (274/304)** |
| 2026-03-11 | PR #80 port (no judge) | **86.0% (37/43)** | **93.7% (59/63)** | 46.2% (6/13) | 85.1% (97/114) | 100.0% (2/2, 69 skipped) | 85.53% (201/235) |
| 2026-03-11 | PR #80 port (judge) | **88.4% (38/43)** | **92.1% (58/63)** | 46.2% (6/13) | 86.0% (98/114) | **95.8% (68/71)** | 88.16% (268/304) |
| 2026-03-11 | PR #80 BM25-only f10 | 81.4% (35/43) | 92.1% (58/63) | 46.2% (6/13) | 93.0% (106/114) | N/A | 88.09% |
| 2026-03-11 | #74 entity expansion | 79.1% (34/43) | 92.1% (58/63) | 46.2% (6/13) | 96.5% (110/114) | N/A | 89.36% |
| 2026-03-12 | #79 (PR #125) | 79.1% (34/43) | 92.1% (58/63) | 46.2% (6/13) | 96.5% (110/114) | N/A | 89.36% |
| 2026-04-23 | #128 | **65.1% (28/43)** | 92.1% (58/63) | **38.5% (5/13)** | **94.7% (108/114)** | 100.0% (2/2, 69 skipped) | **85.53% (201/235)** |
| 2026-06-06 | main @ b1df86c (no judge) | 51.2% (22/43) | 92.1% (58/63) | 53.8% (7/13) | 93.9% (107/114) | 100.0% (2/2, 69 skipped) | **83.40% (196/235)** |
| 2026-06-06 | PR #124 + #72 hardening (no judge) | 51.2% (22/43) | 92.1% (58/63) | 53.8% (7/13) | 93.9% (107/114) | 100.0% (2/2, 69 skipped) | **83.40% (196/235)** |

\* Temporal was artificially low: evaluator compared question dates (empty) vs memory dates instead of answer dates.
\*\* Complex was artificially 100%: dataset has no `answer` field for cat5 → empty string → `"" in content` always True.

### Category Breakdown (LongMemEval full, 2026-05-17 publication verification run)

Historical run (87.00%, superseded as the current internal number by the
2026-10-22 run): `benchmarks/results/longmemeval-full-publication-20260518.json`.
Answerer `gpt-5-mini`; judge `gpt-5.4-mini-2026-03-17`. The 2026-10-22 per-type
counts are in the [2026-10-22 section](#2026-10-22-combined-post-merge-baseline-complete-23-october).

| Question type | Accuracy | Recall@5 |
|---------------|----------|----------|
| knowledge-update | 88.46% (69/78) | 100.00% (78/78) |
| multi-session | 84.21% (112/133) | 97.74% (130/133) |
| single-session-assistant | 98.21% (55/56) | 100.00% (56/56) |
| single-session-preference | 56.67% (17/30) | 90.00% (27/30) |
| single-session-user | 92.86% (65/70) | 92.86% (65/70) |
| temporal-reasoning | 87.97% (117/133) | 96.99% (129/133) |

Failure split from the result-analysis helper: 54 wrong answers had the answer
session retrieved at recall@5; 11 wrong answers were retrieval misses. This is the basis for
follow-up issues #158 and #159.

## Deduplication candidate — paired LoCoMo-mini, 2026-11-10

The native LoCoMo-mini harness was run on two fresh, isolated stores with the
same 788 ingested records and matching content, metadata, and vector hashes.
The baseline was `1a7ba1a6afe69835f62ad7f6013e33301d1ab83e`; candidate code
was `0920146d13d77bf55bad7228bc12ca359cc227bc` (PR #282). Both used the same
cached FastEmbed `BAAI/bge-base-en-v1.5` 768d model and Qdrant configuration.
Memory UUIDs and ingestion timestamps differed across stores.

| Arm | Scored correct | Questions skipped | Paired verdict changes |
|-----|----------------|-------------------|------------------------|
| Baseline | 197/235 (83.83%) | 69/304 | — |
| Candidate | 197/235 (83.83%) | 69/304 | 0/235 |

By category, both arms scored 27/43, 59/63, 4/13, 105/114, and 2/2
(category 5 also skipped 69). The dataset SHA-256 was
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
This is the native harness's **unjudged, evidence-augmented diagnostic**: no
answerer or judge was invoked, and 69 judge-dependent questions were skipped.
When recall is nonempty, the harness performs a separate scoped tag-only
search, filters by gold dialogue IDs, and combines that evidence with retrieved
context. These verdicts can therefore
mask retrieval misses. This is not a pure retrieval-accuracy or answer-quality
score, a leaderboard result, or directly comparable to the Voyage/judged
baselines above. No paid provider calls were made.

The same unjudged method was repeated over all 10 conversations (1,986
questions), using 5,882 matched content, tag, metadata, and vector records per
arm with identical Qdrant index configuration and no memory relations. Generated
IDs and ingestion timestamps differed. Both baseline and candidate scored
1,206/1,542 (78.21%); all 1,542 scored question verdicts matched and the 444
remaining judge-dependent questions were skipped. Category totals were
123/282, 280/321, 30/96, 771/841, and 2/2 plus the 444 skips. API and driver
logs contained no recorded errors. This full-corpus result has the same gold
support injection and no-judge caveats as the mini run. It is not the judged
Voyage release baseline; a comparable judged release-gate evaluation remains
outstanding.

## PR #282 paired judged LoCoMo replay, 2026-12-28

The proposed merge returned the same ordered dialog IDs as develop on
**all 1,986 questions**. This compares search results before the scorer adds
gold evidence. Both revisions retrieved at least one cited dialog in the
first 25 results on 1,187 of 1,982 questions with citations.

| Judge and scope | Develop | Proposed merge | Changed verdicts | Skips |
| --- | ---: | ---: | ---: | ---: |
| GPT-5.4 mini, mini | 270/304 | 270/304 | 0 | 0 |
| GPT-5.4 mini, full | 1,697/1,986 | 1,697/1,986 | 0 | 0 |
| GPT-4o, mini (historical control) | 271/304 | 271/304 | 0 | 0 |
| GPT-4o, full (historical control) | 1,703/1,986 | 1,703/1,986 | 0 | 0 |

The local run compared develop `52e066f` with merge tree `345520a` for
PR head `f29f151`. Both used the same 5,882 public LoCoMo turns, dataset
hash above, FastEmbed BGE 768d model, graph without edges and Qdrant
collection. The recall clock was fixed and access writes disabled. The
subsequent change to develop (`6f626ef`) only added synthetic reporting.

The stock evaluator replayed both HTTP captures using verified dialog text
and timestamps. The tag-only evidence lookup was cached per conversation
after checking stable ordering (100-result cap). Multi-hop matching used
`text-embedding-3-small`. These evidence-assisted regression scores are
specific to this fixture. They do not measure standalone QA accuracy or
establish parity with the published Voyage retrieval configuration.

For the 444 judge-dependent questions, both arms produced identical judge
inputs. Each model scored each unique prompt once and the replay shared its
verdict across arms to remove sampling noise. The mini set is a subset.
The pinned `gpt-5.4-mini-2026-03-17` and `gpt-4o-2024-08-06` judges agreed
on 408/444 binary verdicts. Only the former passed 15 cases and only the
latter passed 21. Their estimated full judge costs from token usage were
$0.84 and $2.58 respectively, excluding embeddings. A higher pass rate
alone does not establish judge quality. The existing judge pin is unchanged.

## Exploratory and Historical Benchmarks

These results are useful validation signals, but they are not current headline
claims. BEAM entries came from `automem-evals` exploratory runners. LongMemEval
prefix entries are legacy/provisional because dataset prefixes are biased.
Memora/FAMA and WRIT lifecycle diagnostics are diagnostic signals unless their
scenario, harness, and artifacts are promoted through this repo's official
benchmark policy.

| Date | Benchmark | Scope | Score | Retrieval | Notes |
|------|-----------|-------|-------|-----------|-------|
| 2027-01-01 | LoCoMo-mini, explicit coding context | Same two-conversation snapshot, 304 questions | Main `d8cdaa0`, parent `ede8c7b` and fix `7c98fde` each scored 193/235 (82.13%) | No changed pass/fail outcomes between parent and fix | Local evidence-assisted check using the core eval-only harness. Restored isolated copies with the snapshot’s `conversation` scope and used the same cached Voyage 4 Nano query embeddings. No paid judge. Skipped 69 judge-dependent questions. The legacy mini snapshot contains 1,576 graph records and 1,654 vectors. Compare within this run only. |
| 2027-01-01 | MemOps, explicit coding context | 80 follow-ups in 20 histories, 259 citations | First result cited 36 → 39 of 80 | First-five citations 104 → 110, any evidence in ten 74 → 79 | VPS simulation on `afb717f` with local BGE and frozen Luna classifications. Disabled both free-text context triggers. Seven questions gained and three lost evidence in five. No answer judging. |
| 2026-04-22 | BEAM 100K V1 raw-dialogue shim | 20 conversations, 400 questions | **76.25% (305/400)**, avg 0.677 | top-k 200 | `gpt-5-mini` answerer/judge, zero errors. Diagnostic result only: BEAM 100K is easier than mem0's published 1M/10M settings, and the V1 shim stores raw dialogue rather than mem0-style extracted facts. |
| 2026-04-22 | BEAM 100K V2 fact-extraction shim | 20 conversations, 400 questions | **73.75% (295/400)**, avg 0.653 | top-k 200 | -2.50pp vs V1 overall, within the estimated noise floor. Category signal was useful: abstention +15pp and knowledge_update +7.5pp; event_ordering -20pp and information_extraction -12.5pp. |
| 2026-04-24 | LongMemEval partial legacy prefix (50q) | 50 questions, single-session-user type | **82.0% (41/50)** | recall@5 **92.0% (46/50)** | Provisional prefix run with legacy `gpt-4o` answerer; recall_limit=10, no entity/relation expansion. Not reproduced by the current stratified `bench-mini-longmemeval` target and not directly comparable to the older 35.6% / 500-question setup or to a full LongMemEval claim. |

## How to add an entry

1. Run the benchmark: `make bench-eval BENCH=locomo-mini CONFIG=baseline`
2. Record the overall accuracy from the output JSON
3. Add a row to the detailed experiment history with the date, issue/PR, branch, and scores
4. Add a row to the Category Breakdown table with per-category scores
5. For deltas, show as `XX.X% (+Y.Y)` relative to the baseline row

## Snapshot metadata

| Snapshot | Created | Git SHA | Embedding | Memories |
|----------|---------|---------|-----------|----------|
| locomo-mini | 2026-03-02 | main @ 80a6f93 | voyage:voyage-4 1024d | 788 (2 convos) |
| locomo | 2026-03-02 | main @ 80a6f93 | voyage:voyage-4 1024d | 5828 (10 convos) |

### 2026-11-13 inline relation scope: no-provider diagnostics

| Run | Baseline `2a52c482` | #287 merge-equivalent `5647694` | Paired changes |
|-----|---------------------:|---------------------------------:|---------------:|
| LoCoMo mini (304 questions) | 197/235 | 197/235 | 0 |
| LoCoMo full (1,986 questions) | 1,206/1,542 | 1,206/1,542 | 0 |

Both isolated, internal-only runs used local FastEmbed BGE 768-dimensional
embeddings, no enrichment or paid provider, and no judge. They skipped 69 mini
and 444 full judge-dependent questions per arm. The candidate is the tested
integration commit `5647694b29dcae922121189b0d0e6802b9266db6`, whose tree
matches the three-way merge of `develop` at
`2a52c4824ca20ed5ee84fb7860838ce9fdbf5307` and the #287 code head
`092b3d8023cbe334153586fc6e683e826e511db6`; it is not the PR head itself.

The 788-record mini and 5,882-record full corpora matched content and vectors
between arms, with different ingest timestamps and zero memory-to-memory
relations. Strict API and driver audits found no timeouts, replacement failures,
exceptions or unexpected HTTP errors. The native scorer adds labeled evidence
to recalled context and can mask retrieval misses. These are directional
no-judge regression checks, not judged answer-quality or graph-value scores.
The concurrent benchmark workloads make elapsed times unsuitable for latency
comparisons. Scoped graph behavior was tested separately in the combined
[graph diagnostic](https://github.com/verygoodplugins/automem-evals/pull/99).

### 2026-12-29 · Metadata candidate index

Local retrieval check using the LoCoMo graph snapshot on FalkorDB 4.20.7.
Compared the scan and the guarded index on the same 5,882 memory nodes.
Called the prefetch form of `_metadata_rows` with each original question,
limit 10 and its conversation tag. Compared candidate IDs in order and hit
counts, including scan fallbacks. The first two conversations form the mini
subset. This measures the metadata stage alone and uses no model or judge.

| Questions | Indexed path | Fallback | Different candidate lists | Scan median | Candidate median |
|---|---:|---:|---:|---:|---:|
| Mini (304) | 188 | 116 | 0 | 6.08 ms | 5.99 ms |
| Full (1,986) | 1,225 | 761 | 0 | 6.71 ms | 6.80 ms |

There was no material speedup on this small, scoped workload. Keep the
feature opt-in and measure larger collections and real query mixes in shadow
mode.

A separate HTTP recall check used the LoCoMo-mini snapshot (1,576 memories
and 1,654 vectors in each arm), the conversation scope and local Voyage 4
Nano query embeddings (1,024 dimensions). The evidence-assisted diagnostic
skipped 69 questions without a model judge. It measures retrieved evidence
and does not establish answer quality.

| Revision | Scored hits | Diagnostic |
|---|---:|---:|
| main d8cdaa0, scan | 193/235 | 82.13% |
| develop 4fc40d8, scan | 193/235 | 82.13% |
| e075bd3, index enabled | 193/235 | 82.13% |

Every per-question verdict and result count agreed with develop. The
instrumented lookup returned indexed candidates 196 times and fell back to
the scan on 169 ties. The harness can issue multiple requests per question.
Concurrent runs share CPU, so wall times are unsuitable for speed comparisons.
