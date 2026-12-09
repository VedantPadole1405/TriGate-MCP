# TriGate-MCP — Final Phase 1 results (V2)

**Status:** Completed synthetic development evaluation.  
**Run:** `20261208T205942Z_32833f8f` (`final_060`, input-gate threshold 0.60)  
**Snapshot date:** December 9, 2026  
**Scope:** 130 experiment configurations per method; 815 scored checkpoints per method; six methods; 4,890 method-checkpoints in total.

This report freezes the Phase 1 reference results before real-time MCP integration, latency optimization, adaptive gating, ablations and held-out generalization experiments. The strongest observed contributions are correction handling, cross-tool argument grounding, and reader-context reduction relative to the tested Mem0 configuration. Full-history remains the strongest aggregate accuracy baseline. Distractor handling and ingestion overhead are important unresolved limitations.

> **Evidence status:** The figures describe synthetic, author-generated development tasks, not independent held-out evaluation or verified live MCP execution. Counts and rates below were reconstructed from the final vector figures and their denominators; validate against the generated CSVs before citing exact values in the manuscript. No statistical significance or production readiness claim is made.

## 1. Experimental design

TriGate uses three memory lifecycle components: an Input Gate (admission), a Forget Gate (reconciliation/deactivation), and an Output Gate (schema-conditioned retrieval). TriGate-R uses rule-based admission; TriGate-W uses weighted scope-level novelty; TriGate-W-Key uses weighted key-conditioned novelty. The comparison includes Mem0, Full-history, and No-memory. The input gate threshold in this run is 0.60 for the applicable weighted variants.

| Suite | Configurations per method | Checkpoints per method | Design |
|---|---:|---:|---|
| Conversation length | 60 | 555 | 10, 25, 50, 100 historical messages; one available tool |
| Tool count | 40 | 140 | 1, 5, 10, 20 tools; 10 matched conversations at each count |
| Cross-tool | 30 | 120 | 5, 10, 20 tools; 40 checkpoints at each count |
| Total | 130 | 815 | Repeated cases across registry settings are not independent samples |

Strict task success measures exact expected tool calls/arguments or strict clarification. Parameter metrics are calculated over the 795 expected-call checkpoints per method. These are prediction-level metrics, not verified changes to external business-provider state.

## 2. Overall comparison

| Method | Strict success | Success rate | Parameter F1 | Mean reader context (B) | Mean processing cycle (s) |
|---|---:|---:|---:|---:|---:|
| Full-history | 753/815 | 92.39% | 93.96% | 1,373.46 | 1.29 |
| **TriGate-R** | **663/815** | **81.35%** | **81.76%** | **133.09** | 10.89 |
| TriGate-W-Key | 660/815 | 80.98% | 81.51% | 133.09 | 11.25 |
| Mem0 | 550/815 | 67.48% | 72.30% | 642.07 | 10.17 |
| TriGate-W | 465/815 | 57.06% | 70.11% | 123.29 | 11.18 |
| No-memory | 0/815 | 0.00% | 0.00% | 2.00 | 1.10 |

TriGate-R achieved 113 more successful checkpoints than Mem0 (+13.87 percentage points), while remaining 11.04 percentage points below Full-history. It also slightly outperformed W-Key, which does not establish any incremental benefit from weighted gating. The relatively low accuracy of TriGate-W suggests that scope-only novelty may discard relevant fields; gate-level diagnostics are necessary to establish the cause.

[Task success (PDF)](figures/01_task_success.pdf) · [Parameter grounding (PDF)](figures/02_parameter_metrics.pdf) · [Accuracy/context trade-off (PDF)](figures/12_accuracy_context_tradeoff.pdf)

## 3. Robustness to conversation length

| Method | 10 messages | 25 messages | 50 messages | 100 messages |
|---|---:|---:|---:|---:|
| TriGate-R | 83.33% | 81.33% | 82.00% | 81.00% |
| TriGate-W-Key | 83.33% | 81.33% | 82.00% | 81.00% |
| Mem0 | 93.33% | 88.00% | 75.33% | 65.00% |
| Full-history | 96.67% | 97.33% | 99.33% | 99.33% |
| TriGate-W | 66.67% | 65.33% | 61.33% | 74.33% |
| No-memory | 0.00% | 0.00% | 0.00% | 0.00% |

Across the tested length conditions, TriGate-R declined by only 2.33 percentage points compared with Mem0's 28.33-point decline. At 100 messages, TriGate-R exceeded Mem0 by 16 points. Full-history was more accurate throughout this length-only suite. These query-micro means give longer conversations more weight in the overall aggregate; conversation-macro means should also be reported.

[Conversation length (PDF)](figures/06_conversation_length.pdf) · [Logical memory growth (PDF)](figures/05_serialized_memory_growth.pdf)

## 4. Robustness to tool-set expansion

Strict task success over 35 checkpoints from 10 matched conversations per tool count, excluding the cross-tool suite.

| Method | 1 tool | 5 tools | 10 tools | 20 tools |
|---|---:|---:|---:|---:|
| TriGate-R | 82.86% | 82.86% | 80.00% | 57.14% |
| TriGate-W-Key | 82.86% | 82.86% | 82.86% | 51.43% |
| Mem0 | 91.43% | 71.43% | 51.43% | 37.14% |
| Full-history | 97.14% | 97.14% | 91.43% | 60.00% |
| TriGate-W | 54.29% | 28.57% | 17.14% | 8.57% |
| No-memory | 0.00% | 0.00% | 0.00% | 0.00% |

TriGate-R's advantage over Mem0 increases from -8.57 points at one tool to +20.00 points at 20 tools (20/35 vs. 13/35). Its decline from one to 20 tools is 25.71 points versus Mem0's 54.29 points. TriGate nevertheless degrades at 20 tools; this is a relative robustness result, not evidence of constant accuracy or improved tool-selection accuracy. The small matched conversation set makes this a preliminary scalability diagnostic.

[Matched tool count (PDF)](figures/07_tool_count.pdf)

## 5. Cross-tool parameter grounding

| Method | 5 tools | 10 tools | 20 tools | Overall (120 checkpoints) |
|---|---:|---:|---:|---:|
| **TriGate-R** | **100.00%** | **100.00%** | **62.50%** | **105/120 (87.50%)** |
| TriGate-W-Key | 97.50% | 97.50% | 62.50% | 103/120 (85.83%) |
| Full-history | 90.00% | 82.50% | 35.00% | 83/120 (69.17%) |
| Mem0 | 70.00% | 57.50% | 22.50% | 60/120 (50.00%) |
| TriGate-W | 70.00% | 20.00% | 17.50% | 43/120 (35.83%) |
| No-memory | 0.00% | 0.00% | 0.00% | 0/120 (0.00%) |

Cross-tool performance is the strongest Phase 1 result: TriGate-R exceeds Mem0 by 37.50 points and Full-history by 18.33 points across this suite. At 20 tools, R and W-Key reach 62.50% versus 22.50% for Mem0 and 35.00% for Full-history. The benchmark evaluates predicted calls, not live provider execution; a real MCP evaluation is required in Phase 2.

[Cross-tool success (PDF)](figures/15_cross_tool_success.pdf)

## 6. Scenario analysis and failure modes

| Scenario | TriGate-R | TriGate-W-Key | Mem0 | Full-history |
|---|---:|---:|---:|---:|
| Corrections | 98.56% | 97.84% | 44.60% | 96.40% |
| Delayed fields | 98.56% | 97.84% | 87.77% | 91.37% |
| Duplicates | 97.84% | 98.56% | 96.40% | 99.28% |
| Reuse | 97.84% | 97.84% | 95.68% | 99.28% |
| Distractors | 8.63% | 8.63% | 28.06% | 95.68% |
| Cross-tool | 87.50% | 85.83% | 50.00% | 69.17% |

The correction and delayed-field results are encouraging. Zero stale argument errors are observed for the TriGate variants in Figure 08, compared with about 7.85% for Mem0. Unsafe calls with missing facts were also not observed for the TriGate variants (Mem0: 35%; Full-history: 45%, among expected-clarification checkpoints). Zero observed failures is not a guarantee of safety, and clarification/abstention can reduce stale-call incidence.

Distractors remain the critical failure mode: R succeeds on only 8.63% (approximately 12/139) of those checkpoints. Diagnose entity/subject attribution, task scope, extraction, reconciliation and output suppression separately. R's unnecessary clarification rate is about 18.36%. The error categories can overlap and have different denominators; consult `tables/error_counts.csv` rather than combining percentages. Tool selection alone is not demonstrated to be better; inspect the scoring and separate wrong calls, missing calls and incorrect arguments.

[Scenario performance (PDF)](figures/13_scenario_performance.pdf) · [Error diagnostics (PDF)](figures/08_error_rates.pdf)

## 7. Memory efficiency and token consumption

TriGate-R and W-Key supply a mean 133.09 bytes of serialized memory context to the final reader, a **79.27% reduction versus Mem0** and **90.31% versus Full-history**. Figure 14 compares W-Key with baselines on matched checkpoints where both systems succeed: approximately **74.60% less context versus Mem0** and **88.13% versus Full-history**. The paired subsets differ by baseline; report their denominators from `tables/paired_efficiency.csv` and retain the all-checkpoint comparison.

The logical record payload of R/W-Key is roughly 735 bytes after the initial growth in the length suite. This is not a bound on total storage or RAM: embeddings, indices, caches, metadata, audit logs and backend overhead are separate. Cache hit rates are 83.8% (R), 90.0% (W-Key), and 89.7% (W); higher cache hit rate alone does not imply fewer embedding requests.

The reader receives approximately 744 input tokens for R/W-Key versus 853 for Mem0 and 1,001 for Full-history. The measured TriGate pipeline, however, consumes roughly 8,200 input tokens per checkpoint including extraction and review. Mem0 internal token usage was not instrumented, and embedding tokens are excluded. **Do not claim lower total token use, physical storage, or API cost from the reader-context savings.**

[Reader context (PDF)](figures/04_reader_memory_context.pdf) · [Paired successful context (PDF)](figures/14_joint_success_context.pdf) · [Input tokens (PDF)](figures/10_input_tokens.pdf) · [Embedding cache (PDF)](figures/11_embedding_cache.pdf)

## 8. Latency findings and Phase 2 motivation

The final query-latency plot shows TriGate-R increasing from approximately 1.17 s at one tool to 1.43 s at 20 tools, while Mem0 is around 1.57 s and 1.62 s at those counts. At 20 tools the R processing cycle is approximately 18.9 s, compared with 11.2 s for Mem0. The aggregate R processing cycle is 10.89 s versus 10.17 s for Mem0 and 1.29 s for Full-history. A processing cycle attributes ingestion/review costs from multiple historical events to a checkpoint and excludes setup; it is **not** a live single-request or MCP execution measurement.

Optimize extraction, exact-key lookup, semantic fallback, schema indexing, batched/precomputed embeddings, and revision-aware caching. Instrument gate computation, storage read/write, update visibility, recall, model inference, transport, tool execution and end-to-end latency separately. Compare p50/p95/p99, throughput, total cost and task success on the same workloads.

[Mean cycle latency (PDF)](figures/09_processing_latency.pdf) · [Query latency by tool count (PDF)](figures/16_query_latency_tools.pdf) · [Cycle latency by tool count (PDF)](figures/17_cycle_latency_tools.pdf)

## 9. Remaining research phases

| Phase | Research objective | Required evidence |
|---|---|---|
| 1 — complete | Controlled development evaluation | Frozen V2 results, traces and figures |
| 2 — planned | Real-time MCP integration and unified latency comparison | Native memory adapters (Mem0, Graphiti, Hindsight, Letta, Redis Agent Memory, MemOS), strong structured key-value and full-history baselines; original R/W-Key and optimized RT; identical task inputs; live snapshots and actual state verification |
| 3 — planned | Adaptive memory intelligence | Diagnose distractors, validate subject/task attribution, adaptive decisions on development cases |
| 4 — planned | Gate necessity and statistical validation | All eight gate combinations, threshold sensitivity, paired conversation-level confidence intervals and effect sizes |
| 5 — planned | Generalization and reliability | Frozen held-out tasks, unseen schemas, multiple models, independent public benchmarks, concurrent updates, isolation and recovery |

The proposed Phase 2 dataset includes Mem2ActBench with a separate stateful MCP execution workload. Preserve independent held-out splits for final evaluation. Phase 2 should include all comparison metrics in a unified table and preserve native competitor behavior; clearly disclose configuration or interface differences. The storage experiment should hold memory logic fixed when comparing in-memory, Redis and Bigtable. None of these future experiments are claimed as completed here.

## 10. Reproducibility and artifacts

From the project directory, the report can be regenerated offline (PowerShell):

```powershell
python -m pip install pandas matplotlib numpy
$run = "results\phase1\v2_final\20261208T205942Z_32833f8f"
$report = "results\phase1\analysis_final"
python evaluation/generate_phase1_final_figures.py --import-run "final_060=$run" --sources "$report\v2_sources" --output "$report" --focus final_060 --require-full
```

| Artifact | Purpose |
|---|---|
| [REPORT.md](REPORT.md) | Automatically generated results report |
| [Combined results](tables/combined_results.csv) | Exact aggregate metrics and counts |
| [Run manifest table](tables/run_manifest.csv) | Run metadata and denominators |
| [Scenario results](tables/scenario_results.csv) | Per-condition and per-family results |
| [History length](tables/history_length.csv) | Length sweep |
| [Tool count](tables/tool_count.csv) | Matched tool-count sweep |
| [Cross-tool results](tables/cross_tool_results.csv) | Cross-tool sweep |
| [Paired efficiency](tables/paired_efficiency.csv) | Matched-success and all-pair context reduction |
| [Latency percentiles](tables/latency_percentiles.csv) | Mean, p50, p95 and p99 |
| [Failure counts](tables/error_counts.csv) | Metric-specific denominators and counts |
| [LaTeX tables](latex/paper_tables.tex) | Manuscript-ready tables |
| [Provenance](provenance.json) | Source metadata and hashes |
| [Compact run snapshot](v2_sources/final_060/) | Scored query data, source hashes and aggregate gate audit |
| [Figures](figures/) | 16 PDF/PNG visualizations |

### Limitations and reporting rules

- Phase 1 is a synthetic development suite with host-supplied scopes and mock calls. Do not represent it as held-out, production or actual MCP execution evidence.
- Some conversations are repeated at multiple tool counts; checkpoints are correlated. Use paired, conversation-clustered statistical inference and report macro as well as micro results.
- Weighted admission does not yet improve on rule-based admission; a strong keyed memory baseline and complete gate ablation are needed.
- The Mem0 run used its existing configuration without optional fastembed/BM25 and spaCy features, as indicated by execution logs. Do not generalize this comparison to every Mem0 deployment. Record pinned versions and model/configuration details from the final manifest; future experiments should include a stronger supported configuration.
- Preserve the completed V2 run and do not overwrite it when tuning the fast path or fixing distractors. Document the interruption/resume procedure and filesystem relocation. Verify uniqueness, matching keys, counts and source hashes before reporting results.
- Exact values in this manually written interpretation are provisional until cross-checked with the final CSVs. Figures and tables are descriptive; they do not establish statistical significance.
- Keep secrets, local virtual environments, native database state, recovery backups and proprietary material out of the repository. Inspect the compact snapshot for sensitive information before sharing.

**Conclusion:** Phase 1 supports a promising accuracy–reader-context trade-off and improved cross-tool grounding relative to the tested baselines. It also identifies the next priorities: reduce ingestion overhead, address distractors, isolate gate contributions, and validate on independent real-time workloads.
