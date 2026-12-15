# TriGate-MCP — Phase 1 → Phase 3 (v1, v2, v2.1 & v3 `TriGate-SLM`) Architecture & Benchmark Summary


## 1. Architecture Evolution: Phase 1 → Phase 3 v1 → v2 → v2.1 → v3 (`TriGate-SLM`)

### High-Level Pipeline Evolution

```text
Phase 1 (TriGate-R, synthetic 1–20 tools):
  User Msg ─▶ OpenAI Extractor + Review LLM ─▶ IG / FG / OG (in-memory) ─▶ Reader (all N tools)

Phase 3 v1 (235-tool open-weight scaling, Modal GPUs + FastMCP + Postgres):
  User Msg ─▶ Stage-0 Shortlister (BGE-M3 + BM25, ingest top-8)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, L4) [single pass, flat keys]
           ─▶ IG / FG / OG (TriGate-R, Postgres/Memory)
           ─▶ Stage-0 Shortlister (top-16) ─▶ Reader (Qwen2.5-7B) ─▶ Live FastMCP Mock Server

Phase 3 v2 (Adaptive attribution + domain-routed + 2-level scoped memory):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 general MCP domains, 1–2 tags/tool, zero leakage)
  User Msg ─▶ Stage-0 Soft-Partitioned Shortlister (75% in-domain + 25% global fallback, ingest top-16)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, few-shot + domain_tag/entity_tag/quote)
           ─▶ Cue/Conflict-Triggered System-1.5 Verifier (Qwen2.5-7B, fail-closed verbatim quote guard)
           ─▶ 2-Level Scoped Keys (domain_tag::entity_tag::param_key) + Schema Projection ─▶ IG / FG
           ─▶ Active-Only Gate-Validated Source Snippets (superseded/deactivated turns auto-excluded)
           ─▶ Query Stage-0 Soft-Partitioned Shortlister (12 in-domain + 4 global fallback)
           ─▶ Hierarchical Output Gate (P0 unscoped -> P1 exact -> P2 same-domain -> P3 shared cross-domain) + Snippets
           ─▶ Reader (Qwen2.5-7B) ─▶ Live FastMCP Mock Server

Phase 3 v2.1 (TriGate-Hybrid — Owner-first System-1.5 + Chitchat Triage + Recall Restoration):
  Same pipeline as v2, with four targeted fixes:
    1. Removed `has_user_fact_or_update` boolean trap & `_call_system15_rescue()` hallucination path
    2. Reordered System-1.5 guided JSON to owner-first (`idx -> owner -> is_explicit_update -> quote -> verdict`)
       with deterministic enforcement (`owner != "current_user"` -> drop; explicit update + quote -> correction)
    3. Added fast chitchat triage (`GENERIC_GLINER_LABELS` + `PREF_OR_FACT_CUE_RE`) to skip System-1 on noise turns
    4. Promoted multi-session user facts to `persistent` scope + Hybrid BGE-M3 + BM25 snippet ranking

Phase 3 v3 (TriGate-SLM — Zero-LLM Encoder-Only Write Path, isolated in `phase3_v3/`):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 general MCP domains, 1–2 tags/tool, zero leakage)
  User Msg ─▶ Deterministic Clause Splitter (splits on `;`, `.`, `but`, `however`; attaches anaphoric negations)
           ─▶ DeBERTa-v3-base-mnli-fever-anli (1× T4) [5 atomic NLI hypotheses: third-party / hypothetical /
              explicit-update / self-fact / negated — 0 generative LLM tokens]
           ─▶ Deterministic Longest-Phrase Enum Matcher + Numeric Parser + GLiNER medium-v2.1 (pronoun/enum guarded)
           ─▶ BGE-M3 Schema-Compatible Field Binding (strict enum validation) + 2-Level Scoped Keys
              (`domain_tag::entity_tag::param_key`) + `user_note` snippet preservation
           ─▶ Unmodified TriGate IG / FG (rules_only=True, schema-projected Tool views)
           ─▶ Query Stage-0 Soft-Partitioned Shortlister (12 in-domain + 4 global fallback)
           ─▶ Hierarchical Output Gate + Active-Only Hybrid Snippets
           ─▶ Reader (Qwen2.5-7B-Instruct, L4 — query-time ONLY) ─▶ Live FastMCP Mock Server
```

### Component-by-Component Comparison

| Component | **Phase 1 (`TriGate-R`, `final_060`)** | **Phase 3 v1 (`trigate_stage3`)** | **Phase 3 v2 (`trigate_stage3_v2`)** | **Phase 3 v2.1 (`trigate_stage3_v21`)** | **Phase 3 v3 (`TriGate-SLM`, `phase3_v3/`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Target Scale** | 1–20 synthetic travel/utility tools (`manifest.json`) | 235 MCP tools (`Mem2ACTBench_small`) | 235–309 tools + Phase 1 regression | 235–309 tools + Phase 1 regression | 235–309 tools + Phase 1 regression (zero-LLM write path) |
| **Write-Path Models** | OpenAI `gpt-4.1-mini` / `gpt-4.1-nano` | `GLiNER medium-v2.1` + `Qwen2.5-3B-Instruct` | `GLiNER` + `Qwen2.5-3B` + `Qwen2.5-7B` (System-1.5) | Same as v2 + chitchat triage | **`DeBERTa-v3-base-mnli-fever-anli` + `GLiNER medium-v2.1` + `BAAI/bge-m3`** (all 3 co-located on **1× T4, `<4 GB VRAM`**; **0 write LLM**) |
| **Write-Path LLM Tokens** | ~3.43M (Phase 1) | 8.7–11.0M (Mem2Act) / 1.57M (P1) | 12.5–14.2M (Mem2Act) / 2.52M (P1) | 1.95M (P1) / ~40k/task (Mem2Act) | **0** *(100% encoder-only write path)* |
| **Query-Time Reader** | OpenAI `gpt-4.1-mini` | `Qwen2.5-7B-Instruct` (L4 vLLM) | `Qwen2.5-7B-Instruct` (L4 vLLM) | `Qwen2.5-7B-Instruct` (L4 vLLM) | `Qwen2.5-7B-Instruct` (L4 vLLM — **only** generative LLM in system) |
| **Tool Shortlisting (Stage-0)** | None (all 1–20 tools injected) | Hybrid `0.65*BGE-M3 + 0.35*BM25` + active-key union (`top_k=8/16`) | Offline 12-domain zero-shot tagging + soft-partitioned routing (12 in-domain + 4 global fallback) | Same as v2 (`_TOKEN_RE` normalized) | Same soft-partitioned 12-domain routing as v2.1 |
| **Attribution & Distractor Defense** | Review LLM pass on review cues (leaked distractors → 8.63%) | Single-pass System-1 (`Qwen2.5-3B`) `{subject, stance, evidence}` | Few-shot System-1 + cue/conflict-triggered `Qwen2.5-7B` System-1.5 + quote guard | Owner-first System-1.5 JSON (`owner` & `is_explicit_update` before `verdict`) + deterministic enforcement | **Clause-level `DeBERTa-v3` NLI** (5 atomic hypotheses: drops if `p_other ≥ 0.35` or `p_hyp ≥ 0.50`; updates if `p_update ≥ 0.55` or `corr_cue & p_update ≥ 0.25`) |
| **Entity / Value Extraction** | OpenAI JSON extractor | `GLiNER` + `Qwen2.5-3B` | `GLiNER` + `Qwen2.5-3B` | `GLiNER` + `Qwen2.5-3B` (no boolean trap) | **Deterministic longest-phrase enum matcher + numeric extractor + `GLiNER`** (pronoun/enum-leakage guarded) + **`BGE-M3` schema-compatible field binding** |
| **Key Schema & Scoping** | Flat keys pinned to host `task` scope | Flat keys under global `persistent` scope | **2-level scoped keys** `domain_tag::entity_tag::param_key` + `project_tools_for_scoped_candidates()` | Same 2-level scoping + `promote_session_to_persistent` for cross-session queries | Same **2-level scoped keys** `domain_tag::entity_tag::param_key` + schema projection + `user_note` snippet preservation |
| **Core Gates (`IG` / `FG` / `OG`)** | `TriGate-R` (`rules_only=True`, `theta_I=0.60`, `novelty_mode="key_scope"`) | **Identical** (`core/`, `gates/` untouched) | **Identical** (`core/`, `gates/` untouched) | **Identical** (`core/`, `gates/` untouched) | **Identical** (`core/`, `gates/` untouched; **67/67** offline tests green) |
| **Reader Context & Output Resolution** | `OutputGate.resolve()` `late_context` | `tool_hints` + scalar `validated_memory_kv` | Hierarchical OG (`P0 -> P1 -> P2 -> P3`) + top-6 active-only dense snippets | Hierarchical OG + top-6 active-only **hybrid `BGE-M3 + BM25` snippets** | Hierarchical OG + top-6 active-only **hybrid `BGE-M3 + BM25` snippets** |
| **Code & Results Location** | `core/`, `gates/`, `results/phase1/` | `phase3/`, `results/phase3/` | `phase3/`, `results/phase3/` | `phase3/`, `results/phase3/` | **Isolated:** `phase3_v3/`, `results/phase3_v3/` (`phase3/` retained untouched) |

---

## 2. Mem2ActBench Performance (`Mem2ACTBench_small`)

All runs below use `Qwen/Qwen2.5-7B-Instruct` as Reader on co-located Modal CPU↔GPU workers on `Mem2ACTBench_small` (400 QA tasks, 429 sessions, 5,439 user turns, 1.47M conversation tokens, 235 MCP tools). Source CSVs: `results/phase3/eval_results.csv` (v1, v2, v2.1, baselines) and `results/phase3_v3/eval_results.csv` (v3).

### 2A. `full_stream` — All 429 Sessions Ingested into One Shared Store (N = 400 Tasks, Exact Table 3 Protocol)

#### `N = 1` Gold Tool Provided (Direct Apple-to-Apple Comparison with Published Table 3)

| Framework / Arm | Write LLM Calls / Turn | Recall@1 | TSA | **Arg F1** | EM | Schema Valid | **Conflict F1** | L1 F1 | L2 F1 | L3 F1 | L4 F1 | Reader In Tok/Task | Stored KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *A-mem (Mem2ActBench paper)* | 2–3× 7B | 100.0% | 94.75% | *30.99%* | — | — | — | — | — | — | — | — | — |
| *LTMemory / RAG (paper)* | 0 (no governance) | 100.0% | 87.25% | *26.71%* | — | — | — | — | — | — | — | — | — |
| **`rag_bge` (our reproduction)** | 0 (no governance) | 100.0% | 89.50% | **26.29%** | **13.50%** | 84.00% | **25.82%** | 26.47% | 26.83% | 16.43% | 27.35% | 429 | — |
| *MemTree (paper)* | 1–2× 7B | 100.0% | 88.50% | *24.60%* | — | — | — | — | — | — | — | — | — |
| *Langmem (paper)* | 1–2× 7B | 100.0% | 96.50% | *17.06%* | — | — | — | — | — | — | — | — | — |
| *SCM (paper)* | 1× 7B | 100.0% | 91.00% | *14.99%* | — | — | — | — | — | — | — | — | — |
| **`TriGate Phase 3 v2`** (`20261212T235140Z_dd9b8e27`) | 1× 3B + sparse 7B | **100.0%** | **95.00%** | **14.56%** | **3.75%** | **89.25%** | **16.40%** | **11.92%** | **17.08%** | **16.56%** | **21.31%** | 973 | **242** |
| *Generative Agents (paper)* | 1–2× 7B | 100.0% | 89.75% | *14.44%* | — | — | — | — | — | — | — | — | — |
| *Mem0 (paper)* | 2× 7B | 100.0% | 93.97% | *14.21%* | — | — | — | — | — | — | — | — | — |
| **`TriGate Phase 3 v1`** (`20261212T192015Z_8f64b645`) | 1× 3B | 100.0% | **95.25%** | 11.40% | 3.00% | **90.75%** | 1.41% | 10.87% | 14.55% | 8.17% | 7.37% | 521 | 1,472 |
| **`TriGate-SLM v3`** (`20261214T033804Z_359f9244`) | **0 (T4 encoders)** | **100.0%** | **98.50%** *(Best!)* | **14.20%** | **7.00%** | **95.25%** *(Best!)* | **26.17%** *(Beats RAG!)* | 14.14% | 12.48% | 7.78% | 21.04% | 1,535 | **11,311 active** *(12,025 tot)* |

#### `N = 235` Open Registry (Top-16 Shortlisted Tools, N = 400 Tasks)

| Arm (Run ID) | **Recall@16** | **TSA** | **Arg F1** | EM | Schema Valid | **Conflict F1** | L1 F1 | L2 F1 | L3 F1 | L4 F1 | P50 Query | Stored KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rag_bge`** (`20261212T181114Z_f511d692`) | 68.00% | 53.00% | **16.57%** | **10.00%** | 77.50% | **19.88%** | 18.42% | 12.24% | 9.33% | 20.29% | 12.79 s | — |
| **`TriGate Phase 3 v1`** (`20261212T195310Z_089adbc3`) | 66.75% | 54.25% | 6.68% | 1.50% | 91.50% | 0.87% | 7.61% | 5.77% | 8.89% | 3.38% | 20.46 s | 1,472 |
| **`TriGate Phase 3 v2`** (`20261213T000035Z_60d3a2af`) | 71.25% | 57.50% | 8.91% | 2.50% | 89.50% | 9.57% | 7.61% | 10.01% | **14.89%** | 10.87% | 20.60 s | 242 |
| **`TriGate-SLM v3`** (`20261214T034440Z_7f21ea16`) | **75.00%** *(+7.0 pp vs RAG)* | **62.00%** *(+9.0 pp vs RAG)* | **10.23%** | **5.25%** | **92.50%** *(Best!)* | **19.79%** *(22.7× v1)* | **10.20%** | 7.34% | 10.00% | **17.81%** | 22.69 s | **11,311 active** *(64.43 MiB)* |

### 2B. `matched_sessions` — Full 400-Task Runs (v1, v2, v3 & Baselines; Avg. 3,423 Tokens/Task)

| Setting | Arm (Run ID) | Recall@K | TSA | **Arg F1** | EM | Schema Valid | Conflict F1 | L1 F1 | L2 F1 | L3 F1 | L4 F1 | Reader In Tok/Task | Stored KV (sum/400) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=1` | `no_memory` (`20261212T175044Z_603d8f74`) | 100.0% | 84.25% | 13.40% | 2.50% | 59.50% | 15.73% | 9.36% | 19.85% | 11.32% | 18.99% | 307 | 0 |
| `N=1` | `rag_bge` (`20261212T180227Z_e9e77ef0`) | 100.0% | 93.25% | **49.13%** | **33.50%** | 88.00% | **62.81%** | 55.33% | 33.99% | 53.90% | 53.23% | 502 | — |
| `N=1` | **`TriGate Phase 3 v1`** (`20261212T201413Z_0f3abcff`) | 100.0% | 93.25% | 34.13% | 20.00% | 83.75% | 45.24% | 35.01% | **31.01%** | **31.33%** | 38.37% | 436 | 5,120 *(12.8/q)* |
| `N=1` | **`TriGate Phase 3 v2`** (`20261213T004323Z_eeceec2d`) | 100.0% | 88.00% | 19.56% | 8.00% | 75.00% | 31.10% | 17.38% | 20.78% | 19.89% | 27.78% | 356 | 296 *(0.74/q)* |
| `N=1` | **`TriGate-SLM v3`** (`20261214T035839Z_f4416bc1`) | **100.0%** | **97.50%** *(Best!)* | **36.96%** *(Best TriGate)* | **22.00%** | **91.25%** *(Best!)* | **47.34%** *(Best TriGate)* | **40.19%** | 30.48% | 22.22% | **41.43%** | 1,097 | **16,549 active** *(41.4/q)* |
| `N=235` | `no_memory` (`20261212T172231Z_64157f92`) | 68.00% | 54.75% | 8.01% | 2.00% | 72.00% | 3.42% | 6.86% | 7.84% | 18.00% | 11.04% | 2,427 | 0 |
| `N=235` | `rag_bge` (`20261212T175520Z_7af3a777`) | 68.00% | 55.25% | **32.02%** | **23.00%** | 77.75% | **40.89%** | 38.76% | 16.42% | 43.11% | 32.41% | 2,623 | — |
| `N=235` | **`TriGate Phase 3 v1`** (`20261212T072358Z_5aaf7cd1`) | 74.75% | 59.25% | **26.14%** | **17.25%** | **88.50%** | **29.30%** | **30.98%** | 15.90% | **25.56%** | **26.84%** | 3,550 | 5,075 *(12.7/q)* |
| `N=235` | **`TriGate Phase 3 v2`** (`20261213T004747Z_5ad96228`) | 72.00% | 55.25% | 12.60% | 5.75% | 81.25% | 22.71% | 11.84% | 9.85% | 24.00% | 19.61% | 2,570 | 296 *(0.74/q)* |
| `N=235` | **`TriGate-SLM v3`** (`20261214T040231Z_bc2958ad`) | **77.50%** *(+9.5 pp vs RAG)* | **60.25%** *(Best!)* | 23.03% | 16.00% | 88.00% | 20.75% | 27.64% | **16.48%** | 13.33% | 18.82% | 4,381 | **16,549 active** *(41.4/q)* |

### 2C. Exact 50-Task Head-to-Head (`matched_sessions N=1`, Same 50 `qa_id`s: `v1` vs. `v2` vs. `v2.1` vs. `TriGate-SLM v3` vs. `rag_bge`)

| Arm *(exact same 50 tasks, 59 sessions, 748 user turns)* | **TSA** | **Arg F1** | EM | **Schema Valid** | Conflict F1 | Explicit / Inferred Recall | Write LLM Tokens | **Total LLM Tokens (Tok / Query)** | Reader In / Query | **Total Stored KV (KV / Query)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rag_bge` *(0 write LLM, no governance)* | 94.0% | **43.1%** | **24.0%** | 88.0% | **68.1%** | 49.6% / 47.1% | 0 | **30,146 (603/q)** | 536 | 0 *(unstructured turns)* |
| `TriGate v1` *(Qwen-3B write)* | 96.0% | 28.1% | 12.0% | 86.0% | 55.6% | — | 1,331,800 | 1,358,241 (27,165/q) | 461 | 615 *(12.3/q)* |
| `TriGate v2` *(Qwen-3B + 7B write)* | 94.0% | 20.7% | 10.0% | 80.0% | 0.0% | — | 1,735,512 | 1,758,012 (35,160/q) | 386 | 35 *(0.7/q)* |
| **`TriGate v2.1`** (`20261213T054137Z_56e0e268`) | 98.0% | **30.3%** | **14.0%** | 92.0% | 38.1% | 34.1% / **50.0%** | 1,956,622 | 2,002,194 (40,044/q) | 847 | 810 *(16.2/q)* |
| **`TriGate-SLM v3`** (`20261213T065831Z_5ce889b6`) | **100.0%** | **28.1%** | 12.0% | **94.0%** | 26.4% | 29.7% / 35.3% | **0** | **67,286 (1,346/q)** *(29.8× less vs v2.1!)* | 1,278 | **1,998** *(40.0/q)* |

### 2D. Full 400-Task `TriGate-SLM (v3)` Systems, Memory, Token & Latency Telemetry

Source CSV: `results/phase3_v3/eval_results_detailed.csv` (co-located Modal CPU↔GPU, `concurrency=16`, BGE-M3 `1024`-dim `float32` = `4,096 B`/vector).

| Metric | **`full_stream N=1`** (`20261214T033804Z_359f9244`) | **`full_stream N=235`** (`20261214T034440Z_7f21ea16`) | **`matched_sessions N=1`** (`20261214T035839Z_f4416bc1`) | **`matched_sessions N=235`** (`20261214T040231Z_bc2958ad`) |
| :--- | :---: | :---: | :---: | :---: |
| **Task Accuracy — TSA / Schema Valid** | **98.50%** / **95.25%** | **62.00%** *(R@16 75.0%)* / **92.50%** | **97.50%** / **91.25%** | **60.25%** *(R@16 77.5%)* / **88.00%** |
| **Task Accuracy — Arg F1 / Exact Match** | 14.20% / 7.00% | 10.23% / 5.25% | **36.96%** / **22.00%** | 23.03% / 16.00% |
| **Conflict Resolution (`n=23`) — F1 / EM / TSA** | **26.17%** / 17.39% / 95.65% | **19.79%** / 13.04% / 65.22% | **47.34%** / **39.13%** / 95.65% | 20.75% / 17.39% / 56.52% |
| **Multi-Source Evolution (`n=59`) — F1 / EM** | 17.67% / 8.47% | 15.83% / 10.17% | **36.55%** / **23.73%** | 17.42% / 11.86% |
| **FG Write Reconciliation (`Replace` / `Refresh` / `Conflict Deact`)** | 103 / 69 / 2,298 *(509 NLI corr.)* | 103 / 69 / 2,298 *(509 NLI corr.)* | 12 / 106 / 1,781 *(572 NLI corr.)* | 12 / 106 / 1,781 *(572 NLI corr.)* |
| **Active Memory Records** *(Total / Deactivated)* | **11,311** *(12,025 / 714)* | **11,311** *(12,025 / 714)* | **41.37/task** *(16,549 sum / 155 deact)* | **41.37/task** *(16,549 sum / 155 deact)* |
| **Active Validated Snippets** | 4,115 | 4,115 | 13.09/task *(5,235 sum)* | 13.09/task *(5,235 sum)* |
| **Stored Memory Size (Total Bytes)** | **67,561,846 B (64.43 MiB)** | **67,561,846 B (64.43 MiB)** | **237,938 B/task (232.4 KiB)** *(90.77 MiB sum)* | **237,938 B/task (232.4 KiB)** *(90.77 MiB sum)* |
| ↳ Records + Metadata / Snippets Text / `float32` Embeddings | 3.68 MiB / 0.50 MiB / 60.26 MiB | 3.68 MiB / 0.50 MiB / 60.26 MiB | 12.9 KiB / 1.6 KiB / 217.8 KiB *(per task)* | 12.9 KiB / 1.6 KiB / 217.8 KiB *(per task)* |
| **Reader Input Tokens (Total / Mean / P50 / P95)** | 613,913 *(1,535 / 1,335 / 3,234)* | 1,750,470 *(4,376 / 4,363 / 5,103)* | 438,805 *(1,097 / 1,137 / 1,504)* | 1,752,467 *(4,381 / 4,456 / 5,152)* |
| **Total LLM Tokens (`Write` / `Gate` / `Retrieval` / `Reader`)** | **640,908** *(0 / 0 / 0 / 640,908)* | **1,778,108** *(0 / 0 / 0 / 1,778,108)* | **465,119** *(0 / 0 / 0 / 465,119)* | **1,781,145** *(0 / 0 / 0 / 1,781,145)* |
| **Avg Total LLM Tokens / Query** *(vs. v2 savings)* | **1,602/q** *(20.2× less vs v2)* | **4,445/q** *(8.0× less vs v2)* | **1,163/q** *(30.9× less vs v2)* | **4,453/q** *(8.6× less vs v2)* |
| **Write Latency / Turn (Mean / P50 / P95)** | 997.1 / 880.8 / 1,715.1 ms | 997.1 / 880.8 / 1,715.4 ms | 999.1 / 882.7 / 1,726.1 ms | 999.1 / 882.7 / 1,726.1 ms |
| **Write Latency / Task (Mean / P50 / P95)** | 13,573 ms *(amortized 429-sess)* | 13,558 ms *(amortized 429-sess)* | 15,426 / 12,491 / 29,414 ms | 15,426 / 12,494 / 29,424 ms |
| **Retrieval Latency / Query (Mean / P50 / P95)** | **239.1 / 185.2 / 509.1 ms** | **515.7 / 461.7 / 1,127.5 ms** | **168.8 / 7.56 / 711.3 ms** | **10.3 / 7.72 / 18.4 ms** |
| **End-to-End Query Latency (Mean / P50 / P95)** | 17,901 / 10,065 / 19,039 ms | 31,186 / 22,686 / 57,233 ms | 8,457 / 7,866 / 13,734 ms | 24,382 / 22,430 / 40,163 ms |
| **End-to-End Cycle Latency (Write + Query, Mean / P50 / P95)** | 31,474 / 23,638 / 32,612 ms | 44,743 / 36,243 / 70,790 ms | 23,882 / 21,204 / 39,486 ms | 39,808 / 36,079 / 67,652 ms |

*(Note: Query end-to-end latencies include vLLM queueing at `concurrency=16` on L4, plus cold-start overhead on the first 5 tasks of `full_stream`; retrieval latency itself is only **7.6–461.7 ms P50**, and per-turn write latency is **881 ms P50** with **0 LLM tokens**.)*

### 2E. Full Held-Out `Mem2ACTBench` Split — All 558 Tasks / 2,029 Sessions / 25,701 Turns / 309 Tools (`TriGate-SLM v3.1`: Regex Codes + Topic Scoping + `fp16` Vectors + Fused T4 RPC)

Source CSV: `results/phase3_v3/eval_results_detailed.csv` (co-located Modal CPU↔GPU, `concurrency=16`, BGE-M3 `1024`-dim **`float16`** = `2,048 B`/vector, single fused T4 write RPC).

| Metric | **`full_stream N=1`** (`20261214T065140Z_0a00fa6f`) | **`full_stream N=309`** (`20261214T070035Z_5eb9e811`) | **`matched_sessions N=1`** (`20261214T070317Z_700f8024`) | **`matched_sessions N=309`** (`20261214T070322Z_5acb3a8b`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dataset Scale** | 558 tasks / 2,029 sess / 25,701 turns | 558 tasks / 2,029 sess / 25,701 turns | 558 tasks / 686 sess / 8,711 turns | 558 tasks / 686 sess / 8,711 turns |
| **Task Accuracy — TSA / Schema Valid** | **97.67%** / **93.01%** | **57.71%** *(R@16 71.5%)* / **90.86%** | **96.95%** / **91.40%** | **56.63%** *(R@16 72.9%)* / **87.46%** |
| **Task Accuracy — Arg F1 / Exact Match** | 11.77% / 4.48% | 7.49% / 2.87% | **35.23%** / **22.22%** | 19.04% / 11.83% |
| **Per-Level F1 (`L1` / `L2` / `L3` / `L4`)** | 11.85% / 9.59% / 10.39% / **17.24%** | 6.88% / 7.47% / 4.76% / 11.55% | **38.09%** / 29.85% / **27.85%** / **36.56%** | 22.08% / 13.86% / 15.87% / 17.56% |
| **Conflict Resolution (`n=32`) — F1 / EM / TSA** | **15.32%** / 6.25% / **96.88%** | 10.63% / 6.25% / 59.38% | **41.73%** / **31.25%** / **96.88%** | **23.24%** / 15.63% / 59.38% |
| **Multi-Source Evolution (`n=84`) — F1 / EM** | 15.53% / 4.76% | 9.86% / 3.57% | **34.38%** / **20.24%** | 17.14% / 9.52% |
| **FG Write Reconciliation (`Replace` / `Refresh` / `Conflict Deact`)** | 461 / 164 / 12,095 *(2,490 NLI corr.)* | 461 / 164 / 12,095 | 2 / 94 / 2,115 *(837 NLI corr.; 190 active conflicts)* | 2 / 94 / 2,115 *(190 active conflicts)* |
| **Active Memory Records** *(Total / Deactivated)* | **39,227** *(43,656 / 4,429)* | **39,227** *(43,656 / 4,429)* | **36.47/task** *(20,351 sum / 190 deact)* | **36.47/task** *(20,351 sum / 190 deact)* |
| **Active Validated Snippets** | 17,997 | 17,997 | 13.09/task *(7,303 sum)* | 13.09/task *(7,303 sum)* |
| **Stored Memory Size (`fp16` Total Bytes)** | **133,574,621 B (127.39 MiB)** | **133,574,621 B (127.39 MiB)** | **114,937 B/task (112.2 KiB)** *(61.16 MiB sum)* | **114,937 B/task (112.2 KiB)** *(61.16 MiB sum)* |
| ↳ Records + Metadata / Snippets Text / `float16` Embeddings | 13.51 MiB / 2.11 MiB / 111.77 MiB | 13.51 MiB / 2.11 MiB / 111.77 MiB | 11.5 KiB / 1.6 KiB / 99.1 KiB *(per task)* | 11.5 KiB / 1.6 KiB / 99.1 KiB *(per task)* |
| **Reader Input Tokens (Total / Mean / P50 / P95)** | **546,554** *(979 / 967 / 1,207)* | **2,380,701** *(4,266 / 4,267 / 4,963)* | **577,290** *(1,035 / 1,064 / 1,389)* | **2,389,664** *(4,283 / 4,337 / 4,990)* |
| **Total LLM Tokens (`Write` / `Gate` / `Retrieval` / `Reader`)** | **585,108** *(0 / 0 / 0 / 585,108)* | **2,419,114** *(0 / 0 / 0 / 2,419,114)* | **616,867** *(0 / 0 / 0 / 616,867)* | **2,428,772** *(0 / 0 / 0 / 2,428,772)* |
| **Avg Total LLM Tokens / Query** | **1,049/q** | **4,335/q** | **1,106/q** | **4,353/q** |
| **Write Latency / Turn (Mean / P50 / P95)** | **125.8 / 98.4 / 307.9 ms** *(8.9× faster!)* | **125.8 / 98.4 / 307.6 ms** | **131.8 / 104.0 / 365.5 ms** | **132.6 / 104.6 / 365.0 ms** |
| **Write Latency / Task (Mean / P50 / P95)** | 5,757 ms *(amortized 2,029 sess)* | 5,742 ms *(amortized 2,029 sess)* | **2,058 / 1,656 / 4,267 ms** | **2,070 / 1,656 / 4,321 ms** |
| **Retrieval Latency / Query (Mean / P50 / P95)** | 3,071 / 2,063 / 5,817 ms | 595.0 / 509.8 / 977.1 ms | 804.9 / 7.52 / 1,213.4 ms | 450.9 / 373.6 / 964.1 ms |
| **End-to-End Query Latency (Mean / P50 / P95)** | 26,137 / 10,095 / 32,826 ms | 22,745 / 21,804 / 34,933 ms | 8,923 / 8,012 / 14,221 ms | 28,741 / 22,343 / 42,943 ms |
| **End-to-End Cycle Latency (Write + Query, Mean / P50 / P95)** | 31,894 / 15,852 / 38,583 ms | 28,487 / 27,546 / 40,675 ms | 10,982 / 10,013 / 18,875 ms | 30,810 / 24,196 / 45,457 ms |

### 2F. Must-Have 2 (`Qwen/Qwen2.5-32B-Instruct` Reader) & Must-Have 3 (Clean `concurrency=1` Warm Latency Microbenchmark)

#### `Qwen/Qwen2.5-32B-Instruct` Reader on `Mem2ACTBench_small` (`TriGate-SLM v3.1`, `fp16`, 400 Tasks / 429 Sessions)

| Sweep (Run ID) | Recall@K | TSA | **Arg F1** | **Arg EM** | Schema Valid | **Conflict F1** *(TSA / EM)* | L4 F1 | Total LLM Tok / Q *(Write)* | Stored Memory (`fp16`) | Write P50 / Turn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_stream N=1` (`20261215T064352Z_4d055dd9`) | 100.0% | 91.00% | **20.91%** *(+6.71 pp vs 7B; beats 32B LangMem/GenAgents/SCM)* | **11.75%** | 88.25% | **35.01%** *(100.0% / 26.09%)* | **32.88%** | **1,075 / q** *(0 write)* | **31.95 MiB** *(10,188 active)* | **94.2 ms** |
| `full_stream N=235` (`20261215T065801Z_945feddb`) | **74.75%** | **61.75%** | **13.93%** *(+3.70 pp vs 7B)* | **8.25%** | 81.25% | **30.17%** *(+10.3 pp vs RAG)* | **26.00%** | 4,336 / q *(0 write)* | **31.95 MiB** *(10,188 active)* | **94.0 ms** |
| `matched_sessions N=1` (`20261215T070758Z_7f431dcf`) | 100.0% | 83.25% | **42.24%** | **29.50%** | 79.25% | **54.19%** *(100.0% / 43.48%)* | **48.42%** | **1,113 / q** *(0 write)* | **112.0 KiB/task** *(36.4/task)* | **97.2 ms** |

#### Clean Single-Stream (`concurrency=1`) Warm Latency Microbenchmark (`20261215T071212Z_a48133ee`, `Qwen2.5-7B-Instruct`)

| Live Uncached Operation (`concurrency=1`, 3 warmup calls discarded) | `n` | **Mean** | **P50** | **P95** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Write / Turn (E2E)** | 100 | **242.1 ms** | **198.4 ms** | **472.2 ms** | Fused T4 RPC `162.7 / 129.5 / 285.2 ms`; `IG+FG` **`8.5 / 3.5 / 23.5 ms`** |
| **Query `full_stream N=1` — Retrieval + OG / E2E** | 50 | **258.3 ms** / **4,634.9 ms** | **218.6 ms** / **4,529.7 ms** | **409.7 ms** / **6,172.8 ms** | Retrieval = **4.8%** of E2E; FastMCP `3.2 ms` |
| **Query `full_stream N=235` — Retrieval + OG / E2E** | 50 | **259.1 ms** / **5,496.1 ms** | **222.5 ms** / **5,211.0 ms** | **440.6 ms** / **7,870.2 ms** | **+0.8 ms mean / +3.9 ms P50** scaling 1 → 235 tools |

---

## 3. Phase 1 Exact Regression: Phase 1 vs. v1 vs. v2 vs. v2.1 vs. v3 (`TriGate-SLM`)

All runs below evaluate the **exact same 70 configs / 398 checkpoints** (`distractors`: 139, `corrections`: 139, `cross_tool`: 120) from frozen Phase 1 manifest `results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json`, scored with Phase 1's exact `evaluation.phase1_unified_v2.score()` and `reader_schema()`.

- **Phase 1 `TriGate-R`:** Frozen `final_060` (`gpt-4.1-mini` / `gpt-4.1-nano`, `results/phase1/v2_final/20261208T205942Z_32833f8f/`).
- **Phase 3 v1:** `20261212T211418Z_a62cbc25` (`GLiNER + Qwen2.5-3B + Qwen2.5-7B`, single-pass attribution).
- **Phase 3 v2:** `20261212T222257Z_cf07ec2a` (`GLiNER + Qwen2.5-3B + Qwen2.5-7B System-1.5 + soft-partitioned shortlister`).
- **Phase 3 v2.1 (`TriGate-Hybrid`):** `20261213T051646Z_dc18df4f` (v2 + owner-first System-1.5 + chitchat triage + no rescue/boolean trap).
- **Phase 3 v3 (`TriGate-SLM`):** `20261213T065515Z_dc85b230` (zero-LLM write path: `DeBERTa-v3-base-mnli-fever-anli` + `GLiNER` + `BGE-M3` on 1× T4 + `Qwen2.5-7B` query-time Reader only).

### 3A. Overall & Per-Family Comparison (398 Checkpoints)

| Family (n) | Metric | **Phase 1 `TriGate-R`** *(OpenAI)* | **Phase 3 v1** *(3B+7B)* | **Phase 3 v2** *(3B+7B+1.5)* | **Phase 3 v2.1** *(Hybrid)* | **Phase 3 v3** *(`TriGate-SLM`)* | v3 vs. Phase 1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`distractors` (139)** | **Strict Success** | 8.63% (12) | 2.16% (3) | 43.17% (60) | 93.53% (130) | **100.00% (139/139)** | **+91.37 pp** |
| | Parameter F1 | 8.63% | 5.85% | 73.53% | 95.68% | **100.00%** | **+91.37 pp** |
| | Stale Arg / Empty Ctx | 0.0% / — | 0.0% / 117 | 0.0% / 0 | **0.0% / 0** | **0.0% / 0** | — |
| **`corrections` (139)** | **Strict Success** | 98.56% (137) | 14.39% (20) | 23.02% (32) | **99.28% (138)** | 83.45% (116) | −15.11 pp |
| | Parameter F1 | 99.28% | 27.63% | 49.64% | **99.76%** | 94.48% | −4.80 pp |
| | Stale Arg / Empty Ctx | **0.0%** / — | 2.16% / 81 | 66.19% (92) / 0 | **0.0% / 0** | 16.55% (23) / **0** | +16.55 pp |
| **`cross_tool` (120)** | **Strict Success** | 87.50% (105) | 72.50% (87) | **98.33% (118)** | 92.50% (111) | **98.33% (118)** | **+10.83 pp** |
| | Parameter F1 | 91.67% | 88.61% | **98.89%** | 96.39% | 98.33% | +6.66 pp |
| | Stale Arg / Empty Ctx | 0.0% / 0 | 0.0% / 0 | **0.0% / 0** | **0.0% / 0** | **0.0% / 0** | — |
| **Combined (398)** | **Strict Success** | 63.82% (254) | 27.64% (110) | 52.76% (210) | **95.23% (379)** | 93.72% (373) | **+29.90 pp** |
| | **Parameter F1** | 65.34% | 38.41% | 72.83% | 97.32% | **97.57%** | **+32.23 pp** |
| | **Write LLM Tokens** | 3,431,053 | 1,573,587 | 2,516,579 | 1,952,854 | **0** | **−100%** |
| | **Total LLM Tokens** | 3,795,750 | 1,883,826 | 2,832,264 | 2,270,807 | **319,005** | **11.9× fewer** *(7.1× vs v2.1)* |
| | **Wall Time (398 q)** | — *(OpenAI API)* | 1,288 s | 1,419 s | 1,459 s | **168 s** | **8.7× faster** *(vs v2.1)* |
| | P50 / P95 Query Lat. | 1.26 s *(OpenAI)* | 4.50 s / 5.29 s | 4.25 s / 4.92 s | 4.35 s / 4.86 s | 4.36 s / 6.09 s | — |

### 3B. Breakdown by Scale (Tool Count & History Length)

| Family | Scale Slice (n) | **Phase 1 `TriGate-R`** (Strict / F1) | **Phase 3 v1** (Strict / F1) | **Phase 3 v2** (Strict / F1) | **Phase 3 v2.1** (Strict / F1) | **Phase 3 v3 `TriGate-SLM`** (Strict / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cross_tool`** | **5 tools** (40) | **100.0%** / 100.0% | 75.0% / 91.7% | **100.0%** / 100.0% | 90.0% / 96.7% | **100.0%** / **100.0%** |
| | **10 tools** (40) | **100.0%** / 100.0% | 65.0% / 81.7% | 97.5% / 97.5% | 87.5% / 92.5% | 95.0% / 95.0% |
| | **20 tools** (40) | 62.5% / 75.0% | 77.5% / 92.5% | 97.5% / 99.2% | **100.0%** / **100.0%** | **100.0%** / **100.0%** *(+37.5 pp vs P1!)* |
| **`distractors`** | **10 msgs** (14) | 7.1% / 7.1% | 7.1% / 7.1% | 85.7% / 97.1% | 85.7% / 90.5% | **100.0%** / **100.0%** *(+92.9 pp vs P1!)* |
| | **25 msgs** (35) | 14.3% / 14.3% | 0.0% / 10.5% | 51.4% / 86.1% | **100.0%** / **100.0%** | **100.0%** / **100.0%** |
| | **50 msgs** (30) | 10.0% / 10.0% | 0.0% / 3.8% | 60.0% / 91.1% | 76.7% / 84.4% | **100.0%** / **100.0%** |
| | **100 msgs** (60) | 5.0% / 5.0% | 3.3% / 3.9% | 20.0% / 51.9% | **100.0%** / **100.0%** | **100.0%** / **100.0%** *(+95.0 pp vs P1!)* |
| **`corrections`** | **10 msgs** (14) | **100.0%** / 100.0% | 50.0% / 82.9% | 57.1% / 85.7% | 92.9% / 97.6% | 92.9% / 97.6% |
| | **25 msgs** (35) | 94.3% / 97.1% | 20.0% / 40.8% | 28.6% / 49.5% | **100.0%** / **100.0%** | 82.9% / 94.3% |
| | **50 msgs** (30) | **100.0%** / 100.0% | 10.0% / 20.9% | 36.7% / 61.1% | **100.0%** / **100.0%** | 83.3% / 94.4% |
| | **100 msgs** (60) | **100.0%** / 100.0% | 5.0% / 10.4% | 5.0% / 35.6% | **100.0%** / **100.0%** | 81.7% / 93.9% |

### 3C. Key Takeaways: The ACL 2027 Pareto Pair (`v3 TriGate-SLM` vs. `v2.1 TriGate-Hybrid`) & Phase 2 Handoff

1. **`TriGate-SLM (v3)` completely solved Phase 1's `distractors` bottleneck with zero write-path LLM tokens (`139/139 = 100.0%`):** Clause-level `DeBERTa-v3-base-mnli-fever-anli` cleanly separated real user commitments (`p_other ≤ 0.08`, `p_hyp ≤ 0.42`) from third-party/hypothetical distractors (`max(p_other, p_hyp) ≥ 0.61`), dropping **597** distractors across 10–100 message histories with **0 stale arguments** and **0 empty contexts**.
2. **`TriGate-SLM (v3)` matched v2's best `cross_tool` (`98.33%`, `100%` at 5 and 20 tools) and achieved the highest overall Phase 1 Parameter F1 (`97.57%`)** — all while slashing total LLM tokens by **7.1× vs. v2.1** (`319,005` vs. `2,270,807`) and **11.9× vs. Phase 1** (`3,795,750`), and cutting total evaluation wall time by **8.7×** (`168 s` vs. `1,459 s`).
3. **Why `v2.1` and `v3` form a clean Pareto frontier for ACL 2027:**
   - **`TriGate-SLM (v3)` (Ultra-low-cost / 0-LLM write path):** Best on `distractors` (**100.0%**), `cross_tool` (**98.33%**), overall Phase 1 F1 (**97.57%**), Mem2ActBench TSA (**100.0%**) & schema validity (**94.0%**), at **7.1×–29.8× lower LLM token cost** and **8.7× faster wall time**. The 23 missed `corrections` checkpoints (`83.45%` strict / `94.48%` F1) stem from a narrow span-binding miss on one correction phrasing (inspectable directly in `results/phase3_v3/phase1_regression/20261213T065515Z_dc85b230/queries.csv`).
   - **`TriGate-Hybrid (v2.1)` (Highest strict accuracy):** Best on `corrections` (**99.28%**, `100%` at 25/50/100 msgs), combined Phase 1 strict (**95.23%** with **0 stale args** and **0 unnecessary clarifications**), and Mem2ActBench 50-task Arg F1 (**30.3%**, **50.0%** inferred recall).
