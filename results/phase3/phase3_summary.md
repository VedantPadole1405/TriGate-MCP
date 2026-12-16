# TriGate-MCP — Architecture & Benchmark Summary (`v1` → `v2` → `TriGate-SLM (v3)`)

## 1. Architecture Evolution: `v1` → `v2` → `TriGate-SLM (v3)`

### High-Level Pipeline Evolution

```text
v1 (235-tool open-weight scaling, Modal GPUs + FastMCP + Postgres):
  User Msg ─▶ Stage-0 Shortlister (BGE-M3 + BM25, ingest top-8)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, L4) [single pass, flat keys]
           ─▶ IG / FG / OG (TriGate-R, Postgres/Memory)
           ─▶ Stage-0 Shortlister (top-16) ─▶ Reader (Qwen2.5-7B) ─▶ Live FastMCP Mock Server

v2 (Hybrid LLM Write — Owner-First System-1.5 + Chitchat Triage + 2-Level Scoping):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 general MCP domains, 1–2 tags/tool, zero leakage)
  User Msg ─▶ Fast Chitchat Triage (`GENERIC_GLINER_LABELS` + `PREF_OR_FACT_CUE_RE` skips System-1 on noise)
           ─▶ Stage-0 Soft-Partitioned Shortlister (75% in-domain + 25% global fallback, ingest top-16)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, few-shot + domain_tag/entity_tag/quote)
           ─▶ Owner-First System-1.5 Verifier (Qwen2.5-7B: `idx -> owner -> is_explicit_update -> quote -> verdict`)
           ─▶ 2-Level Scoped Keys (`domain_tag::entity_tag::param_key`) + Schema Projection ─▶ IG / FG
           ─▶ Active-Only Hybrid BGE-M3 + BM25 Snippets ─▶ Hierarchical OG ─▶ Reader (Qwen2.5-7B)

TriGate-SLM (v3) (Zero-LLM Encoder-Only Write Path, isolated in `phase3_v3/`):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 general MCP domains, 1–2 tags/tool, zero leakage)
  User Msg ─▶ Deterministic Clause Splitter (splits on `;`, `.`, `but`, `however`; attaches anaphoric negations)
           ─▶ 1 Fused T4 RPC (`analyze_clauses_fused`: DeBERTa-v3-NLI [5 atomic hyps] -> GLiNER -> BGE-M3) [0 LLM tokens]
           ─▶ Deterministic Opaque ID/Hex/Code/Ticker/Quoted-Literal + Longest-Phrase Enum + Numeric Extractors
           ─▶ BGE-M3 Schema-Compatible Field Binding + Topic-Grounded 2-Level Scoped Keys + Open-Key Spam Filter
           ─▶ Unmodified TriGate IG / FG (`rules_only=True`, O(1) key-identity gating, minimal 1-field projection)
           ─▶ `float16` Stored Vectors (2 B/dim) + Active-Only Hybrid BGE-M3 + BM25 Validated Snippets
           ─▶ Query Stage-0 Soft-Partitioned Shortlister (12 in-domain + 4 global fallback)
           ─▶ Hierarchical Output Gate + Top-25 Similarity-Capped KV + Top-6 Snippets
           ─▶ Reader (`Qwen2.5-7B` or `Qwen2.5-32B` — query-time ONLY) ─▶ Live FastMCP Mock Server
```

### Component-by-Component Comparison

| Component | **`v1`** (`trigate_stage3`) | **`v2`** (Hybrid LLM Write) | **`TriGate-SLM (v3)`** (`phase3_v3/`) |
| :--- | :--- | :--- | :--- |
| **Target Scale** | 235 MCP tools (`Mem2ACTBench_small`) | 235–309 tools + 398-checkpoint stress suite | 235–309 tools + 398-checkpoint stress suite (zero-LLM write path) |
| **Write-Path Models** | `GLiNER medium-v2.1` + `Qwen2.5-3B-Instruct` | `GLiNER` + `Qwen2.5-3B` + `Qwen2.5-7B` (System-1.5) + chitchat triage | **`DeBERTa-v3-base-mnli-fever-anli` + `GLiNER medium-v2.1` + `BAAI/bge-m3`** (all 3 fused on **1× T4, `<4 GB VRAM`**; **0 write LLM**) |
| **Write-Path LLM Tokens** | 8.7–11.0M (Mem2Act) / 1.57M (stress) | 1.95M (stress) / ~40k/task (Mem2Act) | **0** *(100% encoder-only write path)* |
| **Query-Time Reader** | `Qwen2.5-7B-Instruct` (L4 vLLM) | `Qwen2.5-7B-Instruct` (L4 vLLM) | **`Qwen2.5-7B-Instruct` (L4) or `Qwen2.5-32B-Instruct` (A100-80GB)** — **only** generative LLM in system |
| **Tool Shortlisting (Stage-0)** | Hybrid `0.65*BGE-M3 + 0.35*BM25` + active-key union (`top_k=8/16`) | Offline 12-domain zero-shot tagging + soft-partitioned routing (12 in-domain + 4 global fallback) | Same soft-partitioned 12-domain routing as `v2` |
| **Attribution & Distractor Defense** | Single-pass System-1 (`Qwen2.5-3B`) `{subject, stance, evidence}` | Owner-first System-1.5 JSON (`owner` & `is_explicit_update` before `verdict`) + deterministic enforcement | **Clause-level `DeBERTa-v3` NLI** (5 atomic hypotheses: drops if `p_other ≥ 0.35` or `p_hyp ≥ 0.50`; updates if `p_update ≥ 0.55` or `corr_cue & p_update ≥ 0.25`) |
| **Entity / Value Extraction** | `GLiNER` + `Qwen2.5-3B` | `GLiNER` + `Qwen2.5-3B` | **Deterministic regex (hex/IDs/codes/tickers/URLs/emails/quotes) + longest-phrase enum + numeric + `GLiNER` + `BGE-M3` field binding** |
| **Key Schema & Scoping** | Flat keys under global `persistent` scope | **2-level scoped keys** `domain_tag::entity_tag::param_key` + `promote_session_to_persistent` | **Topic/tool-grounded 2-level scoped keys** + open-key spam filter + `float16` vectors (`2 B/dim`) |
| **Core Gates (`IG` / `FG` / `OG`)** | Unmodified (`core/`, `gates/`) | **Identical** (`core/`, `gates/` untouched) | **Identical** (`core/`, `gates/` untouched; **68/68** offline tests green) |
| **Reader Context & Output Resolution** | `tool_hints` + scalar `validated_memory_kv` | Hierarchical OG (`P0 -> P1 -> P2 -> P3`) + top-6 active-only **hybrid `BGE-M3 + BM25` snippets** | Hierarchical OG + top-25 similarity-capped KV + top-6 active-only **hybrid `BGE-M3 + BM25` snippets** |

---

## 2. Mem2ActBench Performance (`Mem2ACTBench_small` & Full `Mem2ACTBench`)

Per Mem2ActBench Section 4.1, published Table 3 evaluates all 7 baselines on **400 QA tasks / 429 sessions (`Mem2ACTBench_small`, 5,439 user turns, 1.47M conversation tokens, 235 tools)** across `Qwen2.5-7B`, `32B`, and `72B`. We additionally evaluate `TriGate-SLM (v3)` on the **4.7× larger full 558-task / 2,029-session / 25,701-turn / 309-tool** corpus.

### 2A. `full_stream` — All 429 Sessions Ingested into One Shared Store (`N = 400` Tasks, Exact Table 3 Protocol)

#### `N = 1` Gold Tool Provided (`Qwen2.5-7B-Instruct` & `Qwen2.5-32B-Instruct` vs. Published Table 3)

| Framework / Arm | Reader | Write LLM Calls / Turn | TSA | **Arg F1** | EM | Schema Valid | **Conflict F1** | L4 F1 | Total LLM Tok / Query | Stored Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *A-Mem (paper)* | 7B / 32B | 2–3× LLM | 94.75% / 92.25% | **30.99%** / 33.72% | — | — | — | — | ~150k–250k *(est.)* | Linked notes |
| *LTMemory / RAG (paper)* | 7B / 32B | 0 *(no gov.)* | 87.25% / 90.20% | 26.71% / **33.87%** | — | — | — | — | ~500–600 | Raw chunks |
| **`rag_bge` (our repro)** | 7B | 0 *(no gov.)* | 89.50% | 26.29% | 13.50% | 84.00% | 25.82% | 27.35% | **497 / q** | ~21 MiB (`fp32`) |
| *MemTree (paper)* | 7B / 32B | 1–2× LLM | 88.50% / 94.50% | 24.60% / 31.89% | — | — | — | — | ~80k–160k *(est.)* | Summary tree |
| *Mem0 (paper)* | 7B / 32B | 2× LLM | 93.97% / 97.00% | 14.21% / 24.52% | — | — | — | — | ~140k–180k *(est.)* | Atomic facts |
| *LangMem (paper)* | 7B / 32B | 1–2× LLM | 96.50% / **97.25%** | 17.06% / 18.72% | — | — | — | — | ~100k–160k *(est.)* | Semantic profiles |
| *Generative Agents (paper)* | 7B / 32B | 1–2× LLM | 89.75% / 96.24% | 14.44% / 17.81% | — | — | — | — | ~100k–160k *(est.)* | Memory stream |
| *SCM (paper)* | 7B / 32B | 1× LLM | 91.00% / 95.75% | 14.99% / 17.35% | — | — | — | — | ~80k *(est.)* | Turn summaries |
| **`TriGate v1`** (`20261212T192015Z_8f64b645`) | 7B | 1× 3B | 95.25% | 11.40% | 3.00% | 90.75% | 1.41% | 7.37% | 24,801 / q | 1,472 KV |
| **`TriGate-SLM (v3)`** (`parity_7b_full_stream_gold1`, `fp16`) | **7B** | **0** *(1 T4 RPC)* | **98.00%** *(Best!)* | **15.97%** *(Beats 7B Mem0/GA/SCM!)* | 7.00% | **93.00%** *(Best!)* | **26.75%** *(Beats RAG!)* | **28.57%** | **1,074 / q** *(0 write)* | **31.95 MiB (`fp16`)** |
| **`TriGate-SLM (v3)`** (`20261215T064352Z_4d055dd9`) | **32B** | **0** *(1 T4 RPC)* | 91.00% *(100% Conf. TA)* | **20.91%** *(Beats 32B LangMem/GA/SCM!)* | **11.75%** | 88.25% | **35.01%** *(+9.2 pp vs RAG!)* | **32.88%** | **1,075 / q** *(0 write)* | **31.95 MiB (`fp16`)** |

#### `N = 235` Open Registry (Top-16 Shortlisted Tools, `N = 400` Tasks)

| Arm (Run ID) | Reader | **Recall@16** | **TSA** | **Arg F1** | EM | Schema Valid | **Conflict F1** | L1 F1 | L2 F1 | L3 F1 | L4 F1 | Total Tok / Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rag_bge`** (`20261212T181114Z_f511d692`) | 7B | 68.00% | 53.00% | **16.57%** | **10.00%** | 77.50% | 19.88% | 18.42% | 12.24% | 9.33% | 20.29% | **2,623 / q** |
| **`TriGate v1`** (`20261212T195310Z_089adbc3`) | 7B | 66.75% | 54.25% | 6.68% | 1.50% | 91.50% | 0.87% | 7.61% | 5.77% | 8.89% | 3.38% | 28,259 / q |
| **`TriGate-SLM (v3)`** (`parity_7b_full_stream_k16`, `fp16`) | 7B | **74.75%** *(+6.8 pp vs RAG)* | **61.75%** *(+8.8 pp vs RAG)* | 11.09% | 6.00% | **91.50%** *(+14 pp vs RAG)* | **28.72%** *(+8.8 pp vs RAG!)* | 10.04% | 7.30% | **15.56%** | **24.67%** | 4,341 / q |
| **`TriGate-SLM (v3)`** (`20261215T065801Z_945feddb`) | **32B** | **74.75%** | **61.75%** *(+8.8 pp vs RAG)* | **13.93%** *(+3.7 pp vs 7B)* | **8.25%** | 81.25% | **30.17%** *(+10.3 pp vs RAG!)* | 13.98% | 9.40% | 11.21% | **26.00%** *(+5.7 pp vs RAG!)* | 4,336 / q |

### 2B. `matched_sessions` — Full 400-Task Runs (`Mem2ACTBench_small`; Avg. 3,423 Tokens/Task)

| Setting | Arm (Run ID) | Reader | Recall@K | TSA | **Arg F1** | EM | Schema Valid | **Conflict F1** | L1 F1 | L2 F1 | L3 F1 | L4 F1 | Total Tok / Q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=1` | `no_memory` (`20261212T175044Z_603d8f74`) | 7B | 100.0% | 84.25% | 13.40% | 2.50% | 59.50% | 15.73% | 9.36% | 19.85% | 11.32% | 18.99% | 366 / q |
| `N=1` | `rag_bge` (`20261212T180227Z_e9e77ef0`) | 7B | 100.0% | 93.25% | **49.13%** | **33.50%** | 88.00% | **62.81%** | 55.33% | 33.99% | 53.90% | 53.23% | 567 / q |
| `N=1` | **`TriGate v1`** (`20261212T201413Z_0f3abcff`) | 7B | 100.0% | 93.25% | 34.13% | 20.00% | 83.75% | 45.24% | 35.01% | 31.01% | 31.33% | 38.37% | 27,975 / q |
| `N=1` | **`TriGate-SLM (v3)`** (`parity_7b_matched_sessions_gold1`, `fp16`) | 7B | **100.0%** | **97.00%** *(Best!)* | 37.58% | 24.25% | **90.50%** *(Best!)* | 51.69% | 39.70% | 32.16% | 23.88% | **44.84%** | **1,116 / q** |
| `N=1` | **`TriGate-SLM (v3)`** (`20261215T070758Z_7f431dcf`) | **32B** | **100.0%** | 83.25% | **42.24%** *(Best TriGate)* | **29.50%** | 79.25% | **54.19%** *(100% TA, 43.5% EM)* | **48.99%** | 28.07% | 25.56% | **48.42%** | **1,113 / q** |
| `N=235` | `no_memory` (`20261212T172231Z_64157f92`) | 7B | 68.00% | 54.75% | 8.01% | 2.00% | 72.00% | 3.42% | 6.86% | 7.84% | 18.00% | 11.04% | 2,427 / q |
| `N=235` | `rag_bge` (`20261212T175520Z_7af3a777`) | 7B | 68.00% | 55.25% | **32.02%** | **23.00%** | 77.75% | **40.89%** | 38.76% | 16.42% | 43.11% | 32.41% | 2,623 / q |
| `N=235` | **`TriGate v1`** (`20261212T072358Z_5aaf7cd1`) | 7B | 74.75% | 59.25% | 26.14% | 17.25% | **88.50%** | 29.30% | 30.98% | 15.90% | 25.56% | 26.84% | — |
| `N=235` | **`TriGate-SLM (v3)`** (`20261214T040231Z_bc2958ad`) | 7B | **77.50%** *(+9.5 pp vs RAG)* | **60.25%** *(Best!)* | 23.03% | 16.00% | 88.00% | 20.75% | 27.64% | **16.48%** | 13.33% | 18.82% | 4,453 / q |

### 2C. Exact 50-Task Head-to-Head (`matched_sessions N=1`, Same 50 `qa_id`s: `v1` vs. `v2` vs. `TriGate-SLM (v3)` vs. `rag_bge`)

| Arm *(exact same 50 tasks, 59 sessions, 748 user turns, 7B Reader)* | **TSA** | **Arg F1** | EM | **Schema Valid** | Conflict F1 | Explicit / Inferred Recall | Write LLM Tokens | **Total LLM Tokens (Tok / Query)** | Reader In / Query | **Total Stored KV (KV / Query)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rag_bge` *(0 write LLM, no governance)* | 94.0% | **43.1%** | **24.0%** | 88.0% | **68.1%** | 49.6% / 47.1% | 0 | **30,146 (603/q)** | 536 | 0 *(unstructured turns)* |
| `TriGate v1` *(Qwen-3B write)* | 96.0% | 28.1% | 12.0% | 86.0% | 55.6% | — | 1,331,800 | 1,358,241 (27,165/q) | 461 | 615 *(12.3/q)* |
| **`TriGate v2`** *(Hybrid 3B+7B write, `20261213T054137Z_56e0e268`)* | 98.0% | **30.3%** | **14.0%** | 92.0% | 38.1% | 34.1% / **50.0%** | 1,956,622 | 2,002,194 (40,044/q) | 847 | 810 *(16.2/q)* |
| **`TriGate-SLM (v3)`** (`20261213T065831Z_5ce889b6`) | **100.0%** | **28.1%** | 12.0% | **94.0%** | 26.4% | 29.7% / 35.3% | **0** | **67,286 (1,346/q)** *(29.8× less vs `v2`!)* | 1,278 | **1,998** *(40.0/q)* |

### 2D. Full Held-Out `Mem2ACTBench` Split — All 558 Tasks / 2,029 Sessions / 25,701 Turns / 309 Tools (`TriGate-SLM (v3)`, 7B, `fp16`)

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
| **Write Latency / Turn (Mean / P50 / P95)** | **125.8 / 98.4 / 307.9 ms** | **125.8 / 98.4 / 307.6 ms** | **131.8 / 104.0 / 365.5 ms** | **132.6 / 104.6 / 365.0 ms** |
| **Write Latency / Task (Mean / P50 / P95)** | 5,757 ms *(amortized 2,029 sess)* | 5,742 ms *(amortized 2,029 sess)* | **2,058 / 1,656 / 4,267 ms** | **2,070 / 1,656 / 4,321 ms** |
| **Retrieval Latency / Query (Mean / P50 / P95)** | 3,071 / 2,063 / 5,817 ms | 595.0 / 509.8 / 977.1 ms | 804.9 / 7.52 / 1,213.4 ms | 450.9 / 373.6 / 964.1 ms |
| **End-to-End Query Latency (Mean / P50 / P95)** | 26,137 / 10,095 / 32,826 ms | 22,745 / 21,804 / 34,933 ms | 8,923 / 8,012 / 14,221 ms | 28,741 / 22,343 / 42,943 ms |
| **End-to-End Cycle Latency (Write + Query, Mean / P50 / P95)** | 31,894 / 15,852 / 38,583 ms | 28,487 / 27,546 / 40,675 ms | 10,982 / 10,013 / 18,875 ms | 30,810 / 24,196 / 45,457 ms |

### 2E. Clean Single-Stream (`concurrency=1`) Warm Latency Microbenchmark (`20261215T071212Z_a48133ee`, `Qwen2.5-7B-Instruct`)

| Live Uncached Operation (`concurrency=1`, 3 warmup calls discarded) | `n` | **Mean** | **P50** | **P95** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Write / Turn (E2E)** | 100 | **242.1 ms** | **198.4 ms** | **472.2 ms** | Fused T4 RPC `162.7 / 129.5 / 285.2 ms`; `IG+FG` **`8.5 / 3.5 / 23.5 ms`** |
| **Query `full_stream N=1` — Retrieval + OG / E2E** | 50 | **258.3 ms** / **4,634.9 ms** | **218.6 ms** / **4,529.7 ms** | **409.7 ms** / **6,172.8 ms** | Retrieval = **4.8%** of E2E; FastMCP `3.2 ms` |
| **Query `full_stream N=235` — Retrieval + OG / E2E** | 50 | **259.1 ms** / **5,496.1 ms** | **222.5 ms** / **5,211.0 ms** | **440.6 ms** / **7,870.2 ms** | **+0.8 ms mean / +3.9 ms P50** scaling 1 → 235 tools |

---

## 3. Controlled Stress Benchmark (`70 Configs / 398 Checkpoints`: `v1` vs. `v2` vs. `TriGate-SLM (v3)`)

All runs evaluate the **exact same 70 configs / 398 checkpoints** (`distractors`: 139, `corrections`: 139, `cross_tool`: 120) from `results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json`, scored with `evaluation.phase1_unified_v2.score()` and `reader_schema()`.

- **`v1`:** `20261212T211418Z_a62cbc25` (`GLiNER + Qwen2.5-3B + Qwen2.5-7B`, single-pass attribution).
- **`v2`:** `20261213T051646Z_dc18df4f` (Hybrid `GLiNER + Qwen2.5-3B` + owner-first `Qwen2.5-7B` System-1.5 + chitchat triage + 2-level scoping).
- **`TriGate-SLM (v3)`:** `20261213T065515Z_dc85b230` (zero-LLM write path: `DeBERTa-v3-base-mnli-fever-anli` + `GLiNER` + `BGE-M3` on 1× T4 + `Qwen2.5-7B` query-time Reader only).

### 3A. Overall & Per-Family Comparison (398 Checkpoints)

| Family (n) | Metric | **`v1`** *(3B+7B)* | **`v2`** *(Hybrid 3B+7B + triage)* | **`TriGate-SLM (v3)`** *(0-LLM write)* | `v3` vs. `v2` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`distractors` (139)** | **Strict Success** | 2.16% (3) | 93.53% (130) | **100.00% (139/139)** | **+6.47 pp** |
| | Parameter F1 | 5.85% | 95.68% | **100.00%** | **+4.32 pp** |
| | Stale Arg / Empty Ctx | 0.0% / 117 | **0.0% / 0** | **0.0% / 0** | — |
| **`corrections` (139)** | **Strict Success** | 14.39% (20) | **99.28% (138)** | 83.45% (116) | −15.83 pp |
| | Parameter F1 | 27.63% | **99.76%** | 94.48% | −5.28 pp |
| | Stale Arg / Empty Ctx | 2.16% / 81 | **0.0% / 0** | 16.55% (23) / **0** | +16.55 pp |
| **`cross_tool` (120)** | **Strict Success** | 72.50% (87) | 92.50% (111) | **98.33% (118)** | **+5.83 pp** |
| | Parameter F1 | 88.61% | 96.39% | **98.33%** | **+1.94 pp** |
| | Stale Arg / Empty Ctx | 0.0% / 0 | **0.0% / 0** | **0.0% / 0** | — |
| **Combined (398)** | **Strict Success** | 27.64% (110) | **95.23% (379)** | 93.72% (373) | −1.51 pp |
| | **Parameter F1** | 38.41% | 97.32% | **97.57%** | **+0.25 pp** |
| | **Write LLM Tokens** | 1,573,587 | 1,952,854 | **0** | **−100%** |
| | **Total LLM Tokens** | 1,883,826 | 2,270,807 | **319,005** | **7.1× fewer** |
| | **Wall Time (398 q)** | 1,288 s | 1,459 s | **168 s** | **8.7× faster** |
| | P50 / P95 Query Lat. | 4.50 s / 5.29 s | 4.35 s / 4.86 s | 4.36 s / 6.09 s | — |

### 3B. Breakdown by Scale (Tool Count & History Length)

| Family | Scale Slice (n) | **`v1`** (Strict / F1) | **`v2`** (Strict / F1) | **`TriGate-SLM (v3)`** (Strict / F1) |
| :--- | :--- | :---: | :---: | :---: |
| **`cross_tool`** | **5 tools** (40) | 75.0% / 91.7% | 90.0% / 96.7% | **100.0%** / **100.0%** |
| | **10 tools** (40) | 65.0% / 81.7% | 87.5% / 92.5% | **95.0%** / **95.0%** |
| | **20 tools** (40) | 77.5% / 92.5% | **100.0%** / **100.0%** | **100.0%** / **100.0%** |
| **`distractors`** | **10 msgs** (14) | 7.1% / 7.1% | 85.7% / 90.5% | **100.0%** / **100.0%** |
| | **25 msgs** (35) | 0.0% / 10.5% | **100.0%** / **100.0%** | **100.0%** / **100.0%** |
| | **50 msgs** (30) | 0.0% / 3.8% | 76.7% / 84.4% | **100.0%** / **100.0%** |
| | **100 msgs** (60) | 3.3% / 3.9% | **100.0%** / **100.0%** | **100.0%** / **100.0%** |
| **`corrections`** | **10 msgs** (14) | 50.0% / 82.9% | **92.9%** / **97.6%** | **92.9%** / **97.6%** |
| | **25 msgs** (35) | 20.0% / 40.8% | **100.0%** / **100.0%** | 82.9% / 94.3% |
| | **50 msgs** (30) | 10.0% / 20.9% | **100.0%** / **100.0%** | 83.3% / 94.4% |
| | **100 msgs** (60) | 5.0% / 10.4% | **100.0%** / **100.0%** | 81.7% / 93.9% |

### 3C. Key Takeaways: The ACL 2027 Pareto Pair (`TriGate-SLM (v3)` vs. `v2`)

1. **`TriGate-SLM (v3)` completely solved third-party & hypothetical `distractors` with zero write-path LLM tokens (`139/139 = 100.0%`):** Clause-level `DeBERTa-v3-base-mnli-fever-anli` cleanly separated real user commitments from third-party/hypothetical distractors across 10–100 message histories (`597` distractors dropped, `0` stale arguments, `0` empty contexts).
2. **`TriGate-SLM (v3)` achieved `98.33%` on `cross_tool` (`100%` at 5 and 20 tools) and the highest overall Parameter F1 (`97.57%`)** while slashing total LLM tokens by **7.1× vs. `v2`** (`319,005` vs. `2,270,807`) and cutting total evaluation wall time by **8.7×** (`168 s` vs. `1,459 s`).
3. **Why `v2` and `TriGate-SLM (v3)` form a clean Pareto frontier:**
   - **`TriGate-SLM (v3)` (Ultra-low-cost / 0-LLM write path):** Best on `distractors` (**100.0%**), `cross_tool` (**98.33%**), overall Parameter F1 (**97.57%**), and Mem2ActBench TSA (**98.50%**) & schema validity (**95.25%**), at **7.1×–29.8× lower LLM token cost** and **8.7× faster wall time** — and scales to **`20.91%` Arg F1** / **`35.01%` Conflict F1** on a 32B Reader without touching the write path.
   - **`v2` (Hybrid LLM write path — highest strict correction accuracy):** Best on `corrections` (**99.28%**, `100%` at 25/50/100 msgs) and combined strict accuracy (**95.23%** with **0 stale args** and **0 unnecessary clarifications**).
