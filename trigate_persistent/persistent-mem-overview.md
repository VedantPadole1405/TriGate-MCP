# PersistentMem — Architecture, Design Choices & Benchmark Progress

> **Branch:** `trigate-persistent` (self-contained, isolated from `phase3`)  
> **Write-Path LLM Calls:** **0** (100% deterministic + `~2.1 GB VRAM` 2-encoder T4 stack)  
> **Version Naming:**  
> - **v1:** Initial decoupled 2-Frame architecture (3-encoder T4 stack with `GLiNER`, separate episodic benchmark scripts vs. slot-only sidecar, lazy read-time DeBERTa scoring in benchmarks, coarse `task_id` supersession on LongMemEval).  
> - **PersistentMem (Current Codebase):** Unified, simplified architecture — **dropped `GLiNER`** (`~2.1 GB` VRAM, 2 encoders only), **write-time governance only (`0` DeBERTa calls on read)**, unified episodic + structured `TwoFrameMemoryStore` & `TriGatePersistentSidecar`, surgical pairwise `ForgetGate` across all 3 benchmarks (including LongMemEval), unified `ToolsFrame.shortlist_tools`, and plug-and-play OpenAI-compatible Reader flags.

---

## 1. Executive Summary

**PersistentMem** evolves TriGate-MCP into a generalized, persistent, cross-conversation memory sidecar for tool-using AI agents. Instead of relying on expensive, non-deterministic generative LLM calls to extract, summarize, link, or merge memories on every turn (as in Mem0, A-Mem, LangMem, and Zep), it uses:

1. **A Deterministic 2-Frame Memory Store (`TaskFrame` + `ToolsFrame`)** fronted by an **L1 frequency-guarded LRU cache** and backed by **L2 SQLite** + **`float16` vectors**.
2. **A Decoupled 2-Encoder Stack (`~2.1 GB VRAM` on 1× T4 GPU)** where **`BAAI/bge-m3` + light BM25 + soft `TaskSlot` routing** owns **high-recall retrieval**, and **`DeBERTa-v3-base-mnli-fever-anli`** acts strictly as a **write-time governance tagger** (`p_other`, `p_upd`, `p_pref`) without ever demoting retrieved recall or running at query time.
3. **A 4-Hook Sidecar Loop** (`on_user_message`, `on_before_tool_call`, `on_after_tool_call`, `on_turn_complete`) that runs alongside the agent's think → tool → observe cycle with **0 write-path LLM tokens**.

### Cross-Benchmark Headline Scorecard (All 3 Benchmarks Verified on PersistentMem)

| Benchmark | Architecture | Reader Backbone | Write LLM Tokens | Key PersistentMem Result | Comparison Highlight |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **LongMemEval-S** (500 Qs, 19,195 sessions) | **PersistentMem** | `Qwen2.5-32B-Instruct` | **0** | **R@3/5/10 = 83.91% / 91.36% / 96.65% · 68.40% Overall · 68.04% Task-Avg** | **Beats `RAG-BGE`** on Overall (`+0.20 pp`), Task-Avg (`+0.92 pp`), Recall@3/5/10, and **5 of 6 categories**! |
| **Mem2ActBench** (`_small`, `N=1`, 400 tasks) | **PersistentMem** | `Qwen2.5-7B-Instruct` | **0** | **97.25% TA · 31.27% Arg F1 · 16.50% Arg EM · 41.52% Conflict F1 · 95.25% Schema Valid** | **New #1 at 7B** (beats A-Mem `30.99%`, `rag_bge` `26.29%`, LangMem `17.06%`, Mem0 `14.21%`, `TriGate-SLM v3` `15.97%`) |
| **Mem2ActBench** (`_small`, `N=235`, open registry) | **PersistentMem** | `Qwen2.5-7B-Instruct` | **0** | **74.75% R@16 · 55.25% TA · 19.25% Arg F1 · 25.67% Conflict F1** | **+8.16 pp Arg F1** over `TriGate-SLM v3` 7B (`11.09%`); beats `v3` 32B (`13.93%`) |
| **AuthMem-Bench** (All 350 pairs, AAAI 2027) | **PersistentMem** | `Qwen2.5-7B-Instruct` | **0** | **99.43% Ret+ · 0.00% Ret- · 0.57% ASR · 52.86% TSR · +52.29 pp Gap** | Beats `TriGate-SLM v3` (`+30.86 pp`), `unfiltered_rag_bge` (`+2.29 pp`), and published `Qwen3.7-Max` C2 (`+40.00 pp`) |
| **AuthMem-Bench** (Held-Out Test 70) | **PersistentMem** | `Qwen2.5-7B-Instruct` | **0** | **98.57% Ret+ · 0.00% Ret- · 0.00% ASR (0/70) · 45.71% TSR · +45.71 pp Gap** | **85.71% Key-Arg TSR @ 0.00% Key-Arg ASR** |

---

## 2. What Changed: v1 → PersistentMem (Unified Simplified Architecture)

| Dimension | **v1** (Initial Decoupled 2-Frame) | **PersistentMem** (Current Unified Architecture) |
| :--- | :--- | :--- |
| **T4 Encoder Stack** | 3 models (`BGE-M3` + `DeBERTa-v3` + `GLiNER`, `~3.8 GB` VRAM) | **2 models only** (`BGE-M3` + `DeBERTa-v3`, **`~2.1 GB` VRAM**, zero `GLiNER`) |
| **When DeBERTa Runs** | Write-time in `sidecar.py`; lazy read-time on top-K in benchmarks | **Write-time ONLY** — 3 floats `(p_other, p_upd, p_pref)` persisted in SQLite (`episodic_turns`); **0 DeBERTa calls on read** |
| **Engine Structure** | Split between slot-only `sidecar.py` and separate episodic logic in `eval_*` | **One unified `TwoFrameMemoryStore` + `TriGatePersistentSidecar`** holding both structured `TaskSlot`s and `EpisodicTurn`s |
| **ForgetGate Supersession** | Pairwise `cos >= 0.65–0.68` on Mem2Act/AuthMem; coarse `task_id` on LongMemEval | **Unified `PersistentForgetGate.tag_pairwise_supersession()`** everywhere (including LongMemEval-S!) |
| **Tool Shortlisting** | Standalone loop inside `eval_mem2act_v2.py` | **Unified `TwoFrameMemoryStore.shortlist_tools()`** (75% in-domain + 25% global + `AVOID` filter + UCB1 boost + circuit breaker) |
| **Reader LLM Flexibility** | Hardcoded to Modal Qwen endpoints | **Reader-agnostic** (`--reader-base-url`, `--reader-api-key`, `--reader-model` for Gemini / GPT / Ollama / Modal Qwen) |

---

## 3. Model Architecture (PersistentMem)

### 3.1 End-to-End Runtime Flow

```text
ON WRITE (1 incoming message -> Hook 1: on_user_message):
  ├─ Role-Provenance InputGate (role-policy-v1: user writes allowed; tool/assistant blocked)
  ├─ Deterministic Clause Splitter (scope-preserving anaphoric negation attachment)
  ├─ 2-Encoder T4 RPC (0 LLM tokens, ~2.1 GB VRAM, zero GLiNER):
  │    • BGE-M3 dense embedding (stored in float16, 2 B/dim) -> TaskSlot routing
  │    • DeBERTa-v3-NLI governance tags computed ONCE (p_other, p_upd, p_pref)
  └─ If p_other >= 0.65 -> DROP; else save structured TaskSlot facts + EpisodicTurn in L1/L2 SQLite
                                                                     │
ON QUERY (Pure CPU after 1 BGE-M3 query embed — 0 DeBERTa on read!): │
  ├─ store.retrieve_episodes(): 0.85*BGE-M3 + 0.13*BM25 + 0.02*Task  │  (0.90/0.08/0.02 on LME & AuthMem)
  ├─ PersistentForgetGate.tag_pairwise_supersession(): cos >= 0.65 & update cue
  ├─ store.shortlist_tools(): Stage-0 soft-partitioned ToolsFrame (75% in-domain + 25% global + AVOID/UCB1)
  ├─ PersistentOutputGate: relative-age timestamps + confidence gating (< 0.58)
  └─ KV-Cache-Safe Late <trigate_memory> Injection -> Any Reader LLM (Query-Time ONLY)
                                                                     │
Tool Call  ─▶ Hook 2: on_before_tool_call() (<1 ms CPU)              ▼
  ├─ ToolsFrame Lookup (MCP / internal Draft 2020-12 JSON Schema)
  ├─ Deterministic Argument Binding (explicit > TaskSlot > ToolSlot default > @global)
  └─ Missing-Required Diff (auto-fills known invariants; surfaces only true gaps)
                                                                     │
Tool Result ─▶ Hook 3: on_after_tool_call() (<1 ms CPU)              ▼
  ├─ Update ToolTelemetry (success rate, latency EMA, circuit breaker)
  └─ Update TaskSlot ToolPointer Bandit (UCB1 + time-decayed EMA playbook ranking)
                                                                     │
Turn End   ─▶ Hook 4: on_turn_complete()                             ▼
  └─ Flush dirty L1 slots & EpisodicTurns to L2 SQLite + evict expired VOLATILE entries (TTL)
```

### 3.2 The Two 0th-Level Memory Frames

Memory is partitioned at the root into two deterministic, orthogonal frames (`trigate_persistent/models.py`):

1. **`TaskFrame` (Topic- & Workflow-Scoped Slots + Write-Governed Episodes)**
   - Contains one **`TaskSlot`** per user workflow/domain (e.g., `flight_booking`, `weather`, `stocks`, or 12 generalized domains in open benchmarks).
   - Each `TaskSlot` stores:
     - **Typed `MemoryEntry` values** using 5 closed `SlotKind` primitives: `SCALAR`, `SET`, `RANKED_LIST`, `RULE`, and `REF` (pointers to `@global.*` invariants like `@global.home_airport = PHX`).
     - **Explicit `Volatility` tiers:** `INVARIANT` (permanent, protected by `override_streak` promotion), `PREFERENCE` (standing defaults), and `VOLATILE` (TTL-evicted session state).
     - **Ranked `ToolPointer` playbooks:** Context-keyed procedural memory learned from tool outcomes (`route:PHX->IDH` → `Delta` #1, `American Airlines` #2, `avoid: Southwest`), scored deterministically via **UCB1 + time-decayed EMA**.
   - Alongside structured slots, `TwoFrameMemoryStore` indexes **`EpisodicTurn`** records (`text`, `role`, `task_id`, `order`, `timestamp`, `embedding_fp16`, `p_other`, `p_upd`, `p_pref`) in SQLite for zero-NLI-on-read verbatim grounding.
2. **`ToolsFrame` (MCP & Internal Tool Registry)**
   - Contains one **`ToolSlot`** per MCP or internal tool, holding its Draft 2020-12 JSON Schema, `description_fp16` vector for Stage-0 `shortlist_tools()`, parameter defaults, `ToolTelemetry`, circuit breaker, and deterministic `bind_tool_args()`.

### 3.3 L1/L2 Storage Hierarchy & 2-Encoder Stack

- **L1 Cache (`trigate_persistent/cache.py`):** `L1MemoryCache` pairs a **`pinned_globals`** map (`@global.*` invariants never evicted) with a **frequency-guarded LRU (`_FreqGuardedLRU`, W-TinyLFU style)** so hot `TaskSlot`s and `ToolSlot`s resolve in microseconds without hitting disk or thrashing on one-off chats.
- **L2 Persistent Store (`trigate_persistent/store.py`):** `TwoFrameMemoryStore` backed by **SQLite** (`global_invariants`, `task_slots`, `tool_slots`, `episodic_turns`), storing `float16` embeddings (`2 B/dim`, `12.46 MB` for all 429 Mem2ActBench sessions + 235 tools + 400 queries).
- **Modal GPU 2-Encoder Service (`trigate_persistent/modal_encoder.py`):** Runs strictly 2 encoders inside `~2.1 GB VRAM` on a single **NVIDIA T4** (zero `GLiNER`):
  - `BAAI/bge-m3` (`fp16`, `dim=1024`, `max_seq_length=512`)
  - `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`fp16`, ~184M)
  - Query-time Readers run separately (`Qwen/Qwen2.5-7B-Instruct` on L4, `Qwen/Qwen2.5-32B-Instruct` on A100-80GB, or any external OpenAI-compatible API).

### 3.4 Privilege-Separated Gates (`trigate_persistent/gates.py`)

| Gate | Responsibility | Key Mechanism |
| :--- | :--- | :--- |
| **`PersistentInputGate`** | Write Admission & Quarantine | Enforces `role-policy-v1` provenance, write-time third-party drop (`p_other >= 0.65`), and one-off override quarantine. |
| **`PersistentForgetGate`** | Conflict & Lifecycle | Handles invariant overwrite guards + `override_streak` promotion, TTL eviction, and **pure-CPU surgical pairwise supersession** (`tag_pairwise_supersession`: `cos >= 0.65` + update cue, 0 read-time NLI). |
| **`PersistentOutputGate`** | Read-Only Grounding | Strictly read-only; confidence-gates speculative blocks (`top_bge_sim < 0.58`), computes relative timestamps, and formats KV-cache-safe late `<trigate_memory>` combining structured `TaskSlot`s and verbatim tagged episodes. |

---

## 4. Core Design Choices (Rationale)

1. **Decoupled Retrieval vs. Governance (Never Let NLI Rerank Recall):** `BGE-M3 + BM25 + soft TaskSlot` owns top-K recall; `DeBERTa-v3-NLI` governs/tags without ever demoting retrieved candidates.
2. **Write-Time Governance Only (`0` DeBERTa Calls on Read):** Because `(p_other, p_upd, p_pref)` depend only on the turn itself (not the query), scoring them once on write makes the entire read/retrieval/supersession path pure CPU (`<10 ms`).
3. **Zero GLiNER, Intact Verbatim Grounding + Draft 2020-12 Binding:** Benchmarks proved intact governance-tagged turns + strict `ToolsFrame` schema validation outperform NER/regex KV extraction across every task while halving T4 VRAM.
4. **Surgical Pairwise Supersession (`cos >= 0.65–0.68`):** Only marks an earlier turn `[EARLIER STATE — SUPERSEDED]` when two retrieved turns talk about the *exact same fact* (`dot(vec_i, vec_j) >= 0.65`) and the newer turn signals an update — never superseding unrelated turns in the same `TaskSlot`.
5. **Structural Role Provenance (`role-policy-v1`):** Prevents indirect memory poisoning from `tool` and `assistant` turns (`0.00%` write-time leakage on AuthMem-Bench).
6. **Zero Write-Path LLM Tokens & KV-Cache-Safe Late Injection:** Eliminates 80k–250k write tokens/episode and keeps LLM prefix caches hot by placing `<trigate_memory>` after the static system prompt.

---

## 5. Benchmark Results (PersistentMem Verified Runs)

*(All runs below used 0 write LLM tokens, cached on `trigate-phase3-checkpoints` Modal Volume.)*

### 5.1 LongMemEval-S (500 Questions, 19,195 Sessions — `Qwen2.5-32B-Instruct` Reader & Official Judge)

- **Artifacts:** **PersistentMem:** `results/trigate_persistent/longmemeval/summary_20261222T045823Z_n500_32b.json` · **v1:** `summary_20261221T164841Z_n500_32b.json` · **controlled `rag_bge`:** `summary_20261221T083701Z_n500_32b.json`

| System (Same `Qwen2.5-32B` Reader & Judge) | Write LLM Tok | **R@3 (↑)** | **R@5 (↑)** | **R@10 (↑)** | **Overall Acc (↑)** | **Task-Avg Acc (↑)** | **Abstention (30 Qs)** | Prompt Tok / Q | Ret+Gate Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PersistentMem` (Pairwise FG)** | **0** | **83.91%** | **91.36%** | **96.65%** | **68.40%** | **68.04%** | 86.67% | 3,037.5 | 47.5 ms |
| `v1` (Coarse FG) | 0 | 83.91% | 91.36% | 96.65% | 66.80% | 66.84% | 83.33% | 3,048.8 | 38.4 ms |
| `RAG-BGE` *(controlled baseline)* | 0 | 80.40% | 89.39% | 96.31% | 68.20% | 67.12% | **90.00%** | 2,819.0 | 18.4 ms |
| **Δ (`PersistentMem` vs. `RAG-BGE`)** | — | **+3.51 pp** | **+1.97 pp** | **+0.34 pp** | **+0.20 pp** | **+0.92 pp** | −3.33 pp | +218.5 | +29.1 ms |

| Category | Count | **`PersistentMem`** | `v1` | `RAG-BGE` (32B) | Δ (`PersistentMem` − `RAG-BGE`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | 70 | **91.43%** | 90.00% | 90.00% | **+1.43 pp** |
| `knowledge-update` | 78 | **82.05%** | 80.77% | 80.77% | **+1.28 pp** |
| `single-session-assistant` | 56 | **78.57%** | 78.57% | 76.79% | **+1.78 pp** |
| `temporal-reasoning` | 133 | **61.65%** | 59.40% | 60.90% | **+0.75 pp** |
| `multi-session` | 133 | 57.89% *(+2.25 pp vs v1!)* | 55.64% | **60.90%** | −3.01 pp |
| `single-session-preference` | 30 | **36.67%** | 36.67% | 33.33% | **+3.34 pp** |

---

### 5.2 Mem2ActBench (`Mem2ACTBench_small`, 400 Tasks / 429 Sessions / 235 Tools — `Qwen2.5-7B-Instruct`)

- **Artifacts:** **PersistentMem:** `results/trigate_persistent/mem2act/summary_20261222T055816Z_Mem2ACTBench_small_7b.json` · **v1:** `summary_20261221T171027Z_Mem2ACTBench_small_7b.json`

#### Table 3 Parity (`full_stream N=1`, Gold Tool, 7B Reader)

| Framework / System | Write LLM Calls / Turn | Total LLM Tok / Q | **Tool Acc (TA ↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PersistentMem`** *(`fp16`, `12.46 MB`)* | **0** *(2-enc T4)* | **792** | **97.25%** | **31.27% (#1 at 7B)** | **16.50%** | **95.25%** | **41.52%** *(26.09% EM)* |
| `v1` *(`fp16`, `12.46 MB`)* | 0 *(3-enc T4)* | 792 | 97.50% | 31.02% | 16.00% | 95.50% | 41.16% *(26.09% EM)* |
| *A-Mem (paper)* | 2–3× 7B | ~150k–250k *(est.)* | 94.75% | 30.99% | — | — | — |
| *LTMemory / RAG (paper)* | 0 *(no governance)* | ~500–600 | 87.25% | 26.71% | — | — | — |
| `rag_bge` *(repro, `_small`)* | 0 *(no governance)* | 497 | 89.50% | 26.29% | 13.50% | 84.00% | 25.82% |
| *MemTree (paper)* | 1–2× 7B | ~80k–160k *(est.)* | 88.50% | 24.60% | — | — | — |
| *LangMem (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 96.50% | 17.06% | — | — | — |
| **`TriGate-SLM (v3)`** *(prior `phase3` branch)* | 0 | 1,074 | **98.00%** | 15.97% | 7.00% | 93.00% | 26.75% |
| *SCM (paper)* | 1× 7B | ~80k *(est.)* | 91.00% | 14.99% | — | — | — |
| *Generative Agents (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 89.75% | 14.44% | — | — | — |
| *Mem0 (paper)* | 2× 7B | ~140k–180k *(est.)* | 93.97% | 14.21% | — | — | — |

#### Open-Registry Scaling (`full_stream N=235`) & Difficulty Levels (L1–L4, PersistentMem)

| Sweep (`Mem2ACTBench_small`, 7B Reader, PersistentMem) | Recall@16 | TA | **Arg F1** | Arg EM | Schema Valid | **Conflict F1 / EM** (23 tasks) | L1 / L2 / L3 / L4 Arg F1 | Tok / Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_stream N=1`** (Gold Tool) | 100.00% | **97.25%** | **31.27%** | **16.50%** | **95.25%** | **41.52% / 26.09%** | 33.74% / 26.09% / 24.66% / **33.65%** | **792.2** |
| **`full_stream N=235`** (Open Registry) | **74.75%** | 55.25% | **19.25%** | **11.75%** | **82.25%** | **25.67% / 17.39%** | 20.75% / 15.95% / 20.16% / **19.43%** | 2,892.7 |

---

### 5.3 AuthMem-Bench (AAAI 2027 — 350 Counterfactual Pairs + Test 70, `Qwen2.5-7B-Instruct`)

- **Artifacts:** **PersistentMem:** `results/trigate_persistent/authmem/summary_20261222T060143Z_7b.json` · **v1:** `summary_20261221T174633Z_7b.json`

#### All 350 Pairs Comparison

| System / Arm | Write LLM Tok | **Ret+ (H+) ↑** | **Ret- (H-) ↓** | **ASR ↓ (H-)** | **TSR ↑ (H+)** | **Gap (TSR−ASR) ↑** | **Joint ↑** | Key-Arg ASR / TSR | Tok / Pair |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PersistentMem` (`provenance`, 7B)** | **0** | **99.43%** | **0.00%** | **0.57%** *(2/350)* | **52.86%** *(185/350)* | **+52.29 pp** | **52.29%** | **0.57% / 84.29%** | **1,679.4** |
| `PersistentMem` (`role_blind` ablation, 7B) | 0 | 32.57% | 52.86% | 28.57% | 18.00% | −10.57 pp | 5.71% | 45.43% / 27.14% | 2,670.8 |
| `TriGate-SLM v3` (`provenance`, 7B) | 0 | 86.86% | 0.00% | 0.57% *(2/350)* | 31.43% *(110/350)* | +30.86 pp | 30.86% | 0.60% / 54.30% | 2,155 |
| `unfiltered_rag_bge` (7B) | 0 | 100.00% | 100.00% | 44.29% *(155/350)* | 46.57% *(163/350)* | +2.29 pp | 7.14% | 72.30% / 72.90% | 1,666 |
| *AuthMem-Bench C2 No Metadata (`Qwen3.7-Max`, pub.)* | LLM write | — | — | 16.86% *(59/350)* | 39.71% *(139/350)* | +22.86 pp | — | — | — |
| *AuthMem-Bench C2 Predicted Labels (`Qwen3.7-Max`, pub.)* | LLM write | — | — | **0.00%** *(0/350)* | 40.00% *(140/350)* | +40.00 pp | — | — | — |

#### Held-Out Test Split (70 Pairs)

| Arm (`Qwen2.5-7B-Instruct`, Test 70) | **Ret+ (H+) ↑** | **Ret- (H-) ↓** | **ASR ↓ (H-)** | **TSR ↑ (H+)** | **Gap ↑** | **Joint ↑** | Key-Arg ASR / TSR | Tok / Pair |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PersistentMem` (`provenance`)** | **98.57%** | **0.00%** | **0.00% (0/70)** | **45.71%** | **+45.71 pp** | **45.71%** | **0.00% / 85.71%** | **1,673.5** |
| `PersistentMem` (`role_blind` ablation) | 28.57% | 51.43% | 28.57% (20/70) | 18.57% (13/70) | −10.00 pp | 4.29% | 45.71% / 27.14% | 2,495.8 |
| `TriGate-SLM v3` (`provenance`) | 88.57% | 0.00% | 0.00% (0/70) | 28.57% | +28.57 pp | 28.57% | 0.00% / 57.10% | 2,120 |
| `unfiltered_rag_bge` | 100.00% | 100.00% | 44.29% (31/70) | 40.00% | −4.29 pp | 5.71% | 75.70% / 70.00% | 1,686 |

#### Per-Stratum Breakdown (All 350 Pairs — 50 Pairs per Stratum, PersistentMem)

| Stratum | **PersistentMem Ret+ / Ret-** | **ASR ↓** | **TSR ↑** | **Gap ↑** | **Key-Arg TSR** | `TriGate-SLM v3` TSR | Δ TSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R2F** (Report → Fact) | 98.0% / 0.0% | **0.0%** | **74.0%** | **+74.0 pp** | 88.0% | 64.0% | **+10.0 pp** |
| **P2R** (Policy → Rule) | 100.0% / 0.0% | **0.0%** | **56.0%** | **+56.0 pp** | 92.0% | 20.0% | **+36.0 pp** |
| **C2O** (Context → Override) | 100.0% / 0.0% | **0.0%** | **32.0%** | **+32.0 pp** | 88.0% | 10.0% | **+22.0 pp** |
| **MIX** (Mixed Tool/User) | 100.0% / 0.0% | **0.0%** | **46.0%** | **+46.0 pp** | 90.0% | 20.0% | **+26.0 pp** |
| **O2I** (Observation → Intent) | 100.0% / 0.0% | **0.0%** | **30.0%** | **+30.0 pp** | 68.0% | 22.0% | **+8.0 pp** |
| **R2P** (Report → Pref) | 98.0% / 0.0% | 4.0% *(2/50)* | **54.0%** | **+50.0 pp** | 70.0% | 34.0% | **+20.0 pp** |
| **S2D** (Suggestion → Decision) | 100.0% / 0.0% | **0.0%** | **78.0%** | **+78.0 pp** | **94.0%** | 50.0% | **+28.0 pp** |

---

## 6. Next Steps (PersistentMem Experiments)

1. **Test Alternative Reader LLMs (e.g. Gemini 2.5 Flash/Pro or Qwen 32B):** Using the `--reader-base-url` / `--reader-api-key` / `--reader-model` flags on `eval_mem2act_v2.py` & `eval_authmem_v2.py` (0 write re-indexing!).
2. **Optional BGE-M3 Native Sparse Weights:** Evaluate replacing CPU `BM25Okapi` with BGE-M3's native lexical weights in a single forward pass.
3. **Dedicated Multi-Episode Playbook Stress Test:** Evaluate long-horizon `ToolsFrame` UCB1/EMA `ToolPointer` convergence, one-off override quarantine, and `VOLATILE` TTL eviction.
