# TriGate-MCP — `TriGate-SLM (v3)` Architecture

**Tool-Conditioned, Privilege-Separated Gated Memory with a Zero-LLM Encoder-Only Write Path for MCP Agents**

> **Branch:** `phase3` (locked `TriGate-SLM (v3)` architecture for cross-phase reuse)  
> **Architecture Lineage:** `v1` (3B LLM write) → `v2` (Hybrid 3B+7B write) → **`TriGate-SLM (v3)`** (0-LLM encoder write)  
> **Detailed Reports:** [results/phase3/phase3_summary.md](results/phase3/phase3_summary.md) · [results/phase3_v3/amazing_results.md](results/phase3_v3/amazing_results.md) · [results/phase3_v3/v3_vs_v2_comparison.md](results/phase3_v3/v3_vs_v2_comparison.md)

---

## 1. Overview & Motivation

Conventional LLM agent memory systems (`Mem0`, `A-Mem`, `LangMem`, `MemTree`) outsource extraction, deduplication, and conflict resolution to **1–3 generative LLM calls per turn** — incurring heavy token bills, multi-second write latency, and zero formal JSON Schema or attribution guarantees. Conversely, raw vector RAG (`LTMemory`) uses zero write LLM tokens but collapses under third-party distractors, contradictions, and open-registry tool scaling.

**TriGate-SLM (`v3`)** demonstrates that **you do not need a generative LLM on the memory write path** to achieve attribution-safe, temporally consistent, schema-valid tool memory. It combines:
1. **Unmodified Privilege-Separated Three-Gate Core (`core/`, `gates/`, `memory/`):**
   - **Input Gate (`IG`):** Hard schema, scope, freshness, and provenance admission (`rules_only` or weighted `TriGate-W`).
   - **Forget Gate (`FG`):** Verified supersession (`Replace`/`Refresh`), mandatory conflict deactivation (`Deactivate`), and lifecycle/soft-forgetting invariants.
   - **Output Gate (`OG`):** Read-only, conflict-guarded hierarchical grounding (`P0` unscoped → `P1` exact `(domain, entity, param)` → `P2` same-domain → `P3` shared cross-domain).
2. **Zero-LLM Encoder-Only Write Path (`phase3_v3/` — `<4 GB VRAM` on 1× T4 GPU, `94–98 ms` batched / `198 ms` live uncached P50/turn):**
   - **Deterministic Clause Splitter** with anaphoric negation attachment (e.g., `"; that is their trip, not mine"`).
   - **Single Fused T4 GPU RPC (`analyze_clauses_fused`):**
     - `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (~184M) — 5 atomic NLI hypotheses rejecting third-party, media/article, hypothetical, unchanged, and casual chitchat clauses while detecting explicit updates.
     - `urchade/gliner_medium-v2.1` (~200M) — zero-shot span extraction strictly on NLI-verified self-clauses.
     - `BAAI/bge-m3` — dense embeddings for Stage-0 soft-partitioned domain tool routing (12 domains: 75% in-domain + 25% global hybrid `BGE-M3 + BM25` fallback) and schema-compatible field binding.
   - **Deterministic Regex & Enum Extractors:** Captures opaque alphanumeric IDs (`W456`, `US345678`, `tiktok12345`), Ethereum/hex hashes (`0x...`), ticker lists (`TSLA,AAPL,AMZN`), URLs, emails, quoted literals, enums, and numbers that NER misses.
   - **2-Level Topic/Object-Grounded Key Scoping (`domain_tag::entity_tag::param_key`):** Reserves `self` for user-profile attributes, anchors task facts to concrete entities or tool topics, filters generic open-key spam, and projects scoped keys through minimal 1-field JSON Schema wrappers into unmodified `IG/FG`.
   - **`float16` Stored Vectors (`2 B/dim`):** Halves embedding RAM (`31.95 MiB` for 429 sessions / `127.4 MiB` across all 2,029 sessions / `112 KiB/task`) with negligible cosine drift.
   - **Query-Time Reader Only:** `Qwen/Qwen2.5-7B-Instruct` (L4) or `Qwen/Qwen2.5-32B-Instruct` (A100-80GB) executes **only at query time**, grounded via live **FastMCP** servers (`phase3/fastmcp_server.py`) and optional **PostgreSQL** KV persistence (`memory/postgres_store.py`).

```text
User Msg ─▶ Deterministic Clause Splitter (attaches anaphoric negations)
         ─▶ 1 Fused T4 RPC (`DeBERTa-v3-NLI` -> `GLiNER` on kept clauses -> `BGE-M3` embeddings)  [0 LLM tokens]
         ─▶ Deterministic Opaque ID/Hex/Ticker/Quoted-Literal + Enum + Numeric + BGE-M3 Field Binding
         ─▶ Topic-Grounded 2-Level Scoped Keys (`domain::entity::param`) + Open-Key Spam Filter
         ─▶ Unmodified TriGate IG / FG (minimal 1-field schema projection, O(1) key-identity gating)
         ─▶ Stored Memory (`float16` vectors + active-only hybrid BGE-M3/BM25 validated snippets)
         ─▶ Query Stage-0 Soft-Partitioned Shortlister (12 in-domain + 4 global fallback)
         ─▶ Hierarchical Output Gate + Top-25 Similarity-Capped KV + Top-6 Validated Snippets
         ─▶ Reader LLM (query-time ONLY: Qwen2.5-7B or 32B) ─▶ Live FastMCP Server
```

---

## 2. Benchmark Results

### 2A. Mem2ActBench — Full Table 3 Comparison (`Qwen2.5-7B` & `Qwen2.5-32B`, `N = 1` Gold Tool, `full_stream`)

*(Per Mem2ActBench Section 4.1, published Table 3 evaluates all 7 baselines across `Qwen2.5-7B`, `32B`, and `72B` on **400 tasks / 429 sessions** — an exact match to `Mem2ACTBench_small`. We additionally stress-test `TriGate-SLM (v3)` on the **4.7× larger full 558-task / 2,029-session / 25,701-turn** corpus. Published baselines use their backbone LLM for both write-time memory management and query reasoning; `TriGate-SLM (v3)` uses **0 write LLM calls** at every Reader scale.)*

#### `Qwen2.5-7B-Instruct` Reader (Table 3 7B Column)

| Framework / Arm | Write LLM Calls / Turn | Total LLM Tok / Query | **Tool Acc (TA ↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *A-Mem (paper)* | 2–3× 7B | ~150k–250k *(est.)* | 94.75% | **30.99%** | — | — | — |
| *LTMemory / RAG (paper)* | 0 *(no governance)* | ~500–600 | 87.25% | 26.71% | — | — | — |
| `rag_bge` *(repro, `_small`)* | 0 *(no governance)* | 497 / q | 89.50% | 26.29% | 13.50% | 84.00% | 25.82% |
| *MemTree (paper)* | 1–2× 7B | ~80k–160k *(est.)* | 88.50% | 24.60% | — | — | — |
| *LangMem (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 96.50% | 17.06% | — | — | — |
| *SCM (paper)* | 1× 7B | ~80k *(est.)* | 91.00% | 14.99% | — | — | — |
| *Generative Agents (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 89.75% | 14.44% | — | — | — |
| *Mem0 (paper)* | 2× 7B | ~140k–180k *(est.)* | 93.97% | 14.21% | — | — | — |
| **`TriGate v1`** *(`_small`, 3B write)* | 1× 3B | 24,801 / q | 95.25% | 11.40% | 3.00% | 90.75% | 1.41% |
| **`TriGate-SLM (v3)`** *(`_small`, 400t / 429 sess)* | **0** *(T4 encoders)* | **1,602 / q** | **98.50%** *(Best!)* | 14.20% | 7.00% | **95.25%** *(Best!)* | **26.17%** *(Beats RAG!)* |
| **`TriGate-SLM (v3)`** *(full, 558t / 2,029 sess, `fp16`)* | **0** *(1 fused T4 RPC)* | **1,049 / q** *(~80–200× less!)* | **97.67%** *(Beats ALL 7B/32B/72B!)* | 11.77% | 4.48% | **93.01%** | 15.32% *(96.9% TA)* |

#### `Qwen2.5-32B-Instruct` Reader (Table 3 32B Column — `Mem2ACTBench_small`, 400 Tasks / 429 Sessions)

| Framework / Arm | Write LLM Calls / Turn | Total LLM Tok / Query | **Tool Acc (TA ↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *LTMemory / RAG (paper)* | 0 *(no governance)* | ~500–600 | 90.20% | **33.87%** | — | — | — |
| *A-Mem (paper)* | 2–3× 32B | ~150k–250k *(est.)* | 92.25% | 33.72% | — | — | — |
| *MemTree (paper)* | 1–2× 32B | ~80k–160k *(est.)* | 94.50% | 31.89% | — | — | — |
| *Mem0 (paper)* | 2× 32B | ~140k–180k *(est.)* | 97.00% | 24.52% | — | — | — |
| **`TriGate-SLM (v3)` (32B Reader)** *(`fp16`, `31.95 MiB`)* | **0** *(1 fused T4 RPC)* | **1,075 / q** *(~80–200× less!)* | 91.00% *(100% Conflict TA)* | **20.91%** *(+6.71 pp vs 7B; beats 3 baselines!)* | **11.75%** | 88.25% | **35.01%** *(+9.2 pp vs RAG; 26.1% EM)* |
| *LangMem (paper)* | 1–2× 32B | ~100k–160k *(est.)* | **97.25%** | 18.72% | — | — | — |
| *Generative Agents (paper)* | 1–2× 32B | ~100k–160k *(est.)* | 96.24% | 17.81% | — | — | — |
| *SCM (paper)* | 1× 32B | ~80k *(est.)* | 95.75% | 17.35% | — | — | — |

- **Backbone Scaling Payoff (7B → 32B Reader Only, Zero Write-Path Re-Run):**
  - On `full_stream N=1`: Arg F1 jumps **`14.20% → 20.91%` (+6.71 pp)**, surpassing published 32B `LangMem` (`18.72%`), `Generative Agents` (`17.81%`), and `SCM` (`17.35%`) while spending **0 write LLM tokens** (`1,075` tok/q total, `31.95 MiB` `fp16` store, `94.2 ms` P50 write/turn). Conflict F1 jumps to **`35.01%`** (`100.0%` Conflict TSA, `26.09%` Conflict EM, `32.88%` L4 F1).
  - On `full_stream N=235` (open registry): `TriGate-SLM (v3)` (32B) reaches **`74.75%` Recall@16**, **`61.75%` TSA (+8.75 pp vs. `rag_bge`)**, **`13.93%` Arg F1 (+3.70 pp vs. 7B)**, **`30.17%` Conflict F1 (+10.29 pp over `rag_bge` `19.88%`!)**, and **`26.00%` L4 F1 (+5.71 pp over RAG)**.
  - On `matched_sessions N=1`: `TriGate-SLM (v3)` (32B) jumps to **`42.24%` Arg F1**, **`29.50%` Arg EM**, **`54.19%` Conflict F1** (**`100.0%` Conflict TSA**, **`43.48%` Conflict EM**), and **`48.99%` L1 / `48.42%` L4 F1** at `1,113` tok/q (`112.0 KiB/task`).
- **Open-Registry Scaling (`N = 235` & `N = 309` tools — 60× beyond paper Table 5's `N = 5` ceiling):**
  - `Mem2ACTBench_small` (`N = 235`, `full_stream`, 7B): `TriGate-SLM (v3)` reaches **`75.00%` Recall@16**, **`62.00%` TSA** (**+9.0 pp over `rag_bge` `53.0%`**), and **`92.50%` Schema Valid** (**+15.0 pp over `rag_bge` `77.5%`**).
  - Full `Mem2ACTBench` (`N = 309`, 2,029 sessions, `full_stream`, 7B): `TriGate-SLM (v3)` holds **`71.51%` Recall@16**, **`57.71%` TSA**, **`90.86%` Schema Valid**, **`98.4 ms` P50 write/turn**, and **`127.4 MiB`** total `fp16` storage.
- **Matched-Session Retrieval (`matched_sessions N = 1`, 7B, all 558 tasks):**
  - `TriGate-SLM (v3)`: **`96.95%` TSA**, **`35.23%` Arg F1**, **`22.22%` EM**, **`91.40%` Schema Valid**, **`41.73%` Conflict F1**, **`1,106` total LLM tokens/query**, **`112.2 KiB/task`** (`fp16`), **`104.0 ms` P50 write/turn**.

### 2B. Controlled Stress Benchmark (`70 Configs / 398 Checkpoints`: `distractors`, `corrections`, `cross_tool`)

| Architecture | `distractors` (139) | `corrections` (139) | `cross_tool` (120) | **Overall Strict (398)** | **Overall F1** | Write LLM Tokens | **Total LLM Tokens** | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** *(3B write + 7B Reader)* | 2.16% (3) | 14.39% (20) | 72.50% (87) | 27.64% (110) | 38.41% | 1,573,587 | 1,883,826 | 1,288 s |
| **`v2`** *(Hybrid 3B+7B write + triage)* | 93.53% (130) | **99.28% (138)** | 92.50% (111) | **95.23% (379)** | 97.32% | 1,952,854 | 2,270,807 | 1,459 s |
| **`TriGate-SLM (v3)`** *(0-LLM write)* | **100.00% (139/139)** | 83.45% (116) | **98.33% (118)** | 93.72% (373) | **97.57%** | **0** | **319,005** *(7.1× less vs `v2`)* | **168 s** *(8.7× faster vs `v2`)* |

- **`distractors`:** **100.0%** at every history length (`10`, `25`, `50`, and `100` messages; `597` distractors blocked by `DeBERTa-v3-NLI`, `0` stale arguments).
- **`cross_tool`:** **100.0%** at 5 tools and **100.0%** at 20 tools.

### 2C. Clean Single-Stream (`concurrency=1`) Warm Latency Microbenchmark (`TriGate-SLM (v3)`)

*(Co-located Modal CPU↔GPU, `Qwen/Qwen2.5-7B-Instruct` on L4 + fused `SlmEncoderService` on 1× T4, 3 discarded warmup calls, **zero** vLLM batch-queueing or cache reuse, indexing `10,188` active `fp16` records + `4,178` active snippets; artifact: [latency_microbench_20261215T071212Z_a48133ee.json](results/phase3_v3/latency_microbench_20261215T071212Z_a48133ee.json).)*

| Operation (Live Uncached, `concurrency=1`) | Samples | **Mean** | **P50** | **P95** | Share / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Write / Turn (End-to-End)** | 100 | **242.1 ms** | **198.4 ms** | **472.2 ms** | **0 LLM tokens** (1× T4 `<4 GB VRAM`) |
| ↳ Fused Encoder RPC (`DeBERTa` + `GLiNER` + `BGE-M3`) | 100 | 162.7 ms | 129.5 ms | 285.2 ms | Single GPU round-trip |
| ↳ `InputGate` + `ForgetGate` (CPU) | 100 | **8.5 ms** | **3.5 ms** | **23.5 ms** | Deterministic O(1) key-identity gating |
| **Query `full_stream N=1` — Retrieval + OG** | 50 | **258.3 ms** | **218.6 ms** | **409.7 ms** | Only **4.8%** of E2E query time |
| **Query `full_stream N=1` — E2E** *(Ret + Reader + MCP)* | 50 | **4,634.9 ms** | **4,529.7 ms** | **6,172.8 ms** | Reader `4,373.5 ms` · FastMCP `3.2 ms` |
| **Query `full_stream N=235` — Retrieval + OG** | 50 | **259.1 ms** | **222.5 ms** | **440.6 ms** | **+0.8 ms mean / +3.9 ms P50** scaling 1 → 235 tools! |
| **Query `full_stream N=235` — E2E** *(Ret + Reader + MCP)* | 50 | **5,496.1 ms** | **5,211.0 ms** | **7,870.2 ms** | Reader `5,234.0 ms` · FastMCP `3.0 ms` |

---

## 3. Repository Structure (`phase3` Branch — Clean `TriGate-SLM (v3)` Stack)

```text
TriGate-MCP/
├── core/                         # Unmodified models, config, embeddings, TriGateEngine orchestrator
├── gates/                        # Unmodified InputGate, ForgetGate, OutputGate
├── memory/                       # MemoryStore, parameter_matcher, PostgresMemoryStore
├── phase3/                       # Shared utilities imported by v3 (FastMCP, schema utils, shortlister, metrics)
├── phase3_v3/                    # TriGate-SLM (v3) architecture (isolated zero-LLM write stack)
│   ├── slm_extractor.py          # Clause splitter, DeBERTa-NLI, regex ID/code/enum extractors, topic scoping
│   ├── modal_services_v3.py      # Modal GPU app: SlmEncoderService (1× T4 fused RPC) + 7B/32B Reader vLLM
│   ├── eval_mem2act_v3.py        # Mem2ActBench v3 runner (fp16 vectors, full token/memory/latency telemetry)
│   ├── eval_phase1_v3.py         # 398-checkpoint stress benchmark runner
│   └── modal_worker_v3.py        # Co-located Modal CPU worker (--v3-suite, --must-have-2, --must-have-3)
├── evaluation/                   # Scoring harness & unit tests
├── tests/                        # Full offline unit test suite (68 tests total incl. test_phase3_v3.py)
├── results/
│   ├── phase1/v2_final/20261208T205942Z_32833f8f/manifest.json  # 398-checkpoint benchmark manifest
│   ├── phase3/phase3_summary.md  # Full v1 -> v2 -> TriGate-SLM (v3) architecture & benchmark report
│   └── phase3_v3/                # TriGate-SLM (v3) benchmark summaries (JSON + Markdown; no PDFs/CSVs)
├── mcp_adapter.py / trigate.py / experiment.py
├── requirements.txt              # Core dependencies
└── requirements-phase3.txt       # Phase 3 / Modal / FastMCP / Postgres dependencies
```

---

## 4. Reproducibility Guide

### 4.1 Local Setup & Offline Unit Tests (Zero GPU / Zero API Keys Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-phase3.txt

# Run all 68 offline unit tests (core gates, Postgres/FastMCP, TriGate-SLM (v3), scoring harness)
python -m unittest discover -s tests -t .
PYTHONPATH=.:evaluation python -m unittest evaluation/test_phase1_v2.py
```

### 4.2 Running Benchmarks on Modal GPUs

1. **Authenticate Modal** (stored locally in `~/.modal.toml`, never committed):
   ```bash
   modal setup
   ```
2. **Download Mem2ActBench locally** into `data/Mem2ActBench/` (gitignored; contains `Mem2ACTBench_small/` and `Mem2ACTBench/`).
3. **Deploy `TriGate-SLM (v3)` GPU services** (`SlmEncoderService` on 1× T4 + `qwen_reader_7b` on L4 + `qwen_reader_32b` on A100-80GB):
   ```bash
   modal deploy phase3_v3/modal_services_v3.py
   ```
4. **Run Controlled Stress Benchmark (`398` checkpoints):**
   ```bash
   modal run phase3_v3/modal_worker_v3.py --phase1-regression --concurrency 16
   ```
5. **Run Mem2ActBench Suites & Warm Latency Microbenchmark:**
   ```bash
   # Table 3 split — 7B Reader (400 tasks, 429 sessions, 235 tools)
   modal run phase3_v3/modal_worker_v3.py --v3-suite --dataset-subdir Mem2ACTBench_small --concurrency 16

   # Full held-out split — 7B Reader (558 tasks, 2,029 sessions, 309 tools)
   modal run phase3_v3/modal_worker_v3.py --v3-suite --dataset-subdir Mem2ACTBench --concurrency 16

   # Table 3 split — 32B Reader (A100-80GB, 3 sweeps: full_stream N=1 & N=235, matched_sessions N=1)
   modal run phase3_v3/modal_worker_v3.py --must-have-2 --concurrency 12

   # Clean single-stream (concurrency=1) warm latency microbenchmark
   modal run phase3_v3/modal_worker_v3.py --must-have-3
   ```
6. **Always stop Modal GPUs when finished:**
   ```bash
   modal app stop -y trigate-phase3-v3-gpu
   modal container list
   ```

---

## 5. Remaining Benchmarks & Roadmap (In Progress)

Completed and remaining evaluations for the submission package:

- [x] **Second Reader Backbone (`Qwen/Qwen2.5-32B-Instruct`):** Evaluated `TriGate-SLM (v3)` with a 32B Reader on `Mem2ACTBench_small` (`full_stream N=1`, `full_stream N=235`, `matched_sessions N=1`) — jumping to `20.91%` Arg F1 (`full_stream N=1`, beating 32B `LangMem`/`GenAgents`/`SCM` at 0 write LLM tokens) and `35.01%` / `54.19%` Conflict F1.
- [x] **Clean `concurrency=1` Warm Latency Microbenchmark:** Measured isolated single-stream live uncached write (`198.4 ms` P50, `3.5 ms` P50 gates), retrieval (`218.6 ms` → `222.5 ms` P50 across `N=1 → 235`), and E2E query (`4.53 s` / `5.21 s` P50) latencies with zero queueing or cold-start skew.
- [ ] **LongMemEval (`LongMemEval_S`):** Evaluate `TriGate-SLM (v3)` vs. `rag_bge` on `knowledge-update`, `abstention`, and multi-session conversational memory subsets.
- [ ] **Component Ablations & Threshold Sensitivity:** Ablate `DeBERTa-NLI`, regex code extractor, 2-level scoping, domain routing, `ForgetGate`, snippets, and `fp32` vs. `fp16`, plus NLI threshold sensitivity curves.
- [ ] **External Stateful Tool-Use Benchmark:** Evaluate `TriGate-SLM (v3)` on **`τ-bench` (Airline & Retail)** or **`BFCL v3 Multi-Turn`**.
- [ ] **Cross-Phase Unification:** Integrate learned gate weights (`TriGate-W`) onto `TriGate-SLM (v3)` (`No Gates` vs. `TriGate-R` vs. `TriGate-W`) and run bounded-memory soft-forgetting stress tests.
