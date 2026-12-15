# TriGate-MCP — `TriGate-SLM (v3.1)` Architecture

**Tool-Conditioned, Privilege-Separated Gated Memory with a Zero-LLM Encoder-Only Write Path for MCP Agents**

> **Branch:** `phase3` (locked `TriGate-SLM v3.1` architecture for cross-phase reuse)  
> **Progress & Detailed Reports:** [results/phase3/phase3_summary.md](results/phase3/phase3_summary.md) · [results/phase3_v3/amazing_results.md](results/phase3_v3/amazing_results.md)

---

## 1. Overview & Motivation

Conventional LLM agent memory systems (`Mem0`, `A-Mem`, `LangMem`, `MemTree`) outsource extraction, deduplication, and conflict resolution to **1–3 generative LLM calls per turn** — incurring heavy token bills, multi-second write latency, and zero formal JSON Schema or attribution guarantees. Conversely, raw vector RAG (`LTMemory`) uses zero write LLM tokens but collapses under third-party distractors, contradictions, and open-registry tool scaling.

**TriGate-SLM (`v3.1`)** demonstrates that **you do not need a generative LLM on the memory write path** to achieve attribution-safe, temporally consistent, schema-valid tool memory. It combines:
1. **Unmodified Privilege-Separated Three-Gate Core (`core/`, `gates/`, `memory/`):**
   - **Input Gate (`IG`):** Hard schema, scope, freshness, and provenance admission (`rules_only` or weighted `TriGate-W`).
   - **Forget Gate (`FG`):** Verified supersession (`Replace`/`Refresh`), mandatory conflict deactivation (`Deactivate`), and lifecycle/soft-forgetting invariants.
   - **Output Gate (`OG`):** Read-only, conflict-guarded hierarchical grounding (`P0` unscoped → `P1` exact `(domain, entity, param)` → `P2` same-domain → `P3` shared cross-domain).
2. **Zero-LLM Encoder-Only Write Path (`phase3_v3/` — `<4 GB VRAM` on 1× T4 GPU, `98 ms` P50/turn):**
   - **Deterministic Clause Splitter** with anaphoric negation attachment (e.g., `"; that is their trip, not mine"`).
   - **Single Fused T4 GPU RPC (`analyze_clauses_fused`):**
     - `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (~184M) — 5 atomic NLI hypotheses rejecting third-party, media/article, hypothetical, unchanged, and casual chitchat clauses while detecting explicit updates.
     - `urchade/gliner_medium-v2.1` (~200M) — zero-shot span extraction strictly on NLI-verified self-clauses.
     - `BAAI/bge-m3` — dense embeddings for Stage-0 soft-partitioned domain tool routing (12 domains: 75% in-domain + 25% global hybrid `BGE-M3 + BM25` fallback) and schema-compatible field binding.
   - **Deterministic Regex & Enum Extractors:** Captures opaque alphanumeric IDs (`W456`, `US345678`, `tiktok12345`), Ethereum/hex hashes (`0x...`), ticker lists (`TSLA,AAPL,AMZN`), URLs, emails, quoted literals, enums, and numbers that NER misses.
   - **2-Level Topic/Object-Grounded Key Scoping (`domain_tag::entity_tag::param_key`):** Reserves `self` for user-profile attributes, anchors task facts to concrete entities or tool topics, filters generic open-key spam, and projects scoped keys through minimal 1-field JSON Schema wrappers into unmodified `IG/FG`.
   - **`float16` Stored Vectors (`2 B/dim`):** Halves embedding RAM (`112 KiB/task`, `127.4 MiB` across all 2,029 sessions / 25,701 turns) with negligible cosine drift.
   - **Query-Time Reader Only:** `Qwen/Qwen2.5-7B-Instruct` (or `Qwen2.5-32B-Instruct`) executes **only at query time**, grounded via live **FastMCP** servers (`phase3/fastmcp_server.py`) and optional **PostgreSQL** KV persistence (`memory/postgres_store.py`).

```text
User Msg ─▶ Deterministic Clause Splitter (attaches anaphoric negations)
         ─▶ 1 Fused T4 RPC (`DeBERTa-v3-NLI` -> `GLiNER` on kept clauses -> `BGE-M3` embeddings)  [0 LLM tokens]
         ─▶ Deterministic Opaque ID/Hex/Ticker/Quoted-Literal + Enum + Numeric + BGE-M3 Field Binding
         ─▶ Topic-Grounded 2-Level Scoped Keys (`domain::entity::param`) + Open-Key Spam Filter
         ─▶ Unmodified TriGate IG / FG (minimal 1-field schema projection, O(1) key-identity gating)
         ─▶ Stored Memory (`float16` vectors + active-only hybrid BGE-M3/BM25 validated snippets)
         ─▶ Query Stage-0 Soft-Partitioned Shortlister (12 in-domain + 4 global fallback)
         ─▶ Hierarchical Output Gate + Top-25 Similarity-Capped KV + Top-6 Validated Snippets
         ─▶ Reader LLM (query-time ONLY) ─▶ Live FastMCP Server
```

---

## 2. Benchmark Results

### 2A. Mem2ActBench — Comparison vs. Published Frameworks (`Qwen2.5-7B-Instruct`, `N = 1` Gold Tool, `full_stream`)

*(Published Table 3 from `Mem2ActBench` evaluates 400 tasks over 2,029 sessions at `N = 1`; `TriGate-SLM v3.1` is evaluated on the **entire 558 tasks / 2,029 sessions / 25,701 user turns**, and `v3.0`/`rag_bge` on `Mem2ACTBench_small` 400 tasks / 429 sessions.)*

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
| **`TriGate-SLM v3.0`** *(`_small`, 429 sess)* | **0** *(T4 encoders)* | **1,602 / q** | **98.50%** *(Best!)* | 14.20% | 7.00% | **95.25%** *(Best!)* | **26.17%** *(Beats RAG!)* |
| **`TriGate-SLM v3.1`** *(`full`, 558t / 2,029 sess, `fp16`)* | **0** *(1 fused T4 RPC)* | **1,049 / q** *(~80–200× less!)* | **97.67%** *(Beats ALL 7B/32B/72B!)* | 11.77% | 4.48% | **93.01%** | 15.32% *(96.9% TA)* |

- **Open-Registry Scaling (`N = 235` & `N = 309` tools — 60× beyond paper Table 5's `N = 5` ceiling):**
  - `Mem2ACTBench_small` (`N = 235`, `full_stream`): `TriGate-SLM v3.0` reaches **`75.00%` Recall@16**, **`62.00%` TSA** (**+9.0 pp over `rag_bge` `53.0%`**), and **`92.50%` Schema Valid** (**+15.0 pp over `rag_bge` `77.5%`**).
  - Full `Mem2ACTBench` (`N = 309`, 2,029 sessions, `full_stream`): `TriGate-SLM v3.1` holds **`71.51%` Recall@16**, **`57.71%` TSA**, **`90.86%` Schema Valid**, **`98.4 ms` P50 write/turn**, and **`127.4 MiB`** total `fp16` storage.
- **Matched-Session Retrieval (`matched_sessions N = 1`):**
  - `TriGate-SLM v3.1` (all 558 tasks): **`96.95%` TSA**, **`35.23%` Arg F1**, **`22.22%` EM**, **`91.40%` Schema Valid**, **`41.73%` Conflict F1**, **`1,106` total LLM tokens/query**, **`112.2 KiB/task`** (`fp16`), **`104.0 ms` P50 write/turn**.

### 2B. Phase 1 Exact Regression (`70 Configs / 398 Checkpoints`: `distractors`, `corrections`, `cross_tool`)

| Arm | `distractors` (139) | `corrections` (139) | `cross_tool` (120) | **Overall Strict (398)** | **Overall F1** | Write LLM Tokens | **Total LLM Tokens** | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 `TriGate-R`** *(OpenAI)* | 8.63% (12) | **98.56% (137)** | 87.50% (105) | 63.82% (254) | 65.34% | 3,431,053 | 3,795,750 | — |
| **Phase 3 v1** *(3B + 7B)* | 2.16% (3) | 14.39% (20) | 72.50% (87) | 27.64% (110) | 38.41% | 1,573,587 | 1,883,826 | 1,288 s |
| **Phase 3 v2** *(3B + 7B + 1.5)* | 43.17% (60) | 23.02% (32) | **98.33% (118)** | 52.76% (210) | 72.83% | 2,516,579 | 2,832,264 | 1,419 s |
| **Phase 3 v2.1** *(Hybrid)* | 93.53% (130) | **99.28% (138)** | 92.50% (111) | **95.23% (379)** | 97.32% | 1,952,854 | 2,270,807 | 1,459 s |
| **`TriGate-SLM v3` (0-LLM write)** | **100.00% (139/139)** | 83.45% (116) | **98.33% (118)** | 93.72% (373) | **97.57%** | **0** | **319,005** *(11.9× less vs P1)* | **168 s** *(8.7× faster)* |

- **`distractors`:** **100.0%** at every history length (`10`, `25`, `50`, and `100` messages; `597` distractors blocked by `DeBERTa-v3-NLI`, `0` stale arguments).
- **`cross_tool`:** **100.0%** at 5 tools and **100.0%** at 20 tools (vs. Phase 1's `62.5%`).

---

## 3. Repository Structure (`phase3` Branch — Clean `TriGate-SLM v3.1` Stack)

```text
TriGate-MCP/
├── core/                         # Unmodified models, config, embeddings, TriGateEngine orchestrator
├── gates/                        # Unmodified InputGate, ForgetGate, OutputGate
├── memory/                       # MemoryStore, parameter_matcher, PostgresMemoryStore
├── phase3/                       # Shared utilities imported by v3.1 (FastMCP, schema utils, shortlister, metrics)
├── phase3_v3/                    # TriGate-SLM v3.1 architecture (isolated zero-LLM write stack)
│   ├── slm_extractor.py          # Clause splitter, DeBERTa-NLI, regex ID/code/enum extractors, topic scoping
│   ├── modal_services_v3.py      # Modal GPU app: SlmEncoderService (1× T4 fused RPC) + Reader vLLM
│   ├── eval_mem2act_v3.py        # Mem2ActBench v3.1 runner (fp16 vectors, full token/memory/latency telemetry)
│   ├── eval_phase1_v3.py         # Phase 1 exact 398-checkpoint regression runner
│   └── modal_worker_v3.py        # Co-located Modal CPU worker (--v3-suite, --phase1-regression)
├── evaluation/                   # Phase 1 scoring harness & unit tests
├── tests/                        # Full offline unit test suite (68 tests total incl. test_phase3_v3.py)
├── results/
│   ├── phase1/v2_final/20261208T205942Z_32833f8f/manifest.json  # Phase 1 regression manifest
│   ├── phase3/phase3_summary.md  # Full Phase 1 -> v1 -> v2 -> v2.1 -> v3 / v3.1 progress report
│   └── phase3_v3/                # v3.0 & v3.1 benchmark summaries (JSON + Markdown; no PDFs/CSVs)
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

# Run all 68 offline unit tests (core gates, Postgres/FastMCP, TriGate-SLM v3.1, Phase 1 harness)
python -m unittest discover -s tests -t .
PYTHONPATH=.:evaluation python -m unittest evaluation/test_phase1_v2.py
```

### 4.2 Running Benchmarks on Modal GPUs

1. **Authenticate Modal** (stored locally in `~/.modal.toml`, never committed):
   ```bash
   modal setup
   ```
2. **Download Mem2ActBench locally** into `data/Mem2ActBench/` (gitignored; contains `Mem2ACTBench_small/` and `Mem2ACTBench/`).
3. **Deploy `TriGate-SLM v3.1` GPU services** (`SlmEncoderService` on 1× T4 + `qwen_reader_7b` on L4):
   ```bash
   modal deploy phase3_v3/modal_services_v3.py
   ```
4. **Run Phase 1 Exact Regression (`398` checkpoints):**
   ```bash
   modal run phase3_v3/modal_worker_v3.py --phase1-regression --concurrency 16
   ```
5. **Run Full 4-Sweep Mem2ActBench Suite** (`full_stream N=1`, `full_stream N=235/309`, `matched_sessions N=1`, `matched_sessions N=235/309`):
   ```bash
   # Table 3 split (400 tasks, 429 sessions, 235 tools)
   modal run phase3_v3/modal_worker_v3.py --v3-suite --dataset-subdir Mem2ACTBench_small --concurrency 16

   # Full held-out split (558 tasks, 2,029 sessions, 309 tools)
   modal run phase3_v3/modal_worker_v3.py --v3-suite --dataset-subdir Mem2ACTBench --concurrency 16
   ```
6. **Always stop Modal GPUs when finished:**
   ```bash
   modal app stop -y trigate-phase3-v3-gpu
   modal container list
   ```

---

## 5. Remaining Benchmarks & Roadmap (In Progress)

The following evaluations are planned/in progress to complete the submission package:

- [ ] **Second Reader Backbone (`Qwen/Qwen2.5-32B-Instruct`):** Evaluate `TriGate-SLM v3.1` with a 32B Reader on `Mem2ACTBench_small` (`full_stream N=1` & `N=235`) to verify backbone generality and compare directly against Mem2ActBench Table 3's 32B column.
- [ ] **Clean `concurrency=1` Warm Latency Microbenchmark:** Measure isolated single-stream write, retrieval, reader, and end-to-end latencies (mean / P50 / P95) with zero vLLM queueing or cold-start skew.
- [ ] **Component Ablations & Threshold Sensitivity:** Ablate `DeBERTa-NLI`, regex code extractor, 2-level scoping, domain routing, `ForgetGate`, snippets, and `fp32` vs. `fp16`, plus NLI threshold sensitivity curves.
- [ ] **External Stateful Tool-Use Benchmark:** Evaluate `TriGate-SLM v3.1` on **`τ-bench` (Airline & Retail)** or **`BFCL v3 Multi-Turn`**, plus optionally **`LongMemEval`** (`knowledge-update` & `abstention`).
- [ ] **Phase 1 & Phase 2 Unification:** Run `rag_bge` / `Mem0` on Phase 1's 398 checkpoints, integrate Phase 2's learned gate weights (`TriGate-W`) onto `TriGate-SLM v3.1` (`No Gates` vs. `TriGate-R` vs. `TriGate-W`), and run bounded-memory soft-forgetting stress tests.
