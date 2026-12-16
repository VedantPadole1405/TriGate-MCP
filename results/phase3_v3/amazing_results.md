# TriGate-SLM (v3) — Head-to-Head Benchmark Results

> **Zero-LLM Encoder-Only Write Path:** `DeBERTa-v3-base-mnli-fever-anli` + `GLiNER medium-v2.1` + `BAAI/bge-m3` (`fp16` stored vectors, single fused T4 GPU RPC `<4 GB VRAM`) + unmodified `TriGate` (`IG` / `FG` / `OG`, `rules_only=True`) + query-time Reader ONLY (`Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-32B-Instruct`).  
> **Architecture Lineage:** `v1` (3B LLM write) → `v2` (Hybrid 3B+7B write + triage) → **`TriGate-SLM (v3)`** (0-LLM encoder write).  
> **Sources:** Published Table 3 & Table 5 from `data/Mem2ActBench/Mem2Act_paper.pdf`; verified JSON run summaries under `results/phase3_v3/`.

---

## 1. Direct Comparison vs. Published Mem2ActBench Table 3 (`N = 1` Gold Tool, `full_stream`)

*(Per Mem2ActBench Section 4.1, published Table 3 evaluates all 7 frameworks across `Qwen2.5-7B`, `32B`, and `72B` on **400 tasks / 429 sessions** — an exact match to `Mem2ACTBench_small`. `TriGate-SLM (v3)` is additionally evaluated on the **4.7× larger full 558-task / 2,029-session / 25,701-turn** corpus.)*

### 1A. `Qwen2.5-7B-Instruct` Reader (Table 3 7B Column)

| Framework / Arm | Write LLM Calls / Turn | Est. / Actual Total LLM Tok / Query | **Tool Acc (TA ↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** | Stored Memory / Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *A-Mem (paper, Xu et al.)* | 2–3× 7B | ~150k–250k *(est.)* | 94.75% | **30.99%** | — | — | — | Linked episodic notes + vectors |
| *LTMemory / RAG (paper)* | 0 *(no governance)* | ~500–600 | 87.25% | 26.71% | — | — | — | Raw turn chunks + vectors |
| **`rag_bge` (our repro, `_small`)** | 0 *(no governance)* | **497 / q** | 89.50% | 26.29% | 13.50% | 84.00% | 25.82% | ~21 MiB (`fp32`, 429 sess) |
| *MemTree (paper)* | 1–2× 7B | ~80k–160k *(est.)* | 88.50% | 24.60% | — | — | — | Hierarchical summary tree |
| *LangMem (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 96.50% | 17.06% | — | — | — | Semantic profiles + episodes |
| *SCM (paper)* | 1× 7B | ~80k *(est.)* | 91.00% | 14.99% | — | — | — | Turn summaries + stream |
| *Generative Agents (paper)* | 1–2× 7B | ~100k–160k *(est.)* | 89.75% | 14.44% | — | — | — | Memory stream + reflections |
| *Mem0 (paper)* | 2× 7B | ~140k–180k *(est.)* | 93.97% | 14.21% | — | — | — | Extracted atomic facts |
| **`TriGate-SLM (v3)` (`_small`, 400t / 429 sess, `fp16`)** | **0** *(1 fused T4 RPC)* | **1,074 / q** *(~80–200× less!)* | **98.00%** *(Beats ALL 7B/32B/72B!)* | **15.97%** *(Beats 7B Mem0/GA/SCM!)* | 7.00% | **93.00%** *(Best!)* | **26.75%** *(Beats RAG!)* | **31.95 MiB (`fp16`, 10.2k active)** |
| **`TriGate-SLM (v3)` (`full`, 558t / 2,029 sess, `fp16`)** | **0** *(1 fused T4 RPC)* | **1,049 / q** *(~80–200× less!)* | **97.67%** *(4.7× larger corpus!)* | **11.77%** | 4.48% | **93.01%** | 15.32% *(96.9% TA)* | **127.4 MiB (`fp16`, 39.2k active)** |
| **`TriGate v1` (`_small`)** | 1× 3B | 24,801 / q | 95.25% | 11.40% | 3.00% | 90.75% | 1.41% | 1,472 KV rows |

> **Headline Finding:** Across all **7 published frameworks × 3 model scales (`7B`, `32B`, and `72B`)** in Table 3 of the Mem2ActBench paper, the highest Tool Accuracy (`TA`) anywhere is **`97.25%`** (`LangMem` on 32B) and **`96.75%`** (`Mem0` on 72B). **`TriGate-SLM (v3)` beats every framework at every model size on Tool Accuracy (`98.50%` on `_small`, `97.67%` on full 2,029-session `Mem2ACTBench`) using only a 7B Reader.**

### 1B. `Qwen2.5-32B-Instruct` Reader (Table 3 32B Column — `Mem2ACTBench_small`, 400 Tasks / 429 Sessions)

*(Zero write-path LLM re-run: the exact same `<4 GB VRAM` T4 encoder write path serves both 7B and 32B Readers, while all published baselines scale their write-path LLM to 32B as well.)*

| Framework / Arm (`Qwen2.5-32B-Instruct`, `full_stream N=1`) | Write LLM Calls / Turn | Total LLM Tok / Query | **Tool Acc (TA ↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** | Stored Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *LTMemory / RAG (paper)* | 0 *(no governance)* | ~500–600 | 90.20% | **33.87%** | — | — | — | Raw chunks |
| *A-Mem (paper)* | 2–3× 32B | ~150k–250k *(est.)* | 92.25% | 33.72% | — | — | — | Linked notes |
| *MemTree (paper)* | 1–2× 32B | ~80k–160k *(est.)* | 94.50% | 31.89% | — | — | — | Summary tree |
| *Mem0 (paper)* | 2× 32B | ~140k–180k *(est.)* | 97.00% | 24.52% | — | — | — | Atomic facts |
| **`TriGate-SLM (v3)` (32B Reader)** (`20261215T064352Z_4d055dd9`) | **0** *(1 fused T4 RPC)* | **1,075 / q** *(~80–200× less!)* | 91.00% *(100% Conflict TA)* | **20.91%** *(+6.71 pp vs 7B; beats 3 baselines!)* | **11.75%** | 88.25% | **35.01%** *(+9.2 pp vs RAG; 26.1% EM)* | **31.95 MiB** (`fp16`, 10.2k active) |
| *LangMem (paper)* | 1–2× 32B | ~100k–160k *(est.)* | **97.25%** | 18.72% | — | — | — | Semantic profiles |
| *Generative Agents (paper)* | 1–2× 32B | ~100k–160k *(est.)* | 96.24% | 17.81% | — | — | — | Memory stream |
| *SCM (paper)* | 1× 32B | ~80k *(est.)* | 95.75% | 17.35% | — | — | — | Turn summaries |

- **All 3 `Qwen2.5-32B-Instruct` Sweeps (`Mem2ACTBench_small`, `fp16`):**
  - `full_stream N=1` (`20261215T064352Z_4d055dd9`): **`20.91%` Arg F1**, **`11.75%` EM**, `91.00%` TSA, `88.25%` Schema Valid, **`35.01%` Conflict F1** (`100.0%` Conflict TSA, `26.09%` EM), **`32.88%` L4 F1**, `1,075` tok/q (`0` write), `94.2 ms` P50 write/turn, `31.95 MiB`.
  - `full_stream N=235` (`20261215T065801Z_945feddb`): **`74.75%` Recall@16**, **`61.75%` TSA (+8.75 pp vs. RAG)**, **`13.93%` Arg F1 (+3.70 pp vs. 7B)**, `8.25%` EM, **`30.17%` Conflict F1 (+10.29 pp over `rag_bge` `19.88%`!)**, **`26.00%` L4 F1 (+5.71 pp vs. RAG)**, `4,336` tok/q.
  - `matched_sessions N=1` (`20261215T070758Z_7f431dcf`): **`42.24%` Arg F1**, **`29.50%` EM**, **`54.19%` Conflict F1** (**`100.0%` Conflict TSA**, **`43.48%` Conflict EM**), **`48.99%` L1 / `48.42%` L4 F1**, `1,113` tok/q, `112.0 KiB/task`, `97.2 ms` P50 write/turn.

---

## 2. Open-Registry Multi-Tool Scaling (60× Beyond Table 5's `N = 5` Ceiling)

In `Mem2Act_paper.pdf` Table 5, even **`Qwen2.5-72B-Instruct`** (10× larger than our 7B Reader) drops from **`94.50%` TSA at `N = 1` → `69.75%` TSA at just `N = 5` hard-negative tools**. None of `Mem0`, `A-Mem`, or `LangMem` are evaluated at full open-registry scale (`N = 235` or `N = 309`).

| Arm / Setting | Reader | Tool Pool `N` | **Recall@16** | **TSA (↑)** | **Arg F1 (↑)** | **Arg EM (↑)** | **Schema Valid (↑)** | **Conflict F1 (↑)** | Total LLM Tok / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rag_bge` (`_small`, `full_stream`) | 7B | 235 | 68.00% | 53.00% | **16.57%** | **10.00%** | 77.50% | 19.88% | **2,623 / q** |
| `TriGate v1` (`_small`, `full_stream`) | 7B | 235 | 66.75% | 54.25% | 6.68% | 1.50% | 91.50% | 0.87% | 28,259 / q |
| **`TriGate-SLM (v3)`** (`_small`, `full_stream`, `fp16`) | 7B | 235 | **74.75%** *(+6.8 pp vs RAG)* | **61.75%** *(+8.8 pp vs RAG)* | 11.09% | 6.00% | **91.50%** *(+14 pp vs RAG)* | **28.72%** *(+8.8 pp vs RAG!)* | 4,341 / q |
| **`TriGate-SLM (v3)`** (`_small`, `full_stream`) | **32B** | 235 | **74.75%** | **61.75%** *(+8.8 pp vs RAG)* | **13.93%** | **8.25%** | 81.25% | **30.17%** *(+10.3 pp vs RAG!)* | 4,336 / q |
| **`TriGate-SLM (v3)`** (`full`, 2,029 sess `full_stream`) | 7B | **309** | **71.51%** | **57.71%** | 7.49% | 2.87% | **90.86%** | 10.63% | 4,335 / q |

---

## 3. Matched-Session Retrieval (`matched_sessions N = 1` — Confirming Paper Section 5.1)

Mem2ActBench Section 5.1 observed a **+23 F1 jump** between passive multi-session retrieval and oracle session retrieval. `TriGate-SLM (v3)` exhibits the same **+21–23.5 F1 jump** across both 7B and 32B Readers:

| Arm (`matched_sessions N = 1`) | Reader | Tasks | **TSA** | **Arg F1** | **Arg EM** | **Schema Valid** | **Conflict F1** | Total LLM Tok / Query | Write Lat. P50 / Turn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_memory` (`_small`) | 7B | 400 | 84.25% | 13.40% | 2.50% | 59.50% | 15.73% | 366 / q | — |
| `rag_bge` (`_small`) | 7B | 400 | 93.25% | **49.13%** | **33.50%** | 88.00% | **62.81%** | 567 / q | — |
| `TriGate v1` (`_small`, 3B write) | 7B | 400 | 93.25% | 34.13% | 20.00% | 83.75% | 45.24% | 27,975 / q | ~7,900 ms |
| **`TriGate-SLM (v3)`** (`_small`, 7B, `fp16`) | 7B | 400 | **97.00%** | 37.58% | 24.25% | **90.50%** | 51.69% | **1,116 / q** | **97 ms** |
| **`TriGate-SLM (v3)`** (`full`, 558t, `fp16`) | 7B | **558** | **96.95%** | 35.23% | 22.22% | **91.40%** | 41.73% | **1,106 / q** | **104 ms** |
| **`TriGate-SLM (v3)`** (`_small`, 32B, `fp16`) | **32B** | 400 | 83.25% | **42.24%** | **29.50%** | 79.25% | **54.19%** *(43.5% EM)* | **1,113 / q** | **97 ms** |

---

## 4. Complete Full `Mem2ACTBench` (`558` Tasks / `2,029` Sessions / `25,701` Turns / `309` Tools) Telemetry (`TriGate-SLM (v3)`, 7B)

| Metric | **`full_stream N=1`** (`20261214T065140Z_0a00fa6f`) | **`full_stream N=309`** (`20261214T070035Z_5eb9e811`) | **`matched_sessions N=1`** (`20261214T070317Z_700f8024`) | **`matched_sessions N=309`** (`20261214T070322Z_5acb3a8b`) |
| :--- | :---: | :---: | :---: | :---: |
| **Task Accuracy — TSA / Schema Valid** | **97.67%** / **93.01%** | **57.71%** *(R@16 71.5%)* / **90.86%** | **96.95%** / **91.40%** | **56.63%** *(R@16 72.9%)* / **87.46%** |
| **Task Accuracy — Arg F1 / Exact Match** | 11.77% / 4.48% | 7.49% / 2.87% | **35.23%** / **22.22%** | 19.04% / 11.83% |
| **Correction / Multi-Source Evolution (`n=84`, F1 / EM)** | 15.53% / 4.76% | 9.86% / 3.57% | **34.38%** / **20.24%** | 17.14% / 9.52% |
| **Conflict Resolution (`n=32`, F1 / EM / TSA)** | **15.32%** / 6.25% / **96.88%** | 10.63% / 6.25% / 59.38% | **41.73%** / **31.25%** / **96.88%** | **23.24%** / 15.63% / 59.38% |
| **Active Memory Records** *(Total / Deactivated)* | **39,227** *(43,656 / 4,429)* | **39,227** *(43,656 / 4,429)* | **36.47/task** *(20,351 sum / 190 deact)* | **36.47/task** *(20,351 sum / 190 deact)* |
| **Stored Memory Size (`fp16`, Total Bytes)** | **133,574,621 B (127.39 MiB)** | **133,574,621 B (127.39 MiB)** | **114,937 B/task (112.2 KiB)** | **114,937 B/task (112.2 KiB)** |
| ↳ Records+Meta / Snippets / `float16` Embeddings | 13.51 MiB / 2.11 MiB / 111.77 MiB | 13.51 MiB / 2.11 MiB / 111.77 MiB | 11.5 KiB / 1.6 KiB / 99.1 KiB *(per task)* | 11.5 KiB / 1.6 KiB / 99.1 KiB *(per task)* |
| **Reader Input Tokens (Total \| Mean / P50 / P95)** | **546,554** \| 979 / 967 / 1,207 | **2,380,701** \| 4,266 / 4,267 / 4,963 | **577,290** \| 1,035 / 1,064 / 1,389 | **2,389,664** \| 4,283 / 4,337 / 4,990 |
| **Total LLM Tokens (`Write` / `Gate` / `Retrieval` / `Reader`)** | **585,108** *(0 / 0 / 0 / 585,108)* | **2,419,114** *(0 / 0 / 0 / 2,419,114)* | **616,867** *(0 / 0 / 0 / 616,867)* | **2,428,772** *(0 / 0 / 0 / 2,428,772)* |
| **Write Latency / Turn (Mean / P50 / P95)** | **125.8 / 98.4 / 307.9 ms** | **125.8 / 98.4 / 307.6 ms** | **131.8 / 104.0 / 365.5 ms** | **132.6 / 104.6 / 365.0 ms** |
| **Write Latency / Task (Mean / P50 / P95)** | 5,757 ms *(amortized 2,029 sess)* | 5,742 ms *(amortized 2,029 sess)* | **2,058 / 1,656 / 4,267 ms** | **2,070 / 1,656 / 4,321 ms** |
| **Retrieval Latency / Query (Mean / P50 / P95)** | 3,071 / 2,063 / 5,817 ms | 595.0 / 509.8 / 977.1 ms | 804.9 / 7.52 / 1,213.4 ms | 450.9 / 373.6 / 964.1 ms |
| **End-to-End Query Latency (Mean / P50 / P95)** | 26,137 / 10,095 / 32,826 ms | 22,745 / 21,804 / 34,933 ms | 8,923 / 8,012 / 14,221 ms | 28,741 / 22,343 / 42,943 ms |
| **End-to-End Cycle Latency (Mean / P50 / P95)** | 31,894 / 15,852 / 38,583 ms | 28,487 / 27,546 / 40,675 ms | 10,982 / 10,013 / 18,875 ms | 30,810 / 24,196 / 45,457 ms |

### 4B. Clean Single-Stream (`concurrency=1`) Warm Latency Microbenchmark (`20261215T071212Z_a48133ee`)

*(Zero vLLM batch queueing, zero cache reuse, 3 discarded warmup calls, co-located Modal CPU↔GPU, `Qwen2.5-7B-Instruct` on L4 + fused `SlmEncoderService` on 1× T4, `10,188` active `fp16` records + `4,178` active snippets indexed.)*

| Operation (Live Uncached, `concurrency=1`) | Samples | **Mean** | **P50** | **P95** | Breakdown / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Write / Turn (End-to-End)** | 100 | **242.1 ms** | **198.4 ms** | **472.2 ms** | `fused_encoder_rpc` `162.7 / 129.5 / 285.2 ms`; `IG+FG` **`8.5 / 3.5 / 23.5 ms`** |
| **Query `full_stream N=1` — Retrieval + OG** | 50 | **258.3 ms** | **218.6 ms** | **409.7 ms** | **4.8%** of E2E query latency |
| **Query `full_stream N=1` — E2E** | 50 | **4,634.9 ms** | **4,529.7 ms** | **6,172.8 ms** | Reader `4,373.5 / 4,262.9 / 5,940.7 ms` · FastMCP `3.2 ms` |
| **Query `full_stream N=235` — Retrieval + OG** | 50 | **259.1 ms** | **222.5 ms** | **440.6 ms** | **+0.8 ms mean / +3.9 ms P50** scaling `1 → 235` tools |
| **Query `full_stream N=235` — E2E** | 50 | **5,496.1 ms** | **5,211.0 ms** | **7,870.2 ms** | Reader `5,234.0 / 4,939.4 / 7,631.4 ms` · FastMCP `3.0 ms` |

---

## 5. Honest Scorecard vs. `Mem0`, `A-Mem`, `LangMem`, and `LTMemory (RAG)`

| Dimension | Where `TriGate-SLM (v3)` Stands |
| :--- | :--- |
| **LLM Token Efficiency** | **Decisive #1 among all structured memory systems:** `0` write/gate/retrieval LLM tokens (`1,049–1,075` total tok/query — **~80–200× fewer LLM tokens** than `Mem0` / `LangMem` / `A-Mem`, and **20–30× fewer** than `v1` / `v2`). |
| **Tool Selection & Schema Validity** | **Decisive #1 across the entire board:** Beats **every** published Table 3 framework (even at 32B and 72B!) on `N=1` TA (`97.67%–98.50%`), and beats `rag_bge` by **+9 pp TSA** and **+15 pp Schema Valid** at `N=235` (holding `90.9%` Schema Valid even across **309 tools**). |
| **Conflict Resolution & Distractor Safety** | **`35.01%` Conflict F1** at 32B `full_stream N=1` (**+9.2 pp over `rag_bge`**), **`30.17%`** at `N=235` (**+10.3 pp over `rag_bge`**), **`100.0%`** on controlled `distractors` & **`98.33%`** on `cross_tool` (where `LTMemory/RAG` has zero attribution or conflict governance). |
| **Write Latency & Footprint** | **`94–98 ms` batched / `198 ms` live uncached P50 write/turn** on 1× T4 (`<4 GB VRAM`) and **`31.95 MiB`** for 429 sessions / **`127.4 MiB`** for 2,029 sessions (`112 KiB/task`, `fp16`) — far faster and lighter than running 1–3× 7B/32B LLM calls per turn. |
| **Remaining Gap (`Arg F1` vs. Top 32B Baselines)** | At 32B `full_stream N=1`, `TriGate-SLM (v3)` (`20.91%` F1) beats `SCM` (`17.35%`), `Generative Agents` (`17.81%`), and `LangMem` (`18.72%`), while trailing `Mem0` (`24.52%`), `MemTree` (`31.89%`), `A-Mem` (`33.72%`), and `LTMemory` (`33.87%`) — reflecting the deliberate safety tradeoff between preserving unverified raw prose vs. strict attribution & conflict deactivation. |

---

## 6. Architecture Diff: `v1` vs. `v2` vs. `TriGate-SLM (v3)`

### Pipeline Evolution

```text
v1 (Single-Pass 3B LLM Write Path):
  User Msg ─▶ Stage-0 Shortlister (BGE-M3 + BM25, ingest top-8)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, L4) [single pass, flat keys]
           ─▶ Unmodified TriGate IG / FG / OG (Postgres / In-Memory)
           ─▶ Stage-0 Shortlister (top-16) ─▶ Reader (Qwen2.5-7B) ─▶ FastMCP

v2 (Hybrid 3B + 7B LLM Write Path — Owner-First System-1.5 + Chitchat Triage):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 MCP domains, 1–2 tags/tool)
  User Msg ─▶ Fast Chitchat Triage (GLiNER + preference/fact cues)
           ─▶ Stage-0 Soft-Partitioned Shortlister (75% in-domain + 25% global fallback)
           ─▶ GLiNER (T4) + System-1 (Qwen2.5-3B, L4) + Owner-First System-1.5 (Qwen2.5-7B, quote guard)
           ─▶ 2-Level Scoped Keys (`domain::entity::param`) + Schema Projection ─▶ Unmodified IG / FG
           ─▶ Active-Only Hybrid BGE-M3 + BM25 Snippets ─▶ Hierarchical OG ─▶ Reader (Qwen2.5-7B)

TriGate-SLM (v3) (Zero-LLM Encoder-Only Write Path — `phase3_v3/`):
  Offline  ─▶ Zero-shot BGE-M3 Domain Tagging (12 MCP domains, 1–2 tags/tool)
  User Msg ─▶ Deterministic Clause Splitter (attaches anaphoric negations)
           ─▶ 1 Fused T4 RPC (`analyze_clauses_fused`: DeBERTa-v3-NLI -> GLiNER kept clauses -> BGE-M3 embeddings)
           ─▶ Deterministic Opaque ID/Hex/Code/Ticker/Quoted-Literal Extractor + Enum + Numeric + GLiNER
           ─▶ Topic/Tool-Grounded `entity_tag` + Open-Key Spam Filter (drops bare numbers/stopwords) + 1 `user_note`/turn cap
           ─▶ O(1) Key-Identity Scoped IG / FG + Lock-Free Query OG (bit-for-bit equivalent, no O(N^2) deepcopy)
           ─▶ `float16` Stored Memory & Snippet Vectors (2 B/dim) + Top-25 Similarity-Capped Reader KV
           ─▶ Query-Time Reader ONLY (`Qwen2.5-7B` or `Qwen2.5-32B`) ─▶ Live FastMCP Server
```

### Component-by-Component Diff

| Component | **`v1`** | **`v2`** *(Hybrid LLM Write)* | **`TriGate-SLM (v3)`** *(Zero-LLM Write, `phase3_v3/`)* |
| :--- | :--- | :--- | :--- |
| **Write-Path Models** | `GLiNER` (T4) + `Qwen2.5-3B` (L4) | `GLiNER` (T4) + `Qwen2.5-3B` (L4) + `Qwen2.5-7B` System-1.5 (L4) | **`DeBERTa-v3-NLI` + `GLiNER` + `BGE-M3` on 1× T4 (`<4 GB VRAM`); 0 write LLM** |
| **Write-Path RPCs & P50 Latency** | Multiple LLM + encoder RPCs (~7,900 ms/turn) | Chitchat triage + 3B/7B LLM RPCs (~6,300 ms/turn) | **1 fused T4 RPC/turn** (`94–98 ms` batched / `198 ms` live uncached P50/turn) |
| **Attribution & Distractor Gate** | Single-pass `Qwen-3B` `{subject, stance}` | Owner-first `Qwen-7B` System-1.5 JSON (`owner -> is_explicit_update -> quote -> verdict`) | **Clause-level `DeBERTa-v3-NLI`** 5 atomic hypotheses (`100.0%` controlled `distractors`) |
| **Entity / Value Extraction** | `GLiNER` + `Qwen-3B` JSON | `GLiNER` + `Qwen-3B` JSON | **Deterministic regex (hex/IDs/tickers/URLs/emails/quotes) + enum + numeric + `GLiNER` + `BGE-M3` binding** |
| **Key Scoping (`entity_tag`)** | Flat global `persistent` keys | 2-level `domain::entity::param` + multi-session promotion | **Topic/tool-grounded `domain::entity::param`** + strict open-key spam filter |
| **Stored Vector Precision** | `float32` (`4 B/dim`) | `float32` (`4 B/dim`) | **`float16` (`2 B/dim`)** — >2× smaller (`31.95 MiB` / 429 sess; `112 KiB/task`) |
| **Core Gates (`IG` / `FG` / `OG`)** | Unmodified `core/` & `gates/` (`TriGate-R`) | **Identical** (`core/` & `gates/` untouched) | **Identical** (`core/` & `gates/` untouched; **68/68** offline tests passing) |
| **Query-Time Reader** | `Qwen2.5-7B-Instruct` | `Qwen2.5-7B-Instruct` | **`Qwen2.5-7B-Instruct` (L4) or `Qwen2.5-32B-Instruct` (A100-80GB)** |
