# `TriGate-SLM (v3)` vs. `v1`, `v2` & Baselines

> **Architecture:** Zero-LLM Encoder-Only Write Path (`DeBERTa-v3-base-mnli-fever-anli` + `GLiNER medium-v2.1` + `BAAI/bge-m3` fused in 1× T4 GPU RPC, `<4 GB VRAM`) + unmodified `TriGate` (`IG/FG/OG`) + query-time Reader ONLY (`Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-32B-Instruct`).  
> **Code Isolation:** Entire `TriGate-SLM (v3)` stack lives in `phase3_v3/` and `results/phase3_v3/`; `core/` and `gates/` remain completely untouched (**68/68** offline unit tests passing).

---

## 1. Controlled Stress Benchmark (`70 Configs / 398 Checkpoints`: `distractors`, `corrections`, `cross_tool`)

| Architecture | `distractors` (139) | `corrections` (139) | `cross_tool` (120) | **Overall Strict (398)** | **Overall F1** | Write LLM Tokens | **Total LLM Tokens** | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** *(3B + 7B)* | 2.16% (3) | 14.39% (20) | 72.50% (87) | 27.64% (110) | 38.41% | 1,573,587 | 1,883,826 | 1,288 s |
| **`v2`** *(Hybrid 3B + 7B + triage)* | 93.53% (130) | **99.28% (138)** | 92.50% (111) | **95.23% (379)** | 97.32% | 1,952,854 | 2,270,807 | 1,459 s |
| **`TriGate-SLM (v3)`** *(0-LLM write)* | **100.00% (139/139)** | 83.45% (116) | **98.33% (118)** | 93.72% (373) | **97.57%** | **0** | **319,005** *(7.1× less vs `v2`)* | **168 s** *(8.7× faster vs `v2`)* |

**`TriGate-SLM (v3)` Scale Highlights:**
- **`distractors`:** **100.0%** at EVERY history length (`14/14` @ 10, `35/35` @ 25, `30/30` @ 50, `60/60` @ 100 msgs; `597` distractors dropped by `DeBERTa-v3-NLI`, `0` stale args).
- **`cross_tool`:** **100.0%** at 5 tools (`40/40`), **95.0%** at 10 tools (`38/40`), **100.0%** at 20 tools (`40/40`).
- **`corrections`:** **92.9%** @ 10 msgs, **82.9%** @ 25, **83.3%** @ 50, **81.7%** @ 100 (`94.48%` F1).

---

## 2. Mem2ActBench (`matched_sessions N=1`, Exact Same 50 Tasks, `Qwen2.5-7B-Instruct`)

| Arm *(exact same 50 `qa_id`s)* | **TSA** | **Arg F1** | EM | **Schema Valid** | Conflict F1 | Write LLM Tokens | **Total LLM Tokens (Per Task)** | Reader In / Task | KV / Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rag_bge` *(0 write LLM)* | 94.0% | **43.1%** | **24.0%** | 88.0% | **68.1%** | 0 | **30,146 (603/t)** | 536 | 0 |
| **`v1`** *(3B write)* | 96.0% | 28.1% | 12.0% | 86.0% | 55.6% | 1,331,800 | 1,358,241 (27,165/t) | 461 | 12.3 |
| **`v2`** *(Hybrid 3B+7B write)* | 98.0% | **30.3%** | **14.0%** | 92.0% | 38.1% | 1,956,622 | 2,002,194 (40,044/t) | 847 | 16.2 |
| **`TriGate-SLM (v3)`** *(0-LLM write)* | **100.0%** | **28.1%** | 12.0% | **94.0%** | 26.4% | **0** | **67,286 (1,346/t)** *(29.8× less vs `v2`!)* | 1,278 | 40.0 |
