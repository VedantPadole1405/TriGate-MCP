# TriGate-SLM (Phase 3 v3) vs. Phase 1, Phase 3 v1/v2/v2.1 & Baselines

> **Architecture:** Zero-LLM Encoder-Only Write Path (`DeBERTa-v3-base-mnli-fever-anli` + `GLiNER medium-v2.1` + `BAAI/bge-m3` on 1× T4 GPU, `<4 GB VRAM`) + unmodified `TriGate` (`IG/FG/OG`) + `Qwen/Qwen2.5-7B-Instruct` Reader (query-time ONLY).  
> **Code Isolation:** Entire v3 stack lives in `phase3_v3/` and `results/phase3_v3/`; `phase3/` (v2/v2.1), `core/`, and `gates/` remain completely untouched (**67/67** unit tests passing).

---

## 1. Phase 1 Exact Regression (`70 Configs / 398 Checkpoints`: `distractors`, `corrections`, `cross_tool`)

| Arm | `distractors` (139) | `corrections` (139) | `cross_tool` (120) | **Overall Strict (398)** | **Overall F1** | Write LLM Tokens | **Total LLM Tokens** | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 `TriGate-R`** *(OpenAI)* | 8.63% (12) | 98.56% (137) | 87.50% (105) | 63.82% (254) | 65.34% | 3,431,053 | 3,795,750 | — |
| **Phase 3 v1** *(3B + 7B)* | 2.16% (3) | 14.39% (20) | 72.50% (87) | 27.64% (110) | 38.41% | 1,573,587 | 1,883,826 | 1,288 s |
| **Phase 3 v2** *(3B + 7B + 1.5)* | 43.17% (60) | 23.02% (32) | **98.33% (118)** | 52.76% (210) | 72.83% | 2,516,579 | 2,832,264 | 1,419 s |
| **Phase 3 v2.1** *(3B + 7B + 1.5 + triage)* | 93.53% (130) | **99.28% (138)** | 92.50% (111) | **95.23% (379)** | 97.32% | 1,952,854 | 2,270,807 | 1,459 s |
| **`TriGate-SLM v3` (0-LLM write)** | **100.00% (139/139)** | 83.45% (116) | **98.33% (118)** | 93.72% (373) | **97.57%** | **0** | **319,005** *(7.1× less vs v2.1, 11.9× vs P1)* | **168 s** *(8.7× faster vs v2.1)* |

**TriGate-SLM v3 Scale Highlights (Phase 1):**
- **`distractors`:** **100.0%** at EVERY history length (`14/14` @ 10, `35/35` @ 25, `30/30` @ 50, `60/60` @ 100 msgs; `597` distractors dropped by `DeBERTa-v3-NLI`, `0` stale args).
- **`cross_tool`:** **100.0%** at 5 tools (`40/40`), **95.0%** at 10 tools (`38/40`), **100.0%** at 20 tools (`40/40`, vs. Phase 1 `62.5%`).
- **`corrections`:** **92.9%** @ 10 msgs, **82.9%** @ 25, **83.3%** @ 50, **81.7%** @ 100 (`94.48%` F1).

---

## 2. Mem2ActBench (`matched_sessions N=1`, Exact Same 50 Tasks)

| Arm *(exact same 50 `qa_id`s)* | **TSA** | **Arg F1** | EM | **Schema Valid** | Conflict F1 | Write LLM Tokens | **Total LLM Tokens (Per Task)** | Reader In / Task | KV / Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rag_bge` *(0 write LLM)* | 94.0% | **43.1%** | **24.0%** | 88.0% | **68.1%** | 0 | **30,146 (603/t)** | 536 | 0 |
| `TriGate v1` *(3B write)* | 96.0% | 28.1% | 12.0% | 86.0% | 55.6% | 1,331,800 | 1,358,241 (27,165/t) | 461 | 12.3 |
| `TriGate v2` *(3B+7B write)* | 94.0% | 20.7% | 10.0% | 80.0% | 0.0% | 1,735,512 | 1,758,012 (35,160/t) | 386 | 0.7 |
| `TriGate v2.1` *(3B+7B write)* | 98.0% | **30.3%** | **14.0%** | 92.0% | 38.1% | 1,956,622 | 2,002,194 (40,044/t) | 847 | 16.2 |
| **`TriGate-SLM v3` (0-LLM write)** | **100.0%** | **28.1%** | 12.0% | **94.0%** | 26.4% | **0** | **67,286 (1,346/t)** *(29.8× less vs v2.1!)* | 1,278 | 40.0 |

*(Note: All `429/429` v3 session extractions are already cached at `/checkpoints/v3/session_extractions_slm_v3_Mem2ACTBench_small.jsonl` (7.4 MiB) on Modal Volume `trigate-phase3-checkpoints` for instant reuse tomorrow.)*
