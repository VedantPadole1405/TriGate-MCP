# PersistentMem

**Deterministic 2-Frame (`TaskFrame` + `ToolsFrame`) Persistent Memory & Zero-LLM 2-Encoder Sidecar for MCP Agents**

> **Branch:** `trigate-persistent` (self-contained `PersistentMem` architecture, Modal GPU services, and benchmark runners)  
> **Architecture Lineage:** `v1` (initial decoupled 2-Frame + 3-encoder T4 stack with GLiNER) → **`PersistentMem`** (unified 2-encoder stack, zero GLiNER, write-time governance only, 0 read-time DeBERTa, unified episodic + slot engine)  
> **Detailed Architecture & Benchmark Report:** [trigate_persistent/persistent-mem-overview.md](trigate_persistent/persistent-mem-overview.md)

---

## PersistentMem Architecture Overview (2 Models · 2 Frames · 0 Write LLM Tokens · 0 Read-Time NLI)

```text
ON WRITE (1 incoming message):
  role == "user"? ─▶ BGE-M3 (1 fp16 vec) + DeBERTa-v3-NLI (3 floats: p_other, p_upd, p_pref)
                  ─▶ if p_other >= 0.65: DROP (InputGate)
                  ─▶ else: update TaskSlot preferences/rules + store EpisodicTurn in SQLite + L1 LRU

ON QUERY (pure CPU after 1 BGE-M3 query embed — 0 DeBERTa calls on read!):
  1. Retrieve top-K episodes (0.85*BGE + 0.13*BM25 + 0.02*TaskSlot) — zero NLI recall demotion
  2. Surgical pairwise ForgetGate (`dot(vec_i, vec_j) >= 0.65` + update signal) -> [EARLIER STATE] / [LATER UPDATE]
  3. Stage-0 ToolsFrame shortlisting (75% in-domain + 25% global, AVOID filter + UCB1 playbook boost)
  4. OutputGate renders confidence-gated, KV-cache-safe `<trigate_memory>` -> Any Reader LLM (Qwen / Gemini / GPT / Ollama)
  5. Hook 2 (ToolsFrame): deterministic arg binding + Draft 2020-12 schema validation -> FastMCP execute
  6. Hook 3 & 4: ToolTelemetry + UCB1/EMA ToolPointer update -> L1 flush to L2 SQLite + TTL sweep
```

### Key Upgrades in PersistentMem over v1
- **Dropped `GLiNER` completely:** Cuts T4 encoder VRAM from `~3.8 GB → ~2.1 GB`, removes the `gliner` dependency, and speeds up cold starts (`BAAI/bge-m3` + `DeBERTa-v3-base-mnli-fever-anli` only).
- **Write-Time Governance Only (`0` DeBERTa calls on Read):** `p_other`, `p_upd`, `p_pref` are computed once when a turn arrives and persisted in SQLite (`episodic_turns`) alongside `fp16` vectors.
- **One Unified Engine (`TwoFrameMemoryStore` + `TriGatePersistentSidecar` + `PersistentForgetGate`):** Structured `TaskSlot` preferences/playbooks, episodic retrieval (`retrieve_episodes`), surgical pairwise `ForgetGate` (`tag_pairwise_supersession` — now also unified in LongMemEval-S!), and Stage-0 tool shortlisting (`shortlist_tools`) live in one shared core.
- **Any OpenAI-Compatible Reader LLM:** Pass `--reader-base-url`, `--reader-api-key`, and `--reader-model` to evaluate Gemini, GPT, Ollama, or Modal Qwen without re-encoding memory.

---

## Repository Layout

```text
TriGate-MCP/
├── trigate_persistent/
│   ├── models.py                  # 2-Frame data model (TaskFrame, ToolsFrame, EpisodicTurn, RetrievedEpisode, fp16)
│   ├── cache.py                   # L1 frequency-guarded LRU + pinned @global invariants
│   ├── store.py                   # Unified L1/L2 SQLite TwoFrameMemoryStore (slots + episodes + shortlist_tools + arg bind)
│   ├── encoder.py                 # 2-encoder surface analyzer (Modal T4 RPC + offline fallback, zero GLiNER)
│   ├── gates.py                   # PersistentInputGate, PersistentForgetGate (pairwise cos), PersistentOutputGate
│   ├── sidecar.py                 # Unified 4-hook TriGatePersistentSidecar + FastMCP integration
│   ├── schema_utils.py            # Draft 2020-12 schema normalization & coercion
│   ├── fastmcp_server.py          # Schema-driven FastMCP mock server & LocalFastMCPClient
│   ├── text_utils.py              # Clause splitter, NLI hypotheses, domain taxonomy, regexes
│   ├── bench_utils.py             # Official Mem2ActBench & AuthMem-Bench loaders & scorers
│   ├── modal_encoder.py           # Modal GPU app (`trigate-persistent-gpu`: 2-encoder T4 + L4 7B + A100 32B)
│   ├── eval_longmemeval.py        # LongMemEval-S (500 Qs) evaluator (unified pairwise ForgetGate)
│   ├── modal_longmemeval.py       # Modal CPU worker for LongMemEval-S
│   ├── eval_mem2act_v2.py         # Modal evaluator for Mem2ActBench (N=1 & N=235, custom Reader supported)
│   ├── eval_authmem_v2.py         # Modal evaluator for AuthMem-Bench (350 pairs + Test 70, custom Reader supported)
│   └── persistent-mem-overview.md # Detailed PersistentMem architecture, design choices & benchmark report
├── tests/
│   ├── __init__.py
│   └── test_trigate_persistent.py # Offline unit & integration tests
├── results/trigate_persistent/    # Saved benchmark JSON summaries
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Local Setup & Offline Tests (0 GPU / 0 API Keys)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -t . -v
```

### 2. Deploy & Run Benchmarks on Modal GPUs

```bash
# Deploy simplified 2-encoder T4 (~2.1 GB VRAM) + Qwen2.5-7B (L4) + Qwen2.5-32B (A100-80GB)
modal deploy trigate_persistent/modal_encoder.py

# Run benchmarks (default Qwen Reader on Modal)
modal run trigate_persistent/modal_longmemeval.py --limit 500
modal run trigate_persistent/eval_mem2act_v2.py --reader 7b
modal run trigate_persistent/eval_authmem_v2.py --reader 7b

# Or plug in any OpenAI-compatible Reader (e.g. Gemini, OpenAI, OpenRouter)
modal run trigate_persistent/eval_mem2act_v2.py \
  --reader-base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --reader-api-key "$GEMINI_API_KEY" \
  --reader-model gemini-2.5-flash

# Always stop GPU apps when done
modal app stop -y trigate-persistent-gpu
modal container list
```
