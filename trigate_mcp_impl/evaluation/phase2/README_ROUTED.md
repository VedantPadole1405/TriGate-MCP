# Phase 2 — Shared tool routing (development protocol)

This is an additive evaluation-layer patch for the existing `trigate_mcp_impl` project. It replaces `evaluation/phase2/adapters.py` and `run_phase2.py`, and adds `tool_index.py`, `orchestrator.py`, `test_router.py`, and this README. It does **not** replace your corrected `datasets.py`, provider, existing gate source files, Phase 1 V2 files, or existing results. Back up the two files before applying. No new dependencies beyond existing Phase 2 requirements.

## Shared architecture

- A single frozen catalog of 240 tool definitions is indexed with batched embeddings. The registry embedding index is built once per distinct registry per run.
- At each message or query, embedding similarity selects a provisional top 15; a common LLM reranks them to top 5. Only the current event and at most three preceding user messages (each truncated to 1,000 characters) are available to the router. There is no access to future events, gold arguments or expected tools. All memory adapters still see every historical user message; only tool-aware extraction/retrieval and the common reader consume the shortlisted detailed schemas. The router provides tool identifiers, not answers or facts, to the downstream adapters.
- Each case/repeat has one causal routing trace computed before the method loop and replayed identically for all selected arms in the **same invocation**. Separate executions recompute the trace; do not assume independent model responses are identical. If services require separate runs, compare logged routes or implement validated trace replay before claiming identical selections across runs.
- W-Key uses the existing Phase 1 V2 `TriArm`, weighted IG/FG/OG, key-scope novelty and existing embedding cache. IG/OG see the routed tools. FG delegates to the original implementation with the full authoritative registry: routing is not a schema change. The evaluation wrapper does not change gate equations. Existing canonical field mappings and single-task scope remain unchanged.
- The common final reader uses a JSON object response supporting nested arguments. This replaces the old scalar-only V2 reader for all nine methods. The existing V2 extraction remains scalar-only; nested facts may not be admitted into W-Key/KV. No new memory architecture is introduced.
- The output gate's argument hints are supplied to the common reader. This protocol still does not exercise a separate final `engine.ground()` or dynamic rewritten tool views; do not describe it as a complete tool execution pipeline. Mem2ActBench is offline grounding evaluation, not live provider-state verification.

## PowerShell

Start from the inner implementation directory, where `core/`, `gates/` and `evaluation/` are present. Extract the ZIP into that directory (preserving the ZIP paths). Keep your original Phase 2 dataset fixes.

```powershell
python -m unittest evaluation.phase2.test_phase2 evaluation.phase2.test_router -v
```

This should run 18 offline tests. These use fake model responses and gate doubles in the new integration tests; they do not validate live OpenAI or native SDKs. Existing live service setup requirements still apply.

### 1. Nonbillable plan

```powershell
python -m evaluation.phase2.run_phase2 --mem2act-root ..\Mem2ActBench --route-only --limit-per-dataset 1 --allow-rejected
```

### 2. Check router recall before memory processing

```powershell
python -m evaluation.phase2.run_phase2 `
    --mem2act-root ..\Mem2ActBench `
    --route-only --limit-per-dataset 1 `
    --route-candidates 15 --route-k 5 `
    --allow-rejected --execute
```

This runs actual router embedding + LLM calls (billable), but no memory adapter or final reader. Check `routing_summary.csv` and `routing_checks.jsonl` for candidate and shortlist recall. A single case is a debug check, not evidence of routing quality. Use additional development cases, then freeze the budget on separate held-out cases. Do not tune budgets against the held-out benchmark. The loader has 372 usable of 400 QA records and 28 exclusions; document the user-only source-linked protocol and exclusions. Do not treat previously inspected cases as unseen held-out data.

### 3. Small matched comparison

```powershell
python -m evaluation.phase2.run_phase2 `
    --mem2act-root ..\Mem2ActBench `
    --arms Full-history Structured-KV TriGate-W-Key `
    --phase1-module phase1_unified_v2 `
    --model gpt-4.1-mini --ig-threshold 0.60 `
    --route-candidates 15 --route-k 5 `
    --limit-per-dataset 1 --allow-rejected --audit --execute
```

The threshold is provisional; use the previously selected Phase 1 threshold for the eventual frozen run. This compares the three local arms with precisely the same routing trace within this invocation. Inspect `gate_audit.jsonl`, `queries.jsonl`, `summary.csv`, `writes.jsonl`, and `routing_summary.csv`. The optional audit logs extracted memory content and gate decisions; use only public/synthetic benchmark data, not private or company data. No real MCP tool calls are made for Mem2ActBench.

### 4. All nine arms (only after native service contract tests and the development checks)

```powershell
python -m evaluation.phase2.run_phase2 `
    --mem2act-root ..\Mem2ActBench `
    --arms Mem0 Graphiti Hindsight Letta Redis-Agent-Memory MemOS Structured-KV Full-history TriGate-W-Key `
    --phase1-module phase1_unified_v2 `
    --model gpt-4.1-mini --ig-threshold 0.60 `
    --route-candidates 15 --route-k 5 `
    --allow-rejected --execute
```

Without `--limit-per-dataset`, this is all 372 validated cases × 9 methods = 3,348 method-case evaluations, one repeat. The default output is `results/phase2_routed`, separate from previous unrouted runs. Do not compare those old runs as if the protocol were identical. All nine arms must be rerun using the new protocol. Check the frozen data/registry digests and manifest settings. Native SDKs/services are unverified here and may need configuration fixes. A failed method-case is counted separately and must not be ignored when reporting accuracy.

## Metrics and latency semantics

- `routing_index.jsonl`: one-time batched index-build latency, embedding requests/tokens, float32-equivalent vector payload bytes. Not included in the per-query metrics. Report separately or amortize transparently over the full workload.
- `routing.jsonl`: one shared route per event, candidates, selected names, routing latency, router input/output tokens, router embedding tokens/calls, and invalid-response fallback flag. No gold labels. `routing_checks.jsonl` evaluates target inclusion **after** routing; it never controls future routing or fallback.
- `writes.jsonl`: native write completion (excluding replayed router) plus attributed routing costs. `write_with_routing_ms` includes both.
- `queries.jsonl`: `router_candidate_hit`, `router_shortlist_hit`, `shortlist_size`, routing overhead including preceding writes, model/embedding usage, `end_to_end_query_ms` (actual query time + attributed query routing), and `write_plus_query_ms` (all writes + routing + query). `actual_query_wall_ms_without_replayed_routing` is actual wall time of replay excluding routing. Shared routing overhead is fully attributed to every method for standalone comparisons; actual paid router calls occur once per case/repeat within that invocation. `known_total_input_tokens` includes reader + recorded internal memory LLM + router LLM tokens; unknown native usage remains null. Embedding tokens are separate; no false zero values.
- `gate_audit.jsonl` (with `--audit`): W-Key extraction and original gate decisions, plus retrieved hints. Confirm which facts were admitted, retained and retrieved.

The router may miss the target. There is no oracle fallback; outside-shortlist selections are blocked, and misses remain in accuracy denominators. Invalid model rerank output uses the deterministic embedding ranking and records fallback; API errors fail rather than fabricate results. The shared router observes a bounded recent-message window for all arms, which changes the experimental setting and must be disclosed.

Limitations: memory payload bytes are not physical RAM/disk; native memory visibility/delete metrics and all native integrations still require validation; nested V2 memory extraction is not changed. No live results were produced during offline testing. This patch was tested against the earlier supplied package, the corrected loader and the user's pasted adapter source, not the user's actual Windows filesystem. Review any local custom changes before replacing files.
