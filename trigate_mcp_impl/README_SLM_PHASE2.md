# TriGate-SLM — Phase 2 replay integration scaffold

This additive package reuses the original `evaluation.phase2.run_phase2.run_case()` and `summarize()` rather than creating a new scorer. It loads the original run's manifest, case/repeat IDs and saved `routing.jsonl`, then runs only the SLM arm. No baseline architecture is rerun. No new routing-model calls are made. Original routing latency and tokens are attributed as in the original benchmark; replay wall time is not standalone routing latency.

**Important:** the Phase 3 v3 source was not available, only `phase3_summary(1).md`. This package is a tested harness and adapter contract, **not a complete integration of the real DeBERTa/GLiNER/BGE-M3 backend**. Do not publish or launch results until the actual v3 bridge is implemented. The fake backend is used only in offline unit tests. It cannot be selected by the launcher without deliberately passing it as a factory (do not do that).

## Files

- `evaluation/phase2/slm_adapter.py`: validates the Phase 2 interface and measured zero generative usage; preserves the full tool catalog and per-event shortlist.
- `evaluation/phase2/run_slm_phase2.py`: uses baseline case IDs, original saved routing traces, shared reader, and original scorer. Stops on the first error. Results are appended incrementally in the new directory; automatic resume is not implemented. An interrupted run is incomplete and cannot be merged.
- `evaluation/phase2/compare_slm_phase2.py`: validates complete query coverage, labels, and shortlists before exporting a new comparison CSV. Arms with different coverage are excluded with a warning.
- `evaluation/phase2/test_slm_phase2.py`: seven offline tests using fake state only.

## Install and dry run (PowerShell)

Run from the existing `trigate_mcp_impl` root with your original virtual environment activated. No original files are replaced by the ZIP. Use the exact archived baseline runner and dependencies; the launcher intentionally refuses hash mismatches during execution. If the current runner has since changed, restore an archived version in a separate checkout rather than overwriting the current project.

```powershell
cd "$env:USERPROFILE\OneDrive\Desktop\Trigate\trigate_mcp_impl"
Expand-Archive "$env:USERPROFILE\Downloads\TriGate_SLM_Phase2_Integration.zip" -DestinationPath .
python -m unittest evaluation.phase2.test_slm_phase2 -v
$baseline = Read-Host "Full path to original Phase 2 run directory (contains manifest.json, routing.jsonl, queries.jsonl, cases.jsonl and summary.csv)"
$out = Join-Path $env:LOCALAPPDATA "TriGate\results\slm_phase2"
$common = @('--baseline-run', $baseline, '--mem2act-root', '..\Mem2ActBench')
python -m evaluation.phase2.run_slm_phase2 @common --output (Join-Path $out 'dryrun')
```

Add `--mem2act-registry <frozen-registry-path>` if the original manifest used a separate registry file. The dry run checks case IDs, event types/counts, labels, and available audit fields; it does not call the reader or instantiate the SLM backend. Use the same dataset snapshot and schemas as the original run; older manifests may not include hashes for every source text/registry, so matching labels and routes alone cannot prove identical inputs. The expected count is the actual number of original case/repeats (372 only if the saved run contained all 372 with one repeat).

## Connect real v3 before execution

Create `phase3_v3/phase2_bridge.py` with a factory `create_phase2_backend(*, full_catalog, path, top_k, ig_threshold)` returning fresh case state backed by the existing v3 implementation. The factory may be async. Do not pass the common reader or gold labels into this factory. Load encoder weights once per process or reuse a persistent Modal encoder service; never reuse mutable memory between cases.

Required backend methods:

| Method | Return | Required behavior |
|---|---|---|
| `set_tools(tools)` | None (sync) | Use exactly the Phase 2 per-event shortlist for schema extraction/output. Preserve full catalog for FG and schema lifecycle checks. Disable v3's independent Stage-0 router for this shared-routing protocol. |
| `add(msg, now)` | Usage dict | Actual clause splitter → NLI → GLiNER/enum/numeric extraction → BGE-M3 schema binding → scoped IG/FG. Include measured `internal_input_tokens`, `internal_output_tokens`, `internal_model_calls`, all zero for a real encoder-only write. |
| `retrieve(query, now)` | `(reader_context, usage_dict)` | Existing hierarchical OG and active-only hybrid snippets; adapt their output to the original Phase 2 common reader. No Qwen or GPT call here. Report measured zero generative usage. |
| `snapshot()` | Dict | `stored_records`, `serialized_records_bytes`, cumulative `embedding_calls`, cumulative `embedding_tokens`. Use null for unavailable values, not invented zeros. Keep byte measurement comparable to the original runner. |
| `close()` | None | Clean up case state, not shared model weights. |

Optional `last_audit` must be a dictionary. Use the actual v3 policies and source code, not a fresh simplified approximation. The adapter validates reported usage; independent verification that no generative API was called still requires instrumentation of the real backend. The original Phase 2 shared router and reader are generative: zero memory-writing tokens does NOT mean zero total system tokens. Physical storage, encoder GPU time and VRAM require additional backend instrumentation and are not measured by this scaffold. Record backend model revisions, device, service deployment, cache policy and full source commit separately; only bridge and harness source hashes are added automatically.

## After wiring and validating the real bridge

```powershell
$backend = 'phase3_v3.phase2_bridge:create_phase2_backend'
python -u -m evaluation.phase2.run_slm_phase2 @common --backend $backend --limit 3 --output (Join-Path $out 'smoke') --execute
```

This invokes the original common reader and the real bridge. Inspect `manifest.json`, `gate_audit.jsonl`, `queries.jsonl`, `writes.jsonl` and `summary.csv`. Smoke tasks are development checks, not independent test evidence. Freeze the configuration before the full run.

```powershell
python -u -m evaluation.phase2.run_slm_phase2 @common --backend $backend --output (Join-Path $out 'full') --execute
python -m evaluation.phase2.compare_slm_phase2 --baseline-run $baseline --slm-run (Join-Path $out 'full') --output (Join-Path $out 'comparison.csv')
```

Use new directory names if those output paths already exist. No baseline results are overwritten. The comparison validates completed query coverage, not whether the experiment is an untouched held-out evaluation. Previously examined tasks and source histories must be identified; report as a retrospective benchmark if tuned on them, not independent held-out evidence. In this recovered original protocol Mem2ActBench is offline tool/argument scoring, not actual live provider execution. Provider-state values should remain null. Latency comparisons require comparable deployment conditions; token/accuracy comparisons still require same reader settings and model versions.

## Verification

Seven offline unit tests passed in the authoring environment. No real encoder models, Modal workers, MCP provider, original local runner, or OpenAI reader were executed. The actual v3 bridge remains required. The latest source files necessary to finish it are `evaluation/phase2/run_phase2.py`, `evaluation/phase2/adapters.py`, `phase3_v3/` Python files and any Phase 3 shared modules imported by them. An archived baseline `manifest.json` helps check compatibility. Do not include API keys or environment files.
