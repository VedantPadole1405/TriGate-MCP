# TriGate-SLM-P2 v8 — delayed schema binding (additive experiment)

## What this patch is

An experimental Phase 2 memory backend, reconstructed from the earlier architecture discussion and implemented against the installed v7 dependencies. It changes memory identity and the admission/binding interface, not the equations of the installed IG, FG, or OG. It is not the original Phase 3 implementation and does not claim equivalent behavior or improved benchmark accuracy.

The Phase 2 benchmark, original reader, runner hash checks, dataset, scoring, and saved routing traces are unchanged. V6 and v7 remain selectable. No existing backend, runner, baseline result, or gate source is overwritten.

## Implementation

- `slm_open_facts_v8.py`: unchanged v7 attribution classifier and clause splitter; generic GLiNER labels plus literal role/value assignments, numbers, and dates. Write extraction never receives a tool or schema. Explicit roles use stable open identities; weak mentions are distinct. The generic role vocabulary and lexical normalization are development heuristics.
- `slm_memory_v8.py`: case-local, tool-independent open memory keyed by `open::entity::attribute`. Original IG/FG operate on synthetic contextual scalar-fact and note schemas. These do not authorize actual tool arguments. Strong role corrections use exact or narrow, unique lexical equivalences; anaphoric corrections require a unique recent compatible role. Explicit retractions/unresolved updates quarantine values from retrieval. Weak mentions and source clauses are conservatively retired on corrections/conflicts within the affected entity. Uncertain ownership can produce evidence-only notes under the unchanged v7 policy, not open facts. No original gate files are modified.
- `slm_delayed_binding_v8.py`: hybrid BGE-M3/BM25 query retrieval of active OG-validated facts. Per-tool competition over the frozen shortlist (not a global competition across tool names). Exact role matches, generic role families, overlap and embedding similarity generate candidate associations. Ambiguous fields/values abstain. Original target schema validation and original OG evaluate a transient view; no query-time binding is written back to memory. Literal enum normalization and limited exact numeric identifier string preservation are supported. Open-fact evidence and bounded source excerpts are supplied separately to the reader as data.
- `slm_backend_v8.py`: existing `SLMAdapter` contract, case isolation, encoder usage/timing, hashes and experiment metadata.
- `slm_smoke_v8.py`: real local model smoke checks using **empty write-time shortlists** and a known tool at read time. No OpenAI calls.
- `test_slm_delayed_binding_v8.py`: 23 additional offline tests with real recovered gate classes and deterministic injected encoders.
- `diagnose_slm_recall_v8.py`: post-hoc matched-query diagnostics with additional open-fact retrieval and late-binding literal coverage, and reader value/text coverage excluding auxiliary metadata. The historical literal coverage fields are retained for continuity; proposal and active-memory representations differ from v7. Gold arguments are used only by this post-hoc diagnostic, never by the memory backend. Literal coverage is not argument F1, correct semantic binding, or safety.

## Installation

Requires the existing v6 consolidated backend, v7 additive package and repaired Phase 2 replay runner. Use the existing activated Python environment from `trigate_mcp_impl`. No new dependency/model downloads are required if prior installations are intact. No Docker baseline services needed. The new package contains only new v8-named Python files plus this README, validation transcript and file hashes.

```powershell
$zip = "$env:USERPROFILE\Downloads\TriGate_SLM_Delayed_Binding_v8_Additive.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_slm_delayed_binding_v8 -v
```

Expected: 23 tests. All 81 tests (58 earlier tests against their corresponding backend versions + 23 new v8 tests) passed in the local validation environment. Earlier tests were not all retargeted to v8. This is not a live encoder evaluation. The actual Windows checkout may differ; run tests there before inference.

```powershell
python -m unittest `
    evaluation.phase2.test_slm_phase2 `
    evaluation.phase2.test_slm_backend `
    evaluation.phase2.test_slm_attribution_v4 `
    evaluation.phase2.test_slm_performance_v5 `
    evaluation.phase2.test_slm_recall_v6 `
    evaluation.phase2.test_slm_evidence_v7 `
    evaluation.phase2.test_slm_delayed_binding_v8 -v
```

## Real smoke and matched pilot

Use the same GPU precision/batch settings as v7. Example:

```powershell
$env:TRIGATE_SLM_DEVICE = 'cuda'
$env:TRIGATE_SLM_FP16 = '1'
$env:TRIGATE_SLM_NER_FP16 = '0'
$env:TRIGATE_SLM_EMBED_BATCH = '4'
$env:TRIGATE_SLM_PROGRESS = '1'
python -u -m evaluation.phase2.slm_smoke_v8 --execute --output results/slm_encoder_smoke_v8.json
```

Expected remembered traveler values: 5, 5, 3. Do not start the paid reader pilot if real smoke fails.

Reuse the original variables `$common`, `$baseline` and `$out` (the same baseline run and routing traces as v7). Select only v8:

```powershell
$backend8 = 'evaluation.phase2.slm_backend_v8:create_phase2_backend'
python -u -m evaluation.phase2.run_slm_phase2 @common `
    --backend $backend8 --limit 20 --output "$out\pilot_v8" --execute
python -m evaluation.phase2.diagnose_slm_recall_v8 `
    --slm-run "$out\pilot_v8" --baseline-run "$out\pilot_v7" `
    --baseline-label TriGate-SLM-v7 --output "$out\diagnostic_v8_vs_v7"
python -m evaluation.phase2.diagnose_slm_recall_v8 `
    --slm-run "$out\pilot_v8" --baseline-run $baseline `
    --output "$out\diagnostic_v8_vs_baselines"
```

Each output directory must not already exist; choose a new suffix on repeat. Reader calls are billable; no new router calls. The runner still labels the arm `TriGate-SLM`; `slm_factory` and backend metadata distinguish the version. Do not mix artifacts from different variants.

Inspect `summary.csv`, `matched_comparison.csv`, `stage_literal_recall.csv`, `gate_audit.jsonl` and backend metadata. Compare on exactly the same 20 cases first. The separate raw semantic retrieval and gold-tool controls discussed previously are not implemented in this patch. Do not claim causal evidence for delayed binding alone without a controlled ablation. The 20 cases have been inspected and used for development; the prior interrupted 97-case run also exposed cases. Do not report subsequent performance on those same cases as independent held-out evidence. Freeze the full configuration before an unexposed evaluation and verify overlap of source histories.

## Limitations

- Synthetic input schemas admit open facts rather than validate actual MCP arguments. Only query-time validation checks the actual target schema. This is a substantive policy/interface change, even though gate equations are preserved. Rules-only gate configuration is retained.
- The open extractor is scalar-only and heuristic. Nested objects/arrays, multi-value lists, ambiguous references, alias identity, and negation may be incomplete. Explicit role labels may be wrong. Unanchored entities share a case-local default identity, so unrelated tasks can conflict. Query-time matching can misbind a value despite schema validity.
- Source excerpts can still mislead the common reader; ownership-uncertain notes are labeled and excluded from structured hints, not guaranteed harmless. Conservative invalidation may lose relevant information. Quarantine is an extra host-side lifecycle safeguard, not a new FG equation or proof of production safety.
- No generative model is invoked by this backend, but shared reader and attributed historic router costs remain. Encoder calls, embeddings, local computation and possible GPU memory pressure still count. Query-time binding may increase latency substantially relative to v7. Logical payload bytes are not physical memory or total model storage.
- Offline tests use fixtures; real encoder performance, FP16 consistency, tool execution accuracy and memory savings are unverified. No claims of improved benchmark accuracy or conference acceptance are warranted yet.
