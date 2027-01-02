# TriGate-RAG: matched source-memory controls

Additive development package for the existing Phase 2 Windows project. Requires the installed v6 consolidated backend, v7/v8 additive modules, the original archived Phase 2 runner and all dependencies already used by the SLM pilot. Does not replace any old runner, adapter, gates or SLM versions. No new Python dependencies. Tested offline with recovered original gates and deterministic encoder fixtures; actual local encoders, exact Hybrid v4.2 runner and API are not executed in this package validation.

## Arms (sequential ablation)

| Arm | Memory policy |
|---|---|
| RAG-BGE | Retain all user-source chunks, BGE-M3 + BM25, no attribution/gate filtering |
| RAG-BGE+NLI | Apply existing v7 attribution to the same chunks |
| RAG-BGE+NLI+IG | Above plus actual original rule-only IG on a synthetic contextual source-text field |
| RAG-BGE+NLI+IG+FG | Above plus original rule-only FG reconciliation for explicitly recognized stable literal slots |
| TriGate-RAG | Above plus original weighted contextual OG before returning ranked source chunks |

All arms use the same literal source chunks (up to 1200 characters, split at whitespace where feasible), 0.65 rescaled dense cosine + 0.35 normalized BM25, chronological returned context, archived top_k and max 8000 source characters. No GLiNER or eager/delayed schema binding in any arm. BGE weights load once per process and DeBERTa loads lazily for NLI arms; private caches remain per case. Query ranking sees only the query and past admitted source chunks; only the OG sees routed tool descriptors. Same saved router trace and same GPT reader/scorer as the archived baseline. No new router calls; reader API calls are billable. In normal mode no target tool or gold arguments are supplied to any memory component. In the separate oracle diagnostic the query shortlist alone is changed to the gold tool; gold arguments are never supplied to the memory or reader. Oracle results do not belong in the normal leaderboard.

IG uses the installed original rule-only source-schema relevance and scope checks. Because source records have unique IDs and are typed as text, this is NOT a test of structured-field novelty admission. FG uses a narrow deterministic parser for explicit single-role statements/corrections/retractions (for example 'My travelers is 5' then 'Actually change my travelers to 3'). Original FG governs sidecar slot values; linked source records are retired on replacement or conflict. Unrecognized multi-fact clauses stay as raw text; there is no claim that every stale mention is detected, or that negative preferences can be fully recovered. OG uses the existing weighted contextual equation with its original default threshold (not the rule-only OG of v8); it validates source scope, freshness, provenance and relevance, NOT actual argument schemas. Actual tool arguments are validated/scored by the archived reader/runner. No tool execution in adapted Mem2ActBench. These are source-governance adaptations, not equivalent to original TriGate-W or Phase 3 v3; no production authorization/safety claim. NLI tests the already implemented v7 policy at source chunk level rather than clause-level; it may reject useful third-party queries or multi-fact turns. Thresholds not optimized on these data. Snapshot bytes include source records (including retired ones), metadata, slot sidecar, links/conflict identities; logical serialized bytes, not physical RAM/disk or cache bytes.

## PowerShell installation from project root

```powershell
$zip = "$env:USERPROFILE\Downloads\TriGate_RAG_First_Controls.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_rag_controls -v
```

Expected: 20 new tests. 101 combined regression tests passed in the validation directory. Existing model cache can be reused. Set offline model-cache mode to 1 for no HF download; if missing cache is reported, set it to 0 to allow the existing model versions to download.

```powershell
$env:TRIGATE_SLM_DEVICE = "cuda"
$env:TRIGATE_SLM_FP16 = "1"
$env:TRIGATE_SLM_EMBED_BATCH = "4"
$env:TRIGATE_SLM_PROGRESS = "1"
$env:TRIGATE_RAG_OFFLINE = "1"
python -u -m evaluation.phase2.smoke_rag_controls --execute --output results/rag_controls_smoke.json
```

Smoke uses actual local models, no reader/API calls. Raw RAG must return all three toy messages. FG/OG arms are expected to return the correction only; if they fail, inspect the saved audit before claiming these stages handle corrections. A real smoke result is not a benchmark result.

## Pilot (same first 20 saved cases)

Reuse the previously configured `$common` and `$out` variables, or reconstruct them:

```powershell
$baseline = "C:\Users\padol\AppData\Local\TriGate\results\phase2_hybrid_v42_all372\20261212T000156Z_6d407240"
$common = @("--baseline-run", $baseline, "--mem2act-root", "..\Mem2ActBench")
$outRag = Join-Path $env:LOCALAPPDATA ("TriGate\results\rag_controls_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Force $outRag | Out-Null
python -m evaluation.phase2.run_rag_controls @common --limit 20 --output "$outRag\normal"
```

Dry run checks exact runner SHA-256 (including dependencies checked by existing replay), dataset audit, query labels and route coverage, with no model calls. The archived runner is selected by SHA, not filename. If mismatch occurs, restore the original source. Do not edit baseline manifest or bypass hashes. For all five arms, execute:

```powershell
python -u -m evaluation.phase2.run_rag_controls @common --limit 20 --output "$outRag\normal" --execute
python -m evaluation.phase2.compare_rag_controls --run "$outRag\normal" --baseline-run $baseline --output "$outRag\diagnostics"
Import-Csv "$outRag\diagnostics\matched_comparison.csv" | Select-Object arm,matched_queries,task_success,parameter_f1,tool_selection_correct,retrieval_ms | Format-Table -AutoSize
Import-Csv "$outRag\diagnostics\paired_gate_effects.csv" | Format-Table -AutoSize
Import-Csv "$outRag\diagnostics\stage_summary.csv" | Format-Table -AutoSize
```

100 method-case runs for 20 cases, five new arms; no existing baselines rerun. Case order is saved order and arm order randomized deterministically per case. New output directory must not exist; do not use a directory from an interrupted run. Results written incrementally, no automatic resume. Offline report uses common completed-query intersection and checks exact label/shortlist matches. Paired gate effects use intersections for each adjacent pair with win/loss/tie counts. Reader and router tokens are separate from memory generative calls; attributed historical routing is not newly billed. Literal recall is a diagnostic, not correctness or entailment. Exclude any previously inspected data from a future independent evaluation.

## Separate gold-tool diagnostic

Run only after the normal controls, to isolate argument grounding from tool selection:

```powershell
python -u -m evaluation.phase2.run_rag_controls @common --limit 20 --arms RAG-BGE TriGate-RAG --gold-tool --output "$outRag\oracle" --execute
python -m evaluation.phase2.compare_rag_controls --run "$outRag\oracle" --normal-run "$outRag\normal" --output "$outRag\oracle_diagnostics"
Import-Csv "$outRag\oracle_diagnostics\oracle_matched_diagnostic.csv" | Format-List
```

40 extra case runs; report separately, not as normal ranking or comparable routing latency. Gold-tool results are an oracle intervention, not a deployable method. Neither the offline tests nor the development pilot demonstrates generalization, statistical significance, or publication suitability.
