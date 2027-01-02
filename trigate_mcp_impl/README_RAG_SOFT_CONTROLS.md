# TriGate-RAG Soft: four matched non-destructive source-memory controls

Additive development package. Install into the same existing `trigate_mcp_impl` project that successfully ran `TriGate_RAG_First_Controls.zip`. Requires the previously installed RAG controls and their SLM v6/v7/v8 dependencies. It adds five Python modules; it does not replace the original gate, adapter, reader, scorer, runner, or previous SLM/RAG modules. No additional dependencies. Validation uses recovered original gate implementations and deterministic encoder fixtures, not live model inference or the user's private archived runner.

## Experimental design

Reuse the normal `C:\normal` RAG-BGE reference and the original Phase 2 baseline. Four new arms on precisely the same 20 development cases (80 new reader calls if each case has one query; no new router calls).

| Arm | New behavior |
|---|---|
| RAG-BGE+FG | Original hybrid ranking and chunk preservation; original rule-only FG applied to narrow, explicitly recognized single-role literal slots. No NLI or IG. |
| RAG-BGE+IG+FG | Same FG; original rule-only IG with synthetic contextual text schema and min_field_relevance=0. Hard write/scope/provenance/freshness checks retained. No NLI cutoff. |
| RAG-BGE+Soft-NLI | Same base retrieval; store all eligible literal chunks, compute attribution metadata, softly rerank instead of rejecting. No IG/FG/OG. |
| TriGate-RAG-Soft | Revised IG and same FG plus soft NLI ranking and original rules-only OG eligibility/disclosure. No weighted semantic OG cutoff. |

Base score: 0.65 rescaled dense cosine + 0.35 normalized BM25, unchanged from the old control. Soft score: 0.85 * base + 0.15 * attribution support. Support = 0.5 + 0.5 * (p_self - max(p_other,p_hyp)); capped at 0.10 for explicit third-party/hypothetical markers. This is a fixed development ranking heuristic, NOT a calibrated ownership probability. All scores stay in [0,1]; no admission decision depends on the NLI score. NLI model predictions alone cannot authorize changes. FG uses the SAME lexical slot evidence in all FG arms, even the final soft arm; original FG handles exact matching slots, corrections, conflicts and retractions. Unrecognized multi-fact or ambiguous source chunks remain unstructured text. Third-party/hypothetical statements may be relevant evidence for legitimate user requests and remain stored, but are not used to mutate a slot when the explicit markers are recognized. No guarantee that the heuristic detects all distractors, resolves all conflicts, or prevents incorrect downstream use. Source chunks are not verified facts. Existing reader receives the same list of chronological source chunks, without structured argument hints or additional attribution metadata in the prompt. If all active chunks fit the budget, soft ranking can have no effect on the returned chronological list; the retrieval_budget report measures this. No new deduplication policy (preserves controlled reference). Original hard OG contextual rules apply in final arm; no weighted OG scoring cutoff. This design does not isolate OG's marginal contribution independently of the combined policy; a fifth new arm with the full combination minus OG would be needed for that comparison. Actual argument schema validation remains the archived scorer's responsibility. In-memory case isolation/policy fixtures are not production authentication, privacy, or safety guarantees. Snapshot logical payload bytes include source metadata and FG sidecars, not physical storage or embedding cache bytes. All methods have the same top_k, 1200-character source chunking, 8000-character context limit, saved tool routes, and original shared GPT reader/scorer. Encoder operations have cost even though generative memory calls are zero.

## Install and test (PowerShell)

Run from the existing project root, after the previous run is stopped:

```powershell
$zip = "$env:USERPROFILE\Downloads\TriGate_RAG_Soft_Controls_v1.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_rag_soft_controls -v
```

24 new tests. See `validation_rag_soft_controls.txt` for combined regression output. No model or API calls in tests.

```powershell
$env:TRIGATE_SLM_DEVICE = "cuda"
$env:TRIGATE_SLM_FP16 = "1"
$env:TRIGATE_SLM_EMBED_BATCH = "4"
$env:TRIGATE_SLM_PROGRESS = "1"
$env:TRIGATE_RAG_OFFLINE = "1"
python -u -m evaluation.phase2.smoke_rag_soft_controls --execute --output results/rag_soft_smoke.json
```

The smoke test uses actual cached encoders without OpenAI calls. It tests retained source text, not reader correctness or production safety. Soft NLI retains all four toy messages. FG arms suppress the explicitly superseded source but retain third-party/hypothetical evidence; this is deliberate non-destructive source memory, not a verified user fact. If offline cache unavailable, set `TRIGATE_RAG_OFFLINE=0` only to recover the matching weights.

## Pilot: exactly the same 20 development cases

Set explicit paths (the earlier `$outRag` was empty). Use the previous NORMAL run, never `C:\oracle`.

```powershell
$baseline = "C:\Users\padol\AppData\Local\TriGate\results\phase2_hybrid_v42_all372\20261212T000156Z_6d407240"
$reference = "C:\normal"
$outSoft = Join-Path $env:LOCALAPPDATA ("TriGate\results\rag_soft_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Force $outSoft | Out-Null
$softCommon = @("--baseline-run", $baseline, "--reference-run", $reference, "--mem2act-root", "..\Mem2ActBench", "--limit", "20")
python -m evaluation.phase2.run_rag_soft_controls @softCommon --output "$outSoft\normal"
```

Dry run verifies exact archived runner/dependency hashes, original dataset audit, reference source hashes, route rows, case/repeat IDs, label consistency, reader/context settings, and completed raw control coverage. It reads prior encoder metadata and reports archived settings. Model revisions are pinned from the reference metadata for actual execution, if available. The runtime checks encoder device/precision/batch and model revision against the archived metadata before processing cases. If previous settings differ, use the archived settings rather than disabling checks. Missing encoder metadata is reported as unverified, not assumed identical. Do not edit the saved manifests or bypass mismatches. Output paths must be new; the dry run does not create the run directory. No automatic resume. No old baselines are rerun; reader calls still cost tokens.

```powershell
python -u -m evaluation.phase2.run_rag_soft_controls @softCommon --output "$outSoft\normal" --execute
python -m evaluation.phase2.compare_rag_soft_controls --run "$outSoft\normal" --reference-run $reference --baseline-run $baseline --output "$outSoft\diagnostics"
Import-Csv "$outSoft\diagnostics\matched_comparison.csv" | Select-Object arm,matched_queries,task_success,parameter_f1,tool_selection_correct,retrieval_ms | Format-Table -AutoSize
Import-Csv "$outSoft\diagnostics\paired_gate_effects.csv" | Format-List
Import-Csv "$outSoft\diagnostics\stage_summary.csv" | Format-List
Import-Csv "$outSoft\diagnostics\retrieval_budget.csv" | Format-Table -AutoSize
```

`matched_comparison.csv` is the primary five-arm common completed-query intersection (old raw RAG + four new arms). `all_architectures_matched.csv` contains the intersection across the old controls, new arms and any supplied original baseline arms; this may be 19 rather than 20 because some external baselines had incomplete coverage. `paired_gate_effects.csv` has paired win/loss/tie counts, not necessarily identical denominators across pairs. Final combined contrasts cannot isolate OG alone. `stage_summary.csv`/`stage_literal_recall.csv` report literal coverage (not official argument F1, correct binding or entailment). `retrieval_budget.csv` reports how often soft ranking had an opportunity to change selected chunks. Results are not held-out; the 20 cases were inspected repeatedly. Do not tune thresholds on the 372-case benchmark or treat these as publication-ready generalization. After the pilot, select/freeze a method using development evidence, define fresh data and evaluate corrections, distractors, unsafe reuse, actual cost and paired accuracy on an independent test. No claims of improved accuracy until observed.
