# TriGate-SLM-P2 v7 — evidence-only recall experiment

Additive development variant, installed alongside the working v6 consolidated backend. No existing v6 Python files, Phase 2 runner, scorer, gate equations, encoder weights, schema-binding code, routing traces, baseline results, or dataset are overwritten. It is not an exact reconstruction of original Phase 3 v3.

## Why this experiment

On the 20-case v6 development pilot, mean literal coverage was history 76.17%, attributed/proposal clauses 50.17%, structured proposals 30.17%, active memory 28.50%, reader context 18.50%, target tool hints 10%. These averages are not strictly nested, not causal attribution and not argument F1. The code required high NLI self support for unbound notes and zero binding rejections to retain linked clauses. This variant isolates evidence retention from structured binding, rather than forcing uncertain values into slots.

## Changes

- Structured attribution and binding thresholds remain unchanged. Explicit third-party/hypothetical, negative and update cues are excluded from the new evidence-only recovery path. The competing NLI margin remains 0.15. Ambiguous unanchored clauses or a direct self/task request with self score >=0.25 and no dominating competing NLI may be retained as **ownership_uncertain supporting text**, not validated user facts. These are development heuristics, not calibrated probabilities.
- Accepted unbound clauses of at least two words can enter a synthetic contextual-field note through the original IG and OG, without the extra 0.75 self threshold. Conflicting multi-value binding rejections are excluded. Partial-binding clauses are retained only when every proposed structured link was admitted/reconciled, rejection reasons are missing or ambiguous bindings, and no explicit correction/negation/update marker is present. Unknown fields remain raw evidence; no executable hints are manufactured.
- Original v6 conservative evidence purge on accepted corrections/negation and unresolved structured conflicts is preserved. Retrieval relevance thresholds, entity guards and source budgets are unchanged. Source notes/excerpts are labeled as supporting text, not validated arguments. An unchanged reader might still misuse ambiguous or stale evidence, particularly when a correction or ownership cue is missed. This is not a proof of safe memory behavior.
- Case-local memory includes retained evidence in the serialized payload count. Actual RAM/disk and model-cache costs remain separate.
- New diagnostic preserves the original literal coverage columns and adds evidence-eligible coverage and source-only clause counts. Diagnostic scripts access gold only post hoc; no gold enters the backend.

## Run in the existing activated Windows environment

Download `TriGate_SLM_Evidence_v7_Additive.zip`. From the project root:

```powershell
$zip = "$env:USERPROFILE\Downloads\TriGate_SLM_Evidence_v7_Additive.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_slm_evidence_v7 -v
python -u -m evaluation.phase2.slm_smoke_v7 --execute --output results/slm_encoder_smoke_v7.json
```

All 12 focused tests passed offline; 58 tests including existing suites passed, and the 36 original backend/attribution/recall tests were separately replayed with the v7 class substituted. All use mock encoders and recovered original gate sources, not real GPU inference. No live accuracy or speed result is claimed. The local gate implementation may differ; check the offline and real-model smoke tests.

Reuse the original verified baseline runner, saved routes, `$common`, `$out`, and GPU environment settings. Do not change reader, tool shortlist, dataset, or gate thresholds. Use a distinct factory and directory:

```powershell
$backend7 = "evaluation.phase2.slm_backend_v7:create_phase2_backend"
python -u -m evaluation.phase2.run_slm_phase2 @common --backend $backend7 --limit 20 --output "$out\pilot_v7" --execute
python -m evaluation.phase2.diagnose_slm_recall_v7 --slm-run "$out\pilot_v7" --baseline-run "$out\pilot_v6" --baseline-label TriGate-SLM-v6 --output "$out\diagnostic_v7_vs_v6"
python -m evaluation.phase2.diagnose_slm_recall_v7 --slm-run "$out\pilot_v7" --baseline-run $baseline --output "$out\diagnostic_v7_vs_baselines"
```

The two diagnostic commands use no API or encoder calls and require new output paths. The runner still logs the arm name TriGate-SLM; the factory and per-case backend metadata identify v7. Compare exact same case/event/repeat identities, saved routes and labels. Review literal reader coverage, wrong-tool cases, task success, F1, correction safety and payload cost. Because these cases informed design, treat them as development only. Do not launch 372 or claim benchmark superiority based on these tests. Select genuinely untouched evaluation conversations after freezing the method.
