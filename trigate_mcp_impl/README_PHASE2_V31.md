# Experimental TriGate-SLM v3.1 under Phase 2

This is an **additive experimental variant**, not a modification of the active 372-case
v3 run or of the phase3 Git checkout. It requires the previously installed
`trigate_slm_v3_phase2_local.zip` bridge and the unchanged Phase 2 replay evaluator.

## Changes

- Uses the actual native Phase 3 `TriGateSlmExtractor`, fused BGE-M3 / GLiNER / NLI
  pipeline, and gate engine as before. A read-only extraction hook records only
  NLI-accepted clauses and supporting literal spans.
- Adds a separate, case-local typed observation store behind the original IG and FG.
  It preserves exact numeric / number-word / ISO-date / high-confidence label/code
  evidence. Additional conservative negative/third-party/hypothetical filters apply.
  The native v3 store and its policy are unchanged.
- Uses stable, anchored role/domain/entity identities. An explicit correction cue can
  reconcile a uniquely anchored, previously known role without a new generative call;
  conflicting unverified values are quarantined by FG. Generic unanchored role values
  are separately identified rather than automatically treated as corrections.
- At query time, aligns valid observed values to fields of the exact same Phase 2
  shortlist, using explicit role match or high BGE similarity, argument schema/policy
  validation, entity/domain checks, unresolved-conflict checks and bidirectional
  ambiguity rejection.
- Fills **missing reader context hints only** (no post-reader argument repair,
  no overwrite of existing native hints). At most 3 extra hints per tool and 12
  across the shortlist. It does not expose the raw observation store to the reader.
- Keeps source evidence and extra record counts/bytes in the per-case metrics and
  observation decisions in gate_audit.jsonl during replay.
- No generative LLM calls in the memory worker. Additional local BGE embedding
  inference and storage are expected; the sidecar is not a storage-reduction claim.

This is a deliberately conservative first implementation. It will not fix arbitrary
nested arguments, incorrect native hints or every unanchored value. Both performance
and precision need real-model testing. Do not claim the additional sidecar as part of
the original v3 architecture.

## Install

From the Phase 2 PowerShell terminal:

~~~powershell
cd C:\Users\padol\OneDrive\Desktop\Trigate\trigate_mcp_impl
Expand-Archive -LiteralPath "$HOME\Downloads\trigate_slm_v31_delayed_binding.zip" -DestinationPath .
~~~

The archive contains only new files, so extracting it does not affect the currently
running v3 worker. **Wait until the running v3 evaluation completes** before launching
the real-model v3.1 worker on your 4 GB GPU; concurrent models may exhaust VRAM.

## Offline real-encoder smoke

~~~powershell
$env:TRIGATE_PHASE3_ROOT = (Resolve-Path ..\trigate_phase3).Path
$env:TRIGATE_V3_EMBED_DEVICE = "cuda"
$env:TRIGATE_V3_NLI_DEVICE = "cpu"
$env:TRIGATE_V3_GLINER_DEVICE = "cpu"
$env:TRIGATE_V3_EMBED_BATCH = "2"

python -u -m evaluation.phase2.phase3_v31_bridge
~~~

Expected target hint on the toy fixture is destination=Paris and travelers=3.
The script prints PASS only if both are retrieved. If it prints NOT YET, do not
launch hundreds of cases; inspect the printed observations and gates first.
No OpenAI calls in this smoke. Model downloads may still be necessary.

## Reuse completed v3 routing traces

The new launcher requires a fully completed single-arm v3 baseline produced by
run_slm_phase2_local or run_slm_phase2_all, and calls your existing
run_slm_phase2.py replay logic. It checks the exact original evaluator hashes,
registry/data audit, event alignment and gold labels offline; no old predictions,
expected tools or gold values are supplied to the memory worker.
Routing is replayed from the original run, so **there are no new router LLM or
router embedding API calls**; the original common reader still makes one API
call per query. The original accounting includes attributed historical route costs.
The new output arm label is TriGate-SLM-v3.1.

~~~powershell
$baselineRun = (Get-ChildItem .\results\phase2_slm_v3_372 -Directory |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1).FullName

(Get-Content "$baselineRun\manifest.json" -Raw | ConvertFrom-Json).status

python -u -m evaluation.phase2.run_slm_phase2_v31_replay `
    --baseline-run $baselineRun `
    --mem2act-root ..\Mem2ActBench `
    --output results\phase2_slm_v31_paired
~~~

Verify that the manifest status is complete and the dry-run plan matches the intended
cohort. If your baseline used an explicit registry argument, supply the same
`--mem2act-registry`. Add `--execute` to run. Keep the new output directory absent until
execution; the archived replay runner creates a new directory and refuses to overwrite it.

The development-only `--limit` option in the original replay selects the first N archived
cases. This is fine for checking software mechanics, but the first N are not necessarily
the author-defined development split. Do not tune the experiment on the held-out cohort.

For a short engineering pilot use a separate output directory, add `--limit 5 --execute`,
and do not mix those numbers into the final table. This run writes audit traces containing
benchmark text and values to your local results folder.

## Paired comparison after both runs complete

~~~powershell
python -m evaluation.phase2.compare_slm_v3_v31 `
    --old $baselineRun `
    --new results\phase2_slm_v31_paired
~~~

The script verifies identical query event IDs, gold labels and shortlist order, then
reports mean paired deltas and case-cluster bootstrap confidence intervals. For paper
claims, do not treat the 372-case replay as an untouched held-out evaluation because
prior v3 failures informed the v3.1 design. Use genuinely unseen tests to confirm gains.
Reader calls may still vary despite identical model/temperature; no claim of bit-identical
reader output is made.

## Validation

Syntax checked all supplied Python files. Tested real Phase 3 extractor and gate logic
using test encoder/BM25 doubles. Tested typed traveler preservation (5), explicit same-role
correction (3), third-party rejection, unresolved-conflict quarantine, missing
schema-valid hint insertion, combined storage metrics, independent case isolation and
a persistent subprocess using the existing Phase 2 SLMAdapter. No live CUDA models,
OpenAI calls, real benchmark scores or end-to-end historical replay were executed here.
