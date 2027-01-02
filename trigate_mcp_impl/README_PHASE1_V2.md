# TriGate-MCP | Phase 1 Unified v2

Development evaluation only. This additive release preserves `phase1_unified.py`, `phase1_unified_threshold.py`, existing results and the original gate implementation. It reuses the installed `evaluation/phase1_compare_v3.py`, `phase1b_cases.py`, `phase1_registry.py`, `trigate`, `core.config` and `experiment`. No new Python packages beyond the existing environment are required.

## Why v2

The 0.60 smoke trace showed three explicit corrections classified as `new`: destination Helsinki → Toronto (two tool registry configurations), and hotel guest count 7 → 3. The existing Forget Gate correctly treats an unverified conflict conservatively; it deactivated those records instead of replacing them. A fourth failed W-Key checkpoint contained the correct arguments but an incomplete reader envelope.

V2 implements:

- A stronger extraction prompt distinguishing new facts, explicit supersession, hypothetical alternatives, ambiguous conflicts, and unchanged historical facts. Each candidate must quote the current message, not a prior one.
- A separate evidence-review model call on potential corrections, conflicts, multiple candidates, or ambiguity/ownership cues. It verifies the supplied key/value and labels it `new`, `correction`, `ambiguous`, or `drop`. Cues trigger review, not authorization. The review cannot invent new keys or values. `--verify-all-mapped` optionally reviews every mapped assertion. Review is shared across TriGate arms and charged in the attributed token/call/latency measurements. This is still model-based evidence checking, not a formal semantic proof.
- Strict, identical JSON-schema reader envelopes for all six methods. The wire representation uses scalar name/value pairs, decoded to the usual argument object. Duplicate keys are recorded as malformed; missing/incorrect arguments are still scored against schemas and gold. The scorer retains `task_success` and adds `strict_task_success`, requiring correct missing-field clarification when appropriate. Models can still choose the wrong tool or values. A provider refusal/error that prevents parsing a response can fail a run; it is not silently treated as success.
- A bounded, per-arm/per-conversation exact-text embedding LRU, default 4,096 entries, with logical requests, API requests, hits, misses, and estimated cache payload bytes. No shared cross-arm warming. Use `--no-embedding-cache` for an explicit cold/no-persistent-cache ablation. Mem0 internals remain uninstrumented.
- Versioned extraction traces with a complete manifest/task hash check. `--replay-extractions` avoids re-generating candidates during threshold sweeps. All original extraction/review costs are still attributed to the simulated standalone methods, so cycle latency under replay is an attributed cost, not measured wall-clock replay time. The reader and embeddings still run live, so this does not remove all provider variability.
- `--suite stress`: eight additional synthetic conversations (16 checkpoints per method) covering other-person facts, hypothetical changes, explicit updates, and negated alternatives. Keep these results separate from the original smoke and held-out work.
- `paired_efficiency.csv`: memory/context/token/latency comparisons on matched checkpoints and separately on checkpoints where both methods achieve strict task success. This avoids interpreting low memory from failed tasks as a meaningful efficiency advantage. Report the subset denominator, and note selection bias; this is a diagnostic, not a causal estimate.

The Input/Forget/Output Gate implementations and hard validation are unchanged. `--ig-threshold` controls only the IG threshold; no blanket latest-value-wins policy is introduced. Required-field protection and broader gate redesign remain separate ablations. Tool schemas and mock scoring are still scalar-only; actual MCP execution, provider state and physical memory measurements remain outside Phase 1 v2. The extractor may still miss or misclassify a candidate; the second model call is not guaranteed to correct it.

## Install and run on Windows PowerShell

Extract the ZIP inside your existing `trigate_mcp_impl` folder, preserving `evaluation/`. It adds four new Python files and this README. Do not overwrite any old files. With your existing virtual environment active:

```powershell
cd "C:\Users\padol\OneDrive\Desktop\Trigate\trigate_mcp_impl"
Test-Path .\evaluation\phase1_unified_v2.py
python -m unittest discover -s evaluation -p "test_phase1_v2.py" -v
python evaluation/phase1_unified_v2.py --suite smoke --ig-threshold 0.60
```

The last command is a dry run (48 extraction calls, at most 48 additional review calls, 72 final-reader calls, plus native Mem0 calls and embeddings when executed). First validate the fixes at the same 0.60 threshold as v1:

```powershell
python evaluation/phase1_unified_v2.py --suite smoke --ig-threshold 0.60 --execute --audit --output results/phase1/v2_threshold_060
```

Next capture the completed v2 run folder. The following selects the newest manifest under the specified 0.60 directory, checks the run completed, and obtains its directory path. Do not select an older or failed run.

```powershell
$m = Get-ChildItem .\results\phase1\v2_threshold_060 -Recurse -Filter manifest.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $m) { throw "No v2 0.60 run found" }
if ((Get-Content $m.FullName -Raw | ConvertFrom-Json).status -ne 'complete') { throw "The latest run did not complete" }
$trace = $m.Directory.FullName
python evaluation/phase1_unified_v2.py --suite smoke --ig-threshold 0.50 --replay-extractions "$trace" --execute --audit --output results/phase1/v2_threshold_050
```

Optionally run 0.70 with that same v2 trace and settings. Do not mix v1 and v2 thresholds as a single controlled sweep because the reader and extractor protocols changed.

```powershell
python evaluation/phase1_unified_v2.py --suite smoke --ig-threshold 0.70 --replay-extractions "$trace" --execute --audit --output results/phase1/v2_threshold_070
python evaluation/phase1_unified_v2.py --suite stress --ig-threshold 0.60 --execute --audit --output results/phase1/v2_stress_060
```

The stress suite uses new cases, so it requires its own trace. Use a completed stress trace if comparing stress thresholds. The full default `--suite all` is still the original 130 configuration pairs, 815 checkpoints and 4,890 final-reader calls; it does NOT include the separate stress suite. Do not run all until the two smoke runs and stress results have been reviewed. For later execution, keep the same seed, repeat count, model, registry, and review setting when replaying a trace; the runner rejects mismatches. Each run writes to a unique timestamped folder. An API key is read from the environment or requested via hidden input; no key is written to results.

## Output files and interpretation

- `manifest.json`: run status, protocol versions, threshold, dataset/registry digest, trace source/hash, cache configuration.
- `extractions.jsonl`: original extraction, reviewed candidates, rejected evidence, review decisions, combined LLM usage and timing. Inspect the three original correction cases for `effective_verdict=correction` and then `FG Replace` in the gate audit.
- `audit.jsonl`: gate decisions, raw strict reader responses, normalized reader objects and memory contexts (with `--audit`).
- `queries.csv`, `queries.jsonl`, `summary.csv`: standard metrics plus strict task success, review costs, cache statistics.
- `paired_efficiency.csv`: matched all-checkpoint and joint-strict-success comparison subsets, per-metric counts and relative reductions. Negative reductions mean higher consumption for TriGate.
- `native_storage.jsonl`: Mem0 native file bytes, not directly comparable to logical TriGate record sizes.

For the memory study, report task success and precision together with `reader_memory_context_bytes`, `serialized_records_bytes`, `reader_input_tokens`, `known_llm_input_tokens_since_query`, and cache payload sizes. Only compare known total token costs; Mem0 internal tokens remain unknown. Neither context bytes nor serialized record bytes nor estimated vector payload bytes are process RAM. Keep the original 0.60/0.70 v1 results as diagnostics, not final benchmark evidence.

## Validation and limitations

Compiled all four files. Ran 18 new offline regression tests and the original 11 offline tests successfully. Verified dry-run planning for smoke, stress and all. Tests exercise extraction/reader protocol with mocked model replies, source-quote rejection, correction vs ambiguity, cache accounting, matched memory savings, and replay compatibility. No live OpenAI/Mem0 calls or real local MCP-engine integration were executed in this environment. Run the smoke experiment locally before drawing conclusions.
