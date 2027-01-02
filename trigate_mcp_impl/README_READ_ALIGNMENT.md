# TriGate-EK: read-only semantic field alignment repair

This is a targeted replacement patch for the **permissive TriGate-EK** package. It preserves the existing entity/key storage identity and all three gate weights, thresholds and write/reconciliation policies. It does not implement a new tool-independent storage system. It adds a conservative read-only fallback when a selected tool field has no exact stored key. Both TriGate-EK and Structured-EKV use the same adapter and fallback. The Structured-EKV unweighted gate policy is unchanged. The 10-tool extraction limit, shared router, final reader, original Phase 1 gates and external adapters are unchanged.

## Changed files

- `evaluation/phase2/ek_semantic_keys.py`: `read_bindings` proposes read-time associations to immutable, historically observed schema anchors with a stored key. The existing write-time mapping is unchanged.
- `evaluation/phase2/ek_adapter.py`: applies exact-key and fallback bindings before eligible-entity discovery, then passes the same bindings to the Output Gate. Logs `query_field_alignment` and `retrieval_eligibility` in query audits.
- `trigate_ek/engine.py`: supports host-approved ephemeral field bindings in `_field_index`, `_eligible_entities`, `valid_read`, and `output_gate`. Policy is checked against the actual target tool and field; memory remains stored under its original key. No change to the weighted gate scores or reconciliation rules.
- `evaluation/phase2/run_phase2.py`: records the retrieval policy and code hashes in the manifest. Based on the permissive runner supporting `development` and `heldout` splits, not the optional `all372` runner patch.
- `evaluation/phase2/ek_audit_review.py`: includes query-time proposals in the mapping-review worksheet.
- `evaluation/phase2/test_ek_read_alignment.py`: 15 offline regression tests (one contains subtests for both arms).
- `evaluation/phase2/run_ek_alignment_smoke.py`: opt-in live test with two disjoint single-tool shortlists and different schema constraints.

## Fallback semantics and boundaries

For each field of a currently selected tool: if its exact key exists in the current applicable scope, preserve that key, even if the slot is inactive, unresolved, or otherwise not reusable. Otherwise score compatible immutable schema anchors whose keys actually exist in memory. Only scalar fields with the same JSON type, context/argument status, source policy and format/encoding are considered. Require mutual field-name support, meaningful lexical role evidence and no obvious opposed roles; complex, referenced and compositional schemas remain exact-only. Different scalar constraints may be accepted for an association, but the remembered value must pass the actual target schema at read time. Require a rescaled cosine similarity of 0.90 and margin of 0.04 over another candidate key (these are conservative heuristic development settings, not calibrated probabilities). Reject aliases when the same source key would ground two different target fields. No hand-curated benchmark mappings, hidden gold, or target labels are used. The adapter considers only current routed tools for retrieval and previously observed field anchors for associations. No extra chat completion is needed; embedding operations can add cost and are accounted for by the existing counters/timing.

The alias changes only lookup, not the underlying memory, original scope, entity, evidence, or canonical server schema. A source slot's higher-priority conflicts remain blocked. The actual target field's validation, permissions, provenance and lifecycle checks still apply. The original entity resolution and OG threshold run after binding. A unique high-scoring schema association can still be wrong; measure mapping precision and false admissions, and inspect abstentions. If a tool has an exact stored key for any applicable entity, fallback for that field is disabled for all entities (deliberately conservative). Different semantic keys with genuinely conflicting facts are not globally reconciled. This is NOT a general solution to all cross-tool memory fragmentation. It cannot recover an omitted historical fact, fix incorrect extraction, solve query router misses or ensure correctness of the downstream reader. Unrelated or inadequately described fields remain unmatched. The tests use scripted LLM responses and synthetic embeddings, not live model behavior.

## Install and verify (Windows PowerShell)

Stop the old run and preserve its results. From the existing activated environment:

```powershell
cd "$env:USERPROFILE\OneDrive\Desktop\Trigate\trigate_mcp_impl"
$backup = Join-Path $env:LOCALAPPDATA ("TriGate\backup_read_alignment_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Force $backup | Out-Null
Copy-Item .\evaluation\phase2 -Destination (Join-Path $backup "phase2") -Recurse
Copy-Item .\trigate_ek -Destination (Join-Path $backup "trigate_ek") -Recurse
Expand-Archive "$env:USERPROFILE\Downloads\TriGate_EK_Read_Alignment_Patch.zip" -DestinationPath . -Force
python -m unittest evaluation.phase2.test_entity_phase2 evaluation.phase2.test_ek_adapter evaluation.phase2.test_ek_runner_contract evaluation.phase2.test_ek_permissive evaluation.phase2.test_ek_read_alignment -v
python -u -m evaluation.phase2.run_ek_alignment_smoke --ek-policy permissive --execute
```

Expected offline test count: 91 (76 previous + 15 new); expected LIVE smoke flags: `direct_exact_match: true` and `query_alignment_used: true`. The live smoke has NOT been executed in the patch-building environment. If either flag is false, inspect the audit on this synthetic example instead of changing settings on the held-out dataset. The existing single-tool smoke remains useful for explicit correction but does not exercise this repair.

## Preserve the evaluation boundary

This is a material retrieval protocol change. Do not pool the old held-out results with the repaired run. At least seven additional held-out case IDs were viewed (qa_018, qa_019, qa_020, qa_021, qa_022, qa_023, qa_025). A new final test set must also exclude any other cases that were attempted/exposed. The exact remaining count is unknown. If all seven are among the prior 350 test cases, the new maximum is 343 before any further exclusions. Collect IDs from the paused run's actual logs and pass repeatable `--exclude-case-id` arguments. The existing split code also excludes identical normalized conversation histories; check partial overlaps separately. Do not use the entire planned manifest list as evidence every case was actually attempted.

```powershell
$previous = Get-ChildItem "$env:LOCALAPPDATA\TriGate\results\phase2_ek_final_top10\heldout" -Directory |
    Sort-Object CreationTime -Descending | Select-Object -First 1
$exposed = @("qa_018","qa_019","qa_020","qa_021","qa_022","qa_023","qa_025")
foreach ($file in @("routing.jsonl", "cases.jsonl", "queries.jsonl", "gate_audit.jsonl")) {
    $path = Join-Path $previous.FullName $file
    if (Test-Path $path) {
        $exposed += @(Get-Content $path | ForEach-Object {
            try { ($_ | ConvertFrom-Json -ErrorAction Stop).case_id } catch { Write-Warning "Check truncated JSONL line manually" }
        })
    }
}
$exposed = @($exposed | Where-Object { $_ -match '^qa_\d+$' } | Sort-Object -Unique)
# Add IDs from any other exposed run or manual label inspection as necessary.
$exclude = @($exposed | ForEach-Object { "--exclude-case-id"; $_ })
$exposed | Set-Content "$env:LOCALAPPDATA\TriGate\excluded_read_alignment_ids.txt"
```

Run a small comparison on development data only (no held-out tuning):

```powershell
$common = @(
  "--mem2act-root", "..\Mem2ActBench",
  "--phase1-module", "phase1_unified_v2",
  "--model", "gpt-4.1-mini", "--embedding-model", "text-embedding-3-small",
  "--router-model", "gpt-4.1-mini", "--route-candidates", "30", "--route-k", "10", "--route-history", "3",
  "--ig-threshold", "0.60", "--ek-policy", "permissive", "--top-k", "10", "--repeats", "1", "--seed", "42",
  "--allow-rejected", "--audit", "--continue-on-error"
)
python -u -m evaluation.phase2.run_phase2 @common @exclude `
  --arms Structured-EKV TriGate-EK --split development --limit-per-dataset 3 `
  --output "$env:LOCALAPPDATA\TriGate\results\phase2_ek_read_alignment_dev" --execute
```

Review mappings and admissions independently using `ek_audit_review`, verify previously exposed cases and new cases in split metadata, and freeze before a fresh held-out run. Use a dry run first:

```powershell
python -m evaluation.phase2.run_phase2 @common @exclude `
  --arms Full-history Structured-KV Structured-EKV Mem0 Graphiti MemOS TriGate-EK --split heldout
```

After validation, the same command with `-u` after `python`, `--execute`, and a new `--output` directory runs the new held-out evaluation. Docker/native services and API credentials must be restored as before. Do not assume improved accuracy or fewer tokens until measured.

## Verification

The original 76 regression tests plus 15 synthetic read-alignment tests passed with the recovered core models/embeddings from the prior package. The real runner contract test uses mocked reader, router and dataset dependencies. The existing Windows installation, live APIs, exact held-out diagnoses and accuracy improvements have not been independently verified. `validation_read_alignment.txt` contains the test output.
