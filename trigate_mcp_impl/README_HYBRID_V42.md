# TriGate-EK Hybrid V4.2 — final development candidate

This additive patch starts from the supplied V4.1 adapter and the V4 offline runner. It uses the original TriGateEK engine and leaves the original project modules untouched. No new architecture or gate equations were introduced. The new runner and its result directory have distinct names. Do not overwrite or resume an older experiment with this version.

## What changed

- Exact, case-sensitive identifier matching permits a sentence-ending period without allowing partial identifiers or dot/hyphen continuations.
- For tools with a single unambiguous scalar identity field, explicitly listed object IDs become stable typed identities (`atomic:` + canonical JSON `[tool, field, value]`). Reordering a list or model proposals does not swap identities. Literal references to a known object can link associated attributes in the same or an earlier-observed message. Named task identities can retain mutable reference IDs for normal FG correction. No manual benchmark-specific tool or field dictionary is used.
- Multiple fields with competing values are not zipped by position. Unproven sibling attributes are withheld rather than copied into every alternative. Separate explicitly anchored task clauses remain eligible. Non-identifier alternatives from explicit enumeration are event-local.
- The final guard checks known explicit entity references before OG/top-k truncation. It rejects a different object, multiple named objects for a single-object call, and an explicitly named object with no eligible bundle. It does not expose the local identity index to the reader.
- The original duration grammar and schema unit detection are reused. A clipped quote can recover its literal governing duration phrase; the enclosing clause is checked for negation, uncertainty, alternatives and date/start/offset cues. Explicit standalone amount/unit replies are supported. Bare "next week" is not automatically seven days. No guessed calendar dates.
- The binder prompt uses a typed-value placeholder, instructs the model not to emit unsupported nulls and asks for evidence-backed entity anchors. Schema failures and source failures are separately counted. Full rejected proposals and reasons are captured in the audit when `--audit` is enabled.
- A new `entity_pool` stage isolates entity assignment loss from normalization and IG/FG loss. Offline gold coverage is computed only after prediction. `entity_pool_same_bundle` measures complete same-entity coverage before admission/reconciliation; `normalized_pool_all_values` alone does not establish a valid bundle.
- Batch/lazy extraction, open facts, query-time schema-guided binding, shared 50-to-20 routing, real IG/FG/OG and top-3 bundle ranking are retained from V4. There is no reduction to gate thresholds.

## Files and prerequisites

Copy the ZIP contents into the root of an existing **development copy** of `trigate_mcp_impl` (the directory containing `evaluation`, `core`, and `trigate_ek`). No V4.1 installation is required first. Existing V4 and V4.1 files do not need to be removed. The package adds:

- `evaluation/phase2/ek_hybrid_v42.py`
- `evaluation/phase2/hybrid_v42_helpers.py`
- `evaluation/phase2/run_hybrid_v42.py`
- `evaluation/phase2/test_hybrid_v42.py`
- This README, test log and checksums.

The original project, dataset loader, tool index, router, reader, Phase 1 module and original duration-evidence engine/adapter are still required; this is not a standalone full repository. Expected SHA-256 values (also checked by the CLI):

```
2a6456b783ef9b43df85bee1b253dfa1ef80095ddc7ccfc71375aadd6721f9f6  trigate_ek/engine.py
c4e4ece0d57c183d2b7572e92e7811ab1da89768bf528c5efbf76f4efc39f6f7  evaluation/phase2/ek_adapter.py
```

Install `pycountry==24.6.1` in the development environment, not in the environment of a running original experiment. Existing project dependencies are unchanged.

## 1. Verify locally (PowerShell)

From the development project root, with its own Python environment active:

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\TriGate_Hybrid_V4_2.zip" -DestinationPath . -Force
python -m pip install pycountry==24.6.1
python -m unittest evaluation.phase2.test_hybrid_v42 -v
python -m evaluation.phase2.run_hybrid_v42 --help
```

Expected: 62 tests in the new module. The attached validation log records 176 passing tests in total (62 V4.2 tests plus 114 original regressions) on Python 3.13.5 with the archived real engine. The runner integration test substitutes scripted LLM/embedding responses and stubs unavailable project-level modules; it checks reader/guard, scoring and token accounting against the real engine. The complete user's Windows/Python 3.12 environment, live OpenAI requests and Mem2ActBench have not been run here.

## 2. Smoke run (same five development cases)

Set your API key securely in this PowerShell session, then:

```powershell
$common = @(
    '--mem2act-root', '..\Mem2ActBench',
    '--split', 'development',
    '--arms', 'Structured-EKV-Hybrid', 'TriGate-EK-Hybrid',
    '--model', 'gpt-4.1-mini',
    '--embedding-model', 'text-embedding-3-small',
    '--router-model', 'gpt-4.1-mini',
    '--route-candidates', '50',
    '--route-k', '20',
    '--route-history', '3',
    '--hybrid-mode', 'batch',
    '--hybrid-batch-size', '8',
    '--hybrid-source-k', '5',
    '--hybrid-source-cap', '24',
    '--hybrid-max-bundles', '3',
    '--ig-threshold', '0.60',
    '--ek-policy', 'permissive',
    '--phase1-module', 'phase1_unified_v2',
    '--repeats', '1', '--seed', '42',
    '--allow-rejected', '--continue-on-error', '--audit',
    '--output', "$env:LOCALAPPDATA\TriGate\results\phase2_hybrid_v42\development"
)
$exclude = @('qa_018','qa_019','qa_020','qa_021','qa_022','qa_023','qa_025') |
    ForEach-Object { '--exclude-case-id'; $_ }

# Dry run: verify planned 5 cases x 2 arms = 10 runs; no model calls.
python -m evaluation.phase2.run_hybrid_v42 @common @exclude --limit-per-dataset 5

# After the dry run succeeds, execute separately.
python -u -m evaluation.phase2.run_hybrid_v42 @common @exclude --limit-per-dataset 5 --execute
```

The permissive EK profile retains IG=.60, FG=.70 and OG=.60. The score-free EKV control retains basic hard checks and its latest-value policy. Do not use `--hybrid-og-zero` except in a separate explicitly labelled ablation. No routing-cost optimization is included in V4.2: it would introduce another confounding change, and write-time routing is still a substantial shared cost.

## 3. Development evaluation and freeze

Check all ten recorded executions, the new `entity_pool` columns, `gate_audit.jsonl` (including `hybrid_rejected_proposals`), `queries.jsonl` and `summary.csv`. Compare the same case IDs. The synthetic regressions do not guarantee that the live extractor will emit the correct candidates. If execution and evidence handling are sound, run all 29 original development cases by omitting `--limit-per-dataset 5`:

```powershell
python -u -m evaluation.phase2.run_hybrid_v42 @common @exclude --execute
```

This intentionally reproduces the original 29-case development split before adding more exposed cases. It is not a fresh held-out benchmark. If comparing batch and lazy or the OG-zero ablation, keep them in separate output directories and label the configurations explicitly. Do not interpret independent extraction runs as a causal gate comparison; fixed-candidate replay remains necessary. Use paired case-level analysis, report execution failures, and measure context, total model tokens and latency, not just accuracy.

For later fresh held-out evaluation, construct a new exclusion set covering **all** previously inspected or used-for-development cases (including the previously analyzed held-out logs), duplicate histories, and any other prior exposure. The original 343-case split is no longer wholly untouched for V4.2. `--allow-fresh-heldout` is an explicit confirmation, not an automatic leakage detector. Do not simply reuse the old held-out command or merge V4.2 rows into an original run.

## Scope and known limitations

This remains an offline research prototype. The source store retains case-local original messages, not a production consent/deletion/tombstone service. Reconstructing memory from selected source evidence can miss lifecycle events. The engine and conservative identity/field heuristics do not prove semantic entailment or handle all unseen identifiers, cross-turn coreference, complex objects, or multiple distinct ID roles. Rejections can reduce recall. The final guard cannot establish production safety. No provider state verification or live MCP execution is claimed. The source-selection and router algorithms were not redesigned; no improvement in live benchmark accuracy, costs, or statistical significance has yet been demonstrated. Audit files contain original benchmark messages and extracted values, so handle them as sensitive research data.
