# Hybrid V4.2 — combined 372-case / seven-arm runner

Additive patch for the installed V4.2 package. Extract the two Python files directly into the existing `trigate_mcp_impl` project, preserving `evaluation/phase2/`. No existing files, engine or adapters are modified. The new module is `evaluation.phase2.run_hybrid_v42_all`.

The seven defaults are Full-history, Structured-KV, Structured-EKV-Hybrid, Mem0, Graphiti, MemOS, TriGate-EK-Hybrid. This replaces the previous EK/EKV pair with the V4.2 hybrid pair. Original EK/EKV remain available only under their original routing restriction. All selected arms share the same measured router trace for each case/repeat. Native systems still require the user's installed dependencies and working services.

`--split all` includes every usable case, including previously inspected development cases. The manifest flags at least 87 directly exposed IDs from earlier supplied logs/development and any exact duplicate histories; extra `--exclude-case-id` entries in all mode only label exposure and do not remove rows. Cases not flagged are not certified untouched. This is a descriptive combined run, not a fresh held-out result. Original development and heldout split behavior is unchanged. The dataset loader still rejects malformed or unlinked cases; `--expected-cases 372` aborts before API calls if the count changes. `--allow-rejected` accepts the existing audited 28 exclusions, not malformed data.

## Verification

From the activated V4.2 project environment:

```powershell
python -m unittest evaluation.phase2.test_hybrid_v42_all evaluation.phase2.test_hybrid_v42 -v
```

The supplied validation log contains 67 passing offline tests (5 new combined-runner tests plus 62 V4.2 tests) using the archived engine. The new runner's dry-run tests use a synthetic 372-case loader, stubbed unavailable project modules, and no live services. Real Mem2ActBench count, API behavior and all-seven-arm compatibility require local verification. The engine/adapter hash checks remain in place. No resume integration is included: do not use the old Phase 2 resume module against this run.

## Full run

```powershell
$common = @(
    '--mem2act-root', '..\Mem2ActBench',
    '--split', 'all',
    '--arms', 'Full-history', 'Structured-KV', 'Structured-EKV-Hybrid', 'Mem0', 'Graphiti', 'MemOS', 'TriGate-EK-Hybrid',
    '--model', 'gpt-4.1-mini', '--embedding-model', 'text-embedding-3-small', '--router-model', 'gpt-4.1-mini',
    '--route-candidates', '50', '--route-k', '20', '--route-history', '3',
    '--hybrid-mode', 'batch', '--hybrid-batch-size', '8', '--hybrid-source-k', '5', '--hybrid-source-cap', '24', '--hybrid-max-bundles', '3',
    '--ig-threshold', '0.60', '--ek-policy', 'permissive', '--phase1-module', 'phase1_unified_v2',
    '--top-k', '10', '--repeats', '1', '--seed', '42', '--allow-rejected', '--continue-on-error', '--audit'
)
$root = "$env:LOCALAPPDATA\TriGate\results\phase2_hybrid_v42_all372"
python -m evaluation.phase2.run_hybrid_v42_all @common --expected-cases 372 --output $root
# Optional (recommended) seven-arm live compatibility smoke, separate from final run:
python -u -m evaluation.phase2.run_hybrid_v42_all @common --expected-cases 5 --limit-per-dataset 5 --output (Join-Path $root 'smoke') --execute
# After verifying the dry run and services, execute all 372:
$logs = "$env:LOCALAPPDATA\TriGate\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs "hybrid_v42_all372_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
python -u -m evaluation.phase2.run_hybrid_v42_all @common --expected-cases 372 --output $root --execute 2>&1 | Tee-Object -FilePath $log
```

Each execute invocation creates a new timestamped run directory. Preserve all failures and audit logs. Check service environment variables without printing passwords or keys. Keep the original held-out run and environment separate. No live MCP provider execution is performed; exact match is offline grounding. Do not treat independent extraction differences as causal gate effects. The `--hybrid-og-zero` option is an explicit ablation only, omitted here.
