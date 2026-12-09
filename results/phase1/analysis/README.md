# Phase 1 Unified V2: reproducible results and publication figures

This package contains only the finalized **V2 experimental protocol**. Four completed source runs are included: `smoke_050`, `smoke_060`, `smoke_070` and `stress_060`. The duplicated stress upload was included once. The original V1 results and the single-query v3 pilot are excluded. All figures are descriptive development evidence; the full `all` run is not yet supplied. The three smoke runs have matching extraction trace hashes.

## Installation and full suite

Extract the ZIP into `trigate_mcp_impl` so `evaluation/generate_phase1_figures.py` and `results/phase1/analysis/` are placed beside the existing code. No gate or experiment runner is replaced. Activate the existing environment, and run these PowerShell commands from `trigate_mcp_impl`:

```powershell
python -m pip install pandas matplotlib numpy
python -m unittest discover -s tests -v
python -m unittest discover -s evaluation -p "test_phase1_v2.py" -v
python evaluation/phase1_unified_v2.py --suite all --ig-threshold 0.60 --tool-counts 1 5 10 20
```

The default full-suite dry run plans 130 conversation configurations, 3,715 primary extraction calls, up to 3,715 conditional verification calls, 4,890 final-reader calls and additional embedding and Mem0 internal calls. It costs no API credits. The next command is billable; enter credentials locally only if prompted. The full suite does not include the standalone stress suite.

```powershell
python evaluation/phase1_unified_v2.py --suite all --ig-threshold 0.60 --tool-counts 1 5 10 20 --execute --audit --output results/phase1/v2_final
```

Do not add `--limit` to the full run. Keep code/configuration fixed and preserve existing results. A failed or interrupted run is not a complete run; this script refuses manifests that are not complete. The reporting script makes no model or embedding API calls.

## Import the completed full run and generate all figures

```powershell
$full = Get-ChildItem .\results\phase1\v2_final -Recurse -Filter manifest.json | Where-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).status -eq 'complete' } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $full) { throw 'No completed full V2 run found' }
python evaluation/generate_phase1_figures.py --import-run "unified_060=$($full.Directory.FullName)" --focus unified_060 --require-full
```

The report imports a portable copy of the query data, task manifest, summary, paired-efficiency results and native disk diagnostic (when present), plus compact counts derived from the audit. It preserves hashes of the original files and removes local manifest paths. Full original audit/extraction JSONL and native database files remain in the local original run folder; keep them for reproducibility, do not delete them. The original three bundled runs retain their synthetic logs except for redacted machine-local paths in manifests; the added 0.70 run uses a compact import with source hashes and gate-decision counts. Run labels cannot be reused for different data; use a new label for another repeat. The script verifies the V2 protocol, task digest, expected query coverage for every arm, strict scoring fields, shared ground truth, unique query keys, and replay hash if applicable. `--require-full` prevents a preliminary smoke-only report from being mistaken for a full report.

The V2 0.70 smoke run is already included; do not rerun it solely to generate the threshold plot.

Reproduce reports at any time using `python evaluation/generate_phase1_figures.py`. The default focus becomes the full suite once imported. Use `--focus stress_060` for a separate stress-focused set, or `--output results/phase1/analysis_stress` to avoid replacing the primary report. `--require-full` checks for a complete all-suite run without a limit, not an independently held-out test.

## Outputs

- `REPORT.md`: combined strict-success table, per-run metrics, paired context table and figure links.
- `figures/`: numbered publication-format PNG (300 dpi) and vector PDF figures. Conversation-length sweep is only emitted when observed; no extrapolation beyond data.
- `tables/combined_results.csv`: per-run, per-arm summaries with counts and micro/macro success.
- `tables/paired_efficiency.csv`: all matched and jointly strict-successful comparisons, with metric-specific paired counts.
- `tables/scenario_results.csv`, `history_length.csv`, `tool_count.csv`, `cross_tool_results.csv`, `threshold_comparison.csv`: controlled subgroup results.
- `tables/error_counts.csv`, `failed_checkpoints.csv`, `gate_decision_counts.csv`, `mem0_native_storage.csv`: diagnostic tables.
- `latex/paper_tables.tex`: Overleaf tables (requires `booktabs`).
- `provenance.json` and `tables/run_manifest.csv`: run metadata, observed sizes, input hashes.

Metrics use strict task success throughout; ordinary success is retained in CSV for transparency. Parameter recall equals the runner's parameter accuracy; no imputation of missing measurements. Paired savings are ratios of means on matched checkpoint keys. Do not treat smaller context as physical memory savings or claim that Mem0's unknown internal tokens are zero. Full-history and Mem0 results changing between runs are not threshold effects. The full experiment is still synthetic development data, not a held-out test. The stress failure and the rule-only baseline remain important even when they weaken a favorable conclusion.

## Git publication

From `trigate_mcp_impl`, check the actual branch and worktree before staging. The branch name previously discussed is `phase-one-testing`; verify it exists locally or remotely. Do not switch a dirty worktree without reviewing your changes.

```powershell
git status -sb
git branch -a
# If not already on the intended existing branch:
git switch phase-one-testing
git branch --show-current
# Review paths, then stage only the report and its generator:
git add -- evaluation/generate_phase1_figures.py results/phase1/analysis
git diff --cached --stat
git diff --cached --name-only
git commit -m "Add Phase 1 V2 unified evaluation results and reproducible figures"
git push -u origin phase-one-testing
```

If the branch has a different actual name, use that name for both switch and push. If the results directory is ignored, verify with `git check-ignore -v results/phase1/analysis/REPORT.md`; after reviewing the snapshot contents, use `git add -f -- results/phase1/analysis` to stage just that intended output directory. Never force-add native state folders, API keys, `.env`, or other unrelated files. Stage intentional gate/config changes separately after reviewing their diffs. No GitHub mutation was performed in producing this package.
