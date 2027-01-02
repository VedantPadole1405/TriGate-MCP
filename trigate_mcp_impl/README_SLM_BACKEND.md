# TriGate-SLM Phase 2 — reconstructed encoder backend

This additive package supplies the backend that the earlier Phase 2 replay package was missing. All files are under `evaluation/phase2/` except this README, the suggested requirements and the test log. It does **not** modify your original gate implementations, baseline runner, original adapters, original results, or the installed replay/compare scripts. The factory is `evaluation.phase2.slm_backend:create_phase2_backend`.

**Research qualification:** this is a reconstructed implementation of the architecture specified in `phase3_summary(1).md`, not a recovery of the original Phase 3 v3 Python code. The full v3 source was unavailable. It uses the same specified encoder model families and calls the installed original TriGate gate classes (including `rules_only=True`). It does not establish identical behavior, equal F1, speed, or memory consumption to the prior v3 experiment. Record it as `TriGate-SLM-P2-reconstructed` in the methodology and validate it on independent regression cases before making an equivalence claim.

## Implemented components

| File | Behavior |
| --- | --- |
| `slm_encoders.py` | Actual local `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `urchade/gliner_medium-v2.1`, `BAAI/bge-m3` weights. BGE via SentenceTransformer. Shared weights; case-local text embeddings; shared cache only for public frozen schemas/domain prototypes. |
| `slm_extractor.py` | Deterministic clauses, five NLI hypotheses, third-party/hypothetical rejection, literal enum longest-match, numeric/date spans, schema-labelled GLiNER, literal-offset validation, conservative correction/negation handling. |
| `slm_schema_binding.py` | Zero-shot BGE domain tagging (12 domain prototypes; 1–2 tags); schema and type checks, two-level domain/entity scoped keys, minimal schema projection and descriptor reuse. |
| `slm_memory.py` | Original IG/FG/OG, original MemoryStore, original rule-based GateConfig; scoped keys, current-user-only policy for isolated synthetic cases, explicit correction/retraction, provenance and active notes. |
| `slm_retrieval.py` | P0 unscoped → P1 exact → P2 same-domain → P3 restricted shared-key cross-domain; original OG checks at each tier; conflict abstention; top-six active-only hybrid BGE+BM25 snippets. |
| `slm_backend.py` | Real backend factory, per-case state, metadata/model revisions, source hashes, encoder timing, embedding counters, serialized logical payload bytes. |
| `slm_smoke.py` | Real model smoke, no OpenAI call; first invocation downloads model weights. |
| `test_slm_backend.py` | 15 offline tests using injected encoder fixtures, with actual installed gate classes. |

The original shared Phase 2 router and final reader are reused by the installed replay launcher. This backend does not call a generative LLM during ingestion or memory retrieval. The saved routing trace may contain original router LLM costs, and the common reader still incurs OpenAI API cost. The Phase 3 domain-based Stage-0 router is not used as a second tool selector, because that would make the Phase 2 comparison inconsistent with the original arms. Ingestion and retrieval see the original per-event shortlist; lifecycle checks retain the full catalog.

## Decisions not recoverable from the v3 summary

The exact twelve domain prototypes, NLI hypothesis wording, self/negation thresholds, confidence and field-matching margins, entity anchors, note policy and shared-field allowlist were not provided. They are implemented as conservative explicit development choices and should be frozen and documented before evaluation. The published NLI third-party/hypothetical/update thresholds in the summary are used. The rule-based gate config uses the archived Phase 2 IG threshold passed by the harness (typically 0.60); `key_scope` is supplied if the installed GateConfig supports it. In rules-only mode the original hard relevance/schema checks still apply; the weighted novelty score is not active. The actual installed gate hashes and effective config are logged, because earlier experimental gate patches may not match the frozen v3 source.

This implementation uses a **case-local in-memory store**, not the Phase 3 Postgres/Modal deployment. Logical serialized bytes include records (including inactive records), conflict identities, provenance, entity index and projection keys. They are not physical storage, database index size, peak RAM or total process memory. Model weights and shared schema-vector cache are excluded; case-local vector cache payload bytes and allocated GPU bytes (if CUDA) are logged separately. Structured source snippets preserve the exact supported value span instead of the entire clause; clean unmatched user notes are retained subject to gates, and potentially stale notes are retired conservatively on corrections. Scalar schema values are supported; arbitrary nested objects/arrays, complex schema references, nuanced negation, multi-entity co-reference and implicit updates can require further development. P0 support is present for unscoped records, but the default ingestion stores scoped keys. Explicit entity names are detected with a bounded lexical anchor heuristic, not a complete entity-resolution system. This is not production access control, privacy or consent management.

The local CPU/CUDA deployment and reconstructed embedding/cache policy differ from the original Modal T4 experiment. No latency superiority can be inferred. The candidate retrieval thresholds and cue heuristics may miss true facts or select wrong fields. The offline fixtures do not measure actual encoder quality. Benchmark accuracy, encoder inference performance and exact cross-phase reproducibility are unverified. The cost logs report encoder time/counters, not a dollar price or GPU energy measurement. Full history, baseline native services and the reader are unchanged by this patch. Mem2ActBench in the archived Phase 2 runner is offline tool/argument scoring, not verified live provider state.

## Install in the existing project (Windows PowerShell)

This assumes the earlier `TriGate_SLM_Phase2_Code_FIXED_v2.zip` has been installed and its seven tests passed. Copy only this new ZIP into the project root (do not replace the entire repository). The package deliberately omits original core/gates and the replay harness so their original files remain unchanged.

```powershell
cd "$env:USERPROFILE\OneDrive\Desktop\Trigate\trigate_mcp_impl"
$zip = "$env:USERPROFILE\Downloads\TriGate_SLM_Phase2_Backend_v3.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_slm_phase2 evaluation.phase2.test_slm_backend -v
```

Expected with the recovered original core: 22 tests. If your local original gate interface differs, inspect that error before changing any equations. No model weights or API calls are used for these tests, but NumPy and jsonschema are required. If NumPy is missing, install it first. The validation log was produced with the recovered original modules and deterministic encoder fixtures.

## Real encoder readiness

Preserve your old environment package list before installing dependencies. Use a separate virtual environment if the new libraries conflict with the baseline runner. Do not alter the archived reader/scorer source or bypass its hash checks. Suggested dependency ranges are supplied, not a verified live lockfile. First install the appropriate PyTorch CPU/CUDA build if needed. Model snapshots and the GLiNER backbone may require internet access and several GB of storage. No model weights are bundled. CUDA is auto-detected; set `TRIGATE_SLM_DEVICE=cpu` if needed. FP32 is the default; `TRIGATE_SLM_FP16=1` is optional CUDA-only and unverified. The original Phase 3 T4 VRAM claim is not guaranteed here.

```powershell
python -m pip freeze | Set-Content "$env:LOCALAPPDATA\TriGate\phase2_packages_before_slm.txt"
python -m pip install -r .\requirements-slm-phase2.txt
python -m pip check
python -c "import torch; print('CUDA available:',torch.cuda.is_available())"
$env:TRIGATE_SLM_DEVICE = 'auto'
python -u -m evaluation.phase2.slm_smoke --execute
```

The three live local checks must actually return 5 → 5 → 3. They test memory admission, rejection of another person's values, and correction. Inspect `results/slm_encoder_smoke.json` if any fails; it includes NLI probabilities, field proposals, gate decisions, metadata and counters. This is a development smoke, not the benchmark. Optional `TRIGATE_NLI_REVISION`, `TRIGATE_GLINER_REVISION` and `TRIGATE_BGE_REVISION` environment variables can specify frozen Hugging Face revisions. The resolved snapshot IDs are recorded; pin them and archive the full dependency lockfile before final runs.

## Run only SLM on your archived Phase 2 cases

Select the original run containing the baseline results and complete `manifest.json`, `routing.jsonl`, `queries.jsonl`, `cases.jsonl`, `summary.csv`. Use the exact old case/registry snapshot and reader. Reuse the saved routes rather than spend API tokens to recompute them. The prior launcher validates task labels, routing coverage and archived source hashes; it deliberately rejects mismatched runner/adapters/orchestrator/index/phase1 modules. Use a separate checkout of the archived code if needed. If the original manifest used a custom registry, pass `--mem2act-registry` with its frozen path. Do not disable the checks to force a comparison.

```powershell
Get-ChildItem "$env:LOCALAPPDATA\TriGate\results" -Recurse -Filter summary.csv | ForEach-Object {
    $r = Import-Csv $_.FullName
    [pscustomobject]@{Path=$_.DirectoryName; Arms=($r.arm | Sort-Object -Unique) -join ', '; Routes=(Test-Path (Join-Path $_.DirectoryName 'routing.jsonl'))}
} | Format-List
$baseline = Read-Host 'Full original Phase 2 run directory'
$common = @('--baseline-run', $baseline, '--mem2act-root', '..\Mem2ActBench')
$backend = 'evaluation.phase2.slm_backend:create_phase2_backend'
$out = Join-Path $env:LOCALAPPDATA ('TriGate\results\slm_backend_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python -m evaluation.phase2.run_slm_phase2 @common --output "$out\dryrun"
```

The dry run should print the actual number of archived case/repeats (372 if that baseline contained all usable tasks once). It performs no live model calls. Use a **rotated, unexposed** OpenAI key, stored only in your local environment. Only the original common reader incurs new OpenAI usage. No other baseline container is needed by this in-memory SLM backend.

```powershell
python -u -m evaluation.phase2.run_slm_phase2 @common --backend $backend --limit 3 --output "$out\smoke" --execute
```

Inspect the smoke output and audits before launching the full run. The smoke uses a small archived subset as development checks; do not tune on it and call the whole retrospective dataset untouched held-out data. For publication, freeze the code and validate independently on unexposed histories. After checks pass:

```powershell
python -u -m evaluation.phase2.run_slm_phase2 @common --backend $backend --output "$out\full" --execute
python -m evaluation.phase2.compare_slm_phase2 --baseline-run $baseline --slm-run "$out\full" --output "$out\comparison.csv"
Import-Csv "$out\comparison.csv" | Format-Table -AutoSize
```

The replay runner writes incremental results but has no automatic resume. It stops on the first failure and refuses to merge an incomplete run. Use a new output path for a retry; the original baseline files remain unchanged. Backend per-case `slm_backend_metadata.json` and `slm_backend_metrics.json` are written under the run's native state path. `gate_audit.jsonl` records detailed encoder/gate metrics. The prior comparison script exports only arms with matching query coverage, labels and shortlists. Use the baseline original scorer's results; do not treat missing native metrics as zero. The generated `comparison.csv` uses baseline labels and `TriGate-SLM` as arm name; annotate the reconstructed implementation when reporting it.

## Verification

All 22 offline tests passed (7 replay/adapter tests + 15 backend tests) in a temporary checkout constructed from the recovered original gate/core modules and the existing replay package. The real NLI, GLiNER and BGE models, the local Windows runtime, the archived baseline manifest, the OpenAI reader and full Mem2ActBench were **not** executed here. The test fixtures must never be used as benchmark encoders. The smoke command explicitly loads actual models, with no fallback to fake encoders.

Model documentation: https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli ; https://huggingface.co/urchade/gliner_medium-v2.1 ; https://huggingface.co/BAAI/bge-m3 .
