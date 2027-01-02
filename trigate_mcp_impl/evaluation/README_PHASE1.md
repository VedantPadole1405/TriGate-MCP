# TriGate-MCP Phase 1 unified development evaluation

This is an add-on to the existing `trigate_mcp_impl` repository, not a replacement gate implementation. Copy the four Python files in `evaluation/` into your local `trigate_mcp_impl/evaluation/` directory. Preserve your existing `phase1_compare_v3.py` and Phase 1A report. The runner imports utilities and arm definitions from that file. It expects the v3-compatible modular gate engine (`trigate`, `core.config`, `experiment`) with `GateConfig.novelty_mode` supporting both `scope` and `key_scope`, and the MCP tool canonical-key mapping in `Tool.from_mcp`.

## Install and run (PowerShell)

From `trigate_mcp_impl`, with your existing Python environment active:

```powershell
python -m unittest discover -s evaluation -p test_phase1_unified.py -v
python evaluation/phase1_unified.py --suite smoke
python evaluation/phase1_unified.py --suite smoke --execute --audit
```

If you do not already have the dependencies for your v3 pilot, install `openai`, `jsonschema`, and the same `mem0ai==2.2.1` version, along with the reference implementation's requirements. With `--execute`, an API key is read from `OPENAI_API_KEY` or requested using hidden input. Default invocation is a **dry run**, without model calls or fees.

Once smoke results and gate audits have been inspected:

```powershell
# 60 single-tool conversations; 555 read-only query checkpoints
python evaluation/phase1_unified.py --suite length
python evaluation/phase1_unified.py --suite length --execute --audit

# Matched tool-count sweep; includes a two-target flight/hotel switching test
python evaluation/phase1_unified.py --suite tools --tool-counts 1 5 10 20
python evaluation/phase1_unified.py --suite tools --tool-counts 1 5 10 20 --execute --audit

# All default configurations in one run; inspect dry run first
python evaluation/phase1_unified.py --suite all
python evaluation/phase1_unified.py --suite all --execute --audit
```

`--limit N` runs the first N conversation-config pairs of the chosen suite (not a random sample); use only for development checks. `--repeats N` repeats the entire selected workload; this multiplies model calls. `--seed` controls fixture construction, tool order and arm order, not provider determinism. Every run writes to a fresh timestamped directory; no Phase 1A artifacts are overwritten. A failed run saves completed query rows and marks the manifest failed. Do not treat a partial run as a complete matched comparison.

To extend the tool count to 50 or 100, provide `--registry-json PATH` with a curated registry of that size: a JSON array of entries in the same format as `REGISTRY` in `phase1_registry.py`. Keep `find_flights` and `find_hotels` in the first two positions, using the same target schemas and canonical keys. The runner takes the prefix of each requested size and shuffles its presentation order consistently across arms. Avoid padding the registry with meaningless tools or gold-dependent aliases.

## Workloads and outputs

- Length: 5 families (reuse, corrections, duplicates, distractors, delayed required fields) × 4 historical-message lengths (10, 25, 50, 100) × 3 variants = 60 conversations, 555 checkpoints. Each query sees only previously ingested fact messages. Checkpoints are read-only and do not contain new parameter values.
- Tool count: 10 matched single-target flight cases at each of 1, 5, 10, and 20 tools; 10 additional flight/hotel switching cases at each of 5, 10, and 20 tools. The length and tool-count suites intentionally overlap cases at one tool; do not pool those as independent evidence.
- All: 130 conversation/configuration pairs per repeat; 815 query checkpoints × 6 arms = 4,890 reader calls, 3,715 shared extraction calls, plus embeddings and Mem0 internal calls. There is no reliable cost estimate without measuring those extra calls. Smoke has 5 pairs, 12 checkpoints × 6 = 72 reader calls and 48 shared extraction calls, plus other calls.
- Every arm maintains its own memory state for the entire conversation. TriGate variants replay a common real extraction trace, attributed in full to each variant when reporting hypothetical standalone costs. All six methods see the same raw tool schemas and reader prompt; native memory representations differ. The host supplies one synthetic task scope per conversation. The extractor sees every registry tool, not the correct answer. Gold annotations are used only by the offline scorer.

Outputs are in `results/phase1/unified/<run-id>/`: `manifest.json` (settings, fixture gold and status), `extractions.jsonl`, `queries.jsonl` (incrementally saved checkpoints), `queries.csv`, `summary.csv` (grouped metrics and denominators), `native_storage.jsonl` (Mem0 file bytes), optional `audit.jsonl` (gate decisions, contexts and outputs), and `native_state/` (isolated Mem0 persistence). Audit and manifest contain synthetic data only; do not use production/user data in these experiments.

## Interpretation limits

This is author-generated development evidence, not an independent benchmark. The tool-count sweep measures tool selection plus memory grounding; tools are schema-validated mocks, not live MCP servers. `task_success` means exact correct call for answerable tasks or correct decision to clarify for missing facts; `strict_clarification_correct` additionally requires naming the intended tool and missing fields without wrong arguments. `unsupported_for_task` flags predictions inconsistent with annotated gold, excluding labeled stale values; it does not establish whether a value was hallucinated versus extracted from an unrelated fact. Stale and unsupported rates are conditional on the intended tool being selected; wrong-tool calls and malformed responses have their own metrics. The primary conversation-macro success metric prevents longer conversations dominating a pooled result. Query-level means and denominators are also reported. Ingestion costs are counted once per message and apportioned to the next query; final reader tokens alone are not total costs. Serialized record sizes and reader-context bytes are not process RAM or full database sizes. Mem0's internal token counts are unknown and represented as null; Mem0 file bytes are not directly comparable to TriGate's logical record bytes. Actual expiration/revocation, provider-confirmed reuse, verified execution state, comprehensive storage instrumentation, external benchmark evaluations, statistical confidence intervals and ablation experiments remain separate work.

Validation performed: Python compilation, dry-run smoke and full-suite planning, and 11 nonbillable unit tests of fixture integrity, plan counts, scoring, stale values, unsupported values, malformed outputs, clarification, and conversation-macro aggregation. The live OpenAI/Mem0/gate integration was not executed here. Run the local smoke test before launching the full suite.
