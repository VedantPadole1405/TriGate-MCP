# TriGate-EK Hybrid V4 — recall-first development patch

This is an offline Mem2ActBench research adapter integrated with the existing archived TriGateEK engine, not a production MCP memory service. It adds three new Python files to the existing repository and does not replace the frozen engine, adapter, reader, router or runner. The engine and old adapter hashes match the supplied held-out manifest. The original gate weights and default policy profiles are preserved. The new runner verifies both hashes before executing.

## Installation

Extract `TriGate_Hybrid_V4.zip` into a separate development copy of `trigate_mcp_impl` (or into the original project after the current experiment ends). The ZIP contains paths rooted at the project root. Do not use this ZIP to resume the old run. Use a separate output directory. Install the new dependency in the development environment only:

```powershell
python -m pip install pycountry==24.6.1
python -m unittest evaluation.phase2.test_hybrid_v4 -v
```

The tests require the existing project's core models, embeddings, EK engine and repaired adapter. The runner additionally requires the existing Phase 2 dataset loader, router, index, adapter factory, common reader and Phase 1 module. These files are not redistributed in this patch. Local tests used the archived real engine and adapter, with scripted chat/embedding responses and mocked runner dependencies. 37 new tests and 114 prior regression tests passed (151 total). No real API calls were made in testing; full live compatibility and improvement are not established.

## Development benchmark

Use the existing virtual environment in a separate development copy/environment. The API key must be set before adding `--execute`. From `trigate_mcp_impl`:

```powershell
$common = @(
    '--mem2act-root', '..\Mem2ActBench',
    '--split', 'development',
    '--arms', 'Structured-EKV-Hybrid', 'TriGate-EK-Hybrid',
    '--model', 'gpt-4.1-mini',
    '--embedding-model', 'text-embedding-3-small',
    '--router-model', 'gpt-4.1-mini',
    '--route-candidates', '50', '--route-k', '20', '--route-history', '3',
    '--hybrid-mode', 'batch', '--hybrid-batch-size', '8',
    '--hybrid-source-k', '5', '--hybrid-source-cap', '24',
    '--hybrid-max-bundles', '3',
    '--ig-threshold', '0.60', '--ek-policy', 'permissive',
    '--phase1-module', 'phase1_unified_v2',
    '--repeats', '1', '--seed', '42', '--allow-rejected', '--audit',
    '--output', "$env:LOCALAPPDATA\TriGate\results\phase2_hybrid_v4\development"
)
$exclude = @('qa_018','qa_019','qa_020','qa_021','qa_022','qa_023','qa_025') |
    ForEach-Object { '--exclude-case-id'; $_ }
python -m evaluation.phase2.run_hybrid_v4 @common @exclude --limit-per-dataset 5
# If the dry run passes, run the five-case development smoke test:
python -u -m evaluation.phase2.run_hybrid_v4 @common @exclude --limit-per-dataset 5 --execute
# After reviewing smoke output, run the entire development split:
python -u -m evaluation.phase2.run_hybrid_v4 @common @exclude --execute
```

The exclusion flags above expand the development split to include the seven previously exposed cases beyond the first 17, as in the old manifest. They do not designate fresh held-out data. For a revised held-out experiment, exclude all inspected/evaluated/tuned-on cases and identical histories, record the split before execution, and use the explicit `--allow-fresh-heldout` switch. If the prior full dataset has already been inspected, obtain independent test data instead. Do not combine results from the frozen old protocol and V4 as if they used identical routing.

Other options:
- `--hybrid-mode lazy`: store case-local sources and run final query-time binding without eager open-fact extraction; compare this in a separate run.
- `--hybrid-og-zero`: zero the weighted OG threshold in the gated arm only; keep mandatory checks. A separate ablation, not the recommended default.
- `--hybrid-route-history-reserve 3`: optional shared, bounded merge of previously shortlisted write tools also present in current semantic candidates. This can displace current shortlist entries. Compare routing recall against reserve 0 on development; it is not guaranteed to improve recall.
- `--route-only`: shared routing diagnostic without memory/reader calls.
- Add `Mem0 Full-history Structured-KV Graphiti MemOS` to `--arms` for shared-routing comparisons once the two hybrid arms are stable. Native services and existing credentials are required. Original `TriGate-EK` and `Structured-EKV` are limited to route_k <=10. For comparisons that include them, use 10 for all arms in a separate run.

## Pipeline and measurement

The adapter records causal user-message sources and optionally extracts open-label, literal facts in batches. Those facts are **untrusted evidence**, not admitted schema-bound memories. At query time, the selected historical messages, open facts and final shortlist go to one schema-guided generation call. Short histories fit entirely within the source budget; longer histories use batched semantic retrieval across query and tool descriptions. The candidate verifier requires unique literal quotes, evidence anchors, exact tool/field names and schema validity. Deterministic supported transformations are logged. The adapter replays validated candidates in chronological order through the real IG/FG into an ephemeral engine, then evaluates the real OG per entity with genuine similarity, followed by completeness/recency/relevance ranking. The common reader receives only the approved hints, not the raw source text. A final guard checks the proposed arguments against the query, explicit schema defaults or one coherent bundle. This guard may abstain when evidence is insufficient.

`queries.jsonl` and `summary.csv` include shortlist hits, history literal coverage proxy, per-stage field recall and all-values coverage for `candidate_pool`, `normalized_pool`, `reconciled_pool`, `og_pool`, and `reader_pool`, plus same-bundle coverage for the final stages. The offline evaluator alone sees gold. Literal history coverage is not semantic entailment and can miss derived values. For a conditional recall report, filter `queries.jsonl` to successful case execution IDs and rows with `history_literal_all_values == 1`, then average the corresponding stage `_all_values` columns. Also report unconditional exact match, coverage on all cases, denominators, and unsafe/incorrect calls separately. The suggested 90% routing and 80% value recall are targets, not measured results.

`gate_audit.jsonl` (with `--audit`) includes candidate provenance, rejection reasons, selected source IDs and IG/FG/OG decisions. These logs contain benchmark text, so do not use sensitive production data. `routing_checks.jsonl` records shortlist recall before and after optional history merge. Identical tool-description/schema signatures are recorded; distinct tool IDs are **not** collapsed, because alias equivalence was not established and changing IDs can change gold scoring. The existing router/index source was not available for local testing, so this patch does not replace their internal index representation or reranker. Routing at query time is supplied by the existing shared router. The optional merge uses no extra model calls.

The reader and gates are evaluated with no live MCP execution. Token totals include batch flush and query-time candidate-generation calls. Storage bytes count retained source and open-fact payload; ephemeral materialized records and bytes are separate. Native internal usage can remain unknown. The matched hybrid control disables weighted IG/OG and uses latest-value FG reconciliation, keeping the rest of the pipeline identical. Independent LLM calls can produce different candidates, so fixed-proposal replay is still required for controlled causal gate ablation. The final guard and source retrieval are shared by both hybrid arms.

## Remaining limitations

The source-retention policy is synthetic and case-local: no persistent source consent ledger, revocation/tombstone propagation, deletion/expiry guarantees, or production authorization bridge. The query-time reconstruction can miss older conflicts/corrections when source evidence is truncated. The prototype does not claim security properties for this storage tier. Entity grouping uses same source-event anchors plus exact explicit names across turns, not a fully verified cross-turn coreference resolver. Complex object inference and arbitrary name expansion are intentionally not supported. Normalization verifies surface evidence rather than entailment. A stronger lifecycle layer, alias-aware schema index, fixed-candidate replay and live evaluation remain separate work. Keep the current frozen held-out run intact.
