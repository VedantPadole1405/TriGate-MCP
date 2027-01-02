# TriGate-MCP Phase 2A — unified benchmark starter

Nine arms, two datasets. The only TriGate arm is the existing **TriGate-W-Key**. No gate modifications or new variants. This is a development harness, not a completed scientific result or a fully validated nine-way benchmark.

## 1. Copy and install

Extract the archive into the existing repository root that contains `trigate.py`, `core/`, `gates/`, and `evaluation/`. The archive adds `evaluation/phase2/` only. It does not replace Phase 1 files. From that root in PowerShell:

```powershell
python -m pip install -r evaluation/phase2/requirements-phase2.txt
python -m unittest evaluation.phase2.test_phase2 -v
python -m evaluation.phase2.run_phase2 --smoke
```

The default mode is a nonbillable plan. `--execute` is required to call model APIs or native memory services. The code assumes the previously shared `evaluation/phase1_unified_threshold.py` exports `TriArm`, `Mem0Arm`, `extract_all`, and `read`. Use `--phase1-module` to point to a compatible local Phase 1 module by Python module name. Check its exact version and `--ig-threshold` against your frozen Phase 1 W-Key configuration; default 0.70 is from the retrieved reference. Do not retune on the held-out data.

## 2. First real development run

Set `OPENAI_API_KEY` securely (never commit it). For example, if using PowerShell 7:

```powershell
$env:OPENAI_API_KEY = Read-Host 'OpenAI API key' -MaskInput
python -m evaluation.phase2.run_phase2 --smoke --arms TriGate-W-Key Structured-KV Full-history Mem0 --execute --repeats 1
```

This runs three author-written smoke cases, not actual Mem2ActBench or the final TriGateBench. It uses real MCP stdio transport with a simulated provider for travel, payment and calendar. No real bookings, transfers or events occur. Mem0 requires the version already used in Phase 1 and its local dependencies. The model/embedding defaults are `gpt-4.1-mini` and `text-embedding-3-small`; use the frozen Phase 1 versions if different.

## 3. Prepare the two datasets

Dataset 1: download or reuse the public repository https://github.com/Cantaloupe-M/Mem2ActBench. Point `--mem2act-root` to the repository or its `Mem2ACTBench_small` directory. The loader reads `Mem2ACT_conversation.jsonl` and `qa_dataset.jsonl`, joins source IDs to sessions, and audits missing/ambiguous links. The public code describes this linkage. All arms get exactly the same user messages in the original order; assistant/tool messages are intentionally omitted because the preserved Phase 1 extractor only accepts user-source candidates. This is therefore a user-only adaptation, not a reproduction of the paper's full-context protocol. It measures selection and argument grounding, not real provider success. All arms see a fixed shared registry from all released target schemas, not a per-question gold tool. For final evaluation prefer `--mem2act-registry path/to/independent_registry.json`, an independently frozen list of canonical schemas. The loader fails explicitly on conflicting schema definitions, unsupported schema layouts, invalid gold arguments, or ambiguous linkage (unless explicitly allowing rejected rows; do not use that flag to hide failures). Inspect the actual release; the loader was tested on representative records, not the full local dataset. Large registries may exceed the extraction model's schema/context limits; do not silently filter to the gold tool. Design a frozen candidate retrieval policy, shared by every arm, if needed.

Dataset 2: freeze your separately authored TriGateBench cases as JSONL. Each line is a complete case with `case_id`, `registry`, and ordered `events`. `registry` must exactly match the mock provider's three schemas in `provider.REGISTRY` for live execution, with optional `keys` mapping kept identical across arms. See `trigatebench_dev_sample.jsonl` for the exact structure (three development cases only, not the proposed 500 held-out cases). Example command with paths changed to match your folders:

```powershell
python -m evaluation.phase2.run_phase2 --mem2act-root .\datasets\Mem2ActBench --trigate-dataset .\evaluation\phase2\trigatebench_dev_sample.jsonl --limit-per-dataset 2
```

Once both *actual* datasets are frozen and native service smoke tests pass, remove `--limit-per-dataset` and use `--repeats 3 --execute`. Do not treat the dev sample as a held-out dataset. Dataset hashes and installed client versions are recorded in each run manifest. For the full benchmark freeze the actual server images, source commits, model settings, costs and hardware independently too.

## 4. Native adapter configuration

All external adapters invoke actual native libraries or APIs, with no fake fallback. None was live-tested in the build environment. Install and pin each client after testing it against the corresponding service. Some dependency combinations may require separate environments and a service bridge; no dependency lock for all native systems is claimed.

| Arm | Integration | Configuration |
|---|---|---|
| Mem0 | Phase 1 native Mem0 / local Qdrant | Existing Phase 1 dependencies |
| Graphiti | `graphiti-core` and Neo4j | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`; native model credentials |
| Hindsight | `hindsight-client` | `HINDSIGHT_URL`, optional `HINDSIGHT_API_KEY`; running server |
| Letta | Experimental `ai_memory_sdk` core memory + archival search | Install from official `letta-ai/ai-memory-sdk`, configure its service and models per pinned version |
| Redis Agent Memory | Original OSS V0 `agent-memory-client`, direct long-term writes | `REDIS_AGENT_MEMORY_URL`; running V0 server; not the managed service or asynchronous automatic-extraction configuration |
| MemOS | OSS product HTTP API | `MEMOS_URL`, `MEMOS_API_KEY`, running MemOS configured with compatible auth and cube creation |
| Structured KV | Same Phase 1 extractor and schema-valid latest-value slots | Shared action/extraction model |
| Full history | All supplied user messages | Shared action model |
| TriGate-W-Key | Existing Phase 1 `TriArm` with key_scope novelty | Shared extraction/embedding model, frozen IG threshold |

References to current integration interfaces (pin versions yourself):
- https://github.com/getzep/graphiti
- https://hindsight.ai/oss/sdks/python
- https://github.com/letta-ai/ai-memory-sdk
- https://github.com/redis/agent-memory-server/tree/main/V0
- https://github.com/MemTensor/MemOS

Run each service individually first, e.g. `python -m evaluation.phase2.run_phase2 --smoke --arms Graphiti --limit-per-dataset 1 --execute`. Native memory states use unique IDs and may persist after testing; clean up only your dedicated benchmark namespaces. Do not use production data or customer records. The native configuration differences (e.g. Redis direct writes, Hindsight synchronous retain, Letta agent waiting) must be explicitly reported; don't label them as all possible configurations of those systems.

## 5. Results and limitations

Each run saves `manifest.json`, `writes.jsonl`, `queries.jsonl`, `queries.csv`, `cases.jsonl`, `summary.csv`, and isolated simulated state where applicable. The summary is per dataset and per arm, with completed-case counts; failed/partial cases remain in the raw logs and an incomplete run exits nonzero. Never compare partial coverage as if it were identical. Null indicates unobserved, not zero. Read-model token counts are not total model cost for native systems that do not expose internal usage. Serialized record payload is not process RAM or complete database size. `write_completion_ms` includes native blocking or wait and is not an independent visibility measurement. Query wall-clock includes common reader, retrieval, validation, optional live call and independent ledger verification; setup and discovery are separately reported. The provider state is an append-only ledger independently compared with expected actions, including wrong-but-schema-valid calls. This prototype is single-task-scope and single-call-per-query; cross-session scope transitions, deletion, update-specific latency, independent asynchronous visibility probing, multi-call tasks, concurrency, consistent storage accounting, and real measured total cost remain Phase 2 follow-up work. No new gates are introduced to solve these measurement tasks.

Tests executed during packaging: 9 offline unit tests and a three-case/nine-arm dry run. They are not accuracy or latency results. No service credentials were available; no actual API calls, MCP transport session, or official dataset full run were verified in the packaging environment.
