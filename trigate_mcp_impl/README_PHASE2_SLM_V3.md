# TriGate-SLM v3 — local Phase 2 evaluation

Adds five files under `evaluation/phase2/`. It does not overwrite the existing scorer,
router, reader, adapters, or either Git checkout. It does not start any other memory arm.
It does not require Modal, Graphiti, Mem0, MemOS, Redis or a Phase 2 baseline manifest.

## Windows setup

From your **existing Phase 2 PowerShell terminal**, with its CUDA-enabled .venv active:

~~~powershell
cd C:\Users\padol\OneDrive\Desktop\Trigate\trigate_mcp_impl
Expand-Archive -LiteralPath "$HOME\Downloads\trigate_slm_v3_phase2_local.zip" -DestinationPath .
$env:TRIGATE_PHASE3_ROOT = (Resolve-Path ..\trigate_phase3).Path
Test-Path "$env:TRIGATE_PHASE3_ROOT\phase3_v3\slm_extractor.py"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
~~~

If the zip was downloaded somewhere else, change its path. If you already extracted an
older copy of these same new files, back it up before replacing it. Do not change your
old evaluation modules or the running Modal app. The Phase 3 source checkout must be the
`phase3` branch with matching v3 methods. The bridge checks source methods on startup;
if you have a different checkout, it will fail instead of silently running mismatched code.

The worker uses your currently active Python by default. If needed, set
`TRIGATE_PHASE3_PYTHON` to the absolute path of another local Python executable
that has CUDA PyTorch and the encoder dependencies. Do not replace your already-working
CUDA PyTorch.

Check imports:

~~~powershell
python -c "import torch, transformers, sentence_transformers, gliner, rank_bm25, jsonschema, numpy; print('Encoder dependencies OK')"
~~~

If needed, install the missing dependencies into the worker Python. The Phase 3 Modal service
uses transformers below version 5; avoid upgrading working packages unnecessarily.

~~~powershell
python -m pip install "transformers>=4.46,<5" "sentence-transformers>=3.3" "gliner>=0.2.13" "sentencepiece==0.2.0" "protobuf>=5,<7" "rank-bm25>=0.2.2" "jsonschema>=4.22,<5" "numpy>=1.26"
~~~

## 1. Run a completely local model/integration smoke (no OpenAI calls)

The defaults are BGE and NLI on CUDA in FP16, GLiNER on CPU in FP32, embedding batch
4 and NLI batch 8. This is a conservative starting point for a 4 GB RTX 3050.
First model downloads can be large. The test prints candidate counts, memory context
and a snapshot, but is an integration test, not an accuracy assertion.

~~~powershell
$env:TRIGATE_V3_EMBED_DEVICE = "cuda"
$env:TRIGATE_V3_NLI_DEVICE = "cuda"
$env:TRIGATE_V3_GLINER_DEVICE = "cpu"
$env:TRIGATE_V3_EMBED_BATCH = "4"
$env:TRIGATE_V3_NLI_BATCH = "8"
python -u -m evaluation.phase2.phase3_v3_bridge
~~~

If you encounter CUDA out-of-memory, restart the test with:

~~~powershell
$env:TRIGATE_V3_NLI_DEVICE = "cpu"
$env:TRIGATE_V3_EMBED_BATCH = "2"
python -u -m evaluation.phase2.phase3_v3_bridge
~~~

All-CPU is also supported by setting all three device variables to CPU, but will be slower
and may produce slightly different FP32 outputs.

## 2. Verify the Phase 2 dataset and dry-run a 5-case development pilot

Use the same Mem2ActBench directory and registry given to your previous Phase 2 evaluator.
The following assumes the benchmark is the sibling folder named Mem2ActBench.

~~~powershell
$dataset = (Resolve-Path ..\Mem2ActBench).Path
python -m evaluation.phase2.run_slm_phase2_local --help
python -m evaluation.phase2.run_slm_phase2_local `
    --mem2act-root $dataset `
    --split development `
    --limit-per-dataset 5 `
    --arms TriGate-SLM `
    --model gpt-4.1-mini `
    --embedding-model text-embedding-3-small `
    --route-candidates 30 `
    --route-k 20 `
    --route-history 3 `
    --ig-threshold 0.60 `
    --repeats 1 `
    --allow-rejected `
    --output results\phase2_slm_v3_pilot
~~~

The expected plan is 5 cases x 1 arm x 1 repeat (if five development cases exist).
The dry run makes no model calls. Check the rejected rows and use the same registry
and filters as the historical experiment. If the original provided `--mem2act-registry`,
add that same argument. The proposed route-candidates and history values use the current
runner defaults; only route-k=20 is corroborated by the old result table. Verify these
against your original command.

## 3. Execute the pilot, then full held-out run

Set your OpenAI API key in the Phase 2 environment as you did before. Do not paste
it into code or chat. The memory worker explicitly removes OPENAI_API_KEY from its environment.

~~~powershell
python -u -m evaluation.phase2.run_slm_phase2_local `
    --mem2act-root $dataset `
    --split development `
    --limit-per-dataset 5 `
    --arms TriGate-SLM `
    --model gpt-4.1-mini `
    --embedding-model text-embedding-3-small `
    --route-candidates 30 `
    --route-k 20 `
    --route-history 3 `
    --ig-threshold 0.60 `
    --repeats 1 `
    --allow-rejected `
    --output results\phase2_slm_v3_pilot `
    --execute
~~~

Once the pilot successfully completes, run the full Phase 2 held-out set (first run this
command without the final --execute to verify the case count):

~~~powershell
python -u -m evaluation.phase2.run_slm_phase2_local `
    --mem2act-root $dataset `
    --split heldout `
    --arms TriGate-SLM `
    --model gpt-4.1-mini `
    --embedding-model text-embedding-3-small `
    --route-candidates 30 `
    --route-k 20 `
    --route-history 3 `
    --ig-threshold 0.60 `
    --repeats 1 `
    --allow-rejected `
    --output results\phase2_slm_v3_local `
    --execute
~~~

The original runner chooses the held-out cohort; do not assume it is exactly 372 cases.
Do not use a development pilot as final benchmark evidence. All non-SLM arms are rejected
by the launcher, and no service setup is done for external frameworks. The source-linked
Phase 2 protocol still calls the shared OpenAI router and reader (and router embeddings).

Results appear in a new timestamped child folder:
- `summary.csv`: original Phase 2 aggregate metrics.
- `queries.csv`, `queries.jsonl`: original per-query scores, time and token fields.
- `writes.jsonl`: check that internal_input_tokens, internal_output_tokens, internal_model_calls equal zero.
- `routing.jsonl`: fresh routes, available for future exact replay.
- `manifest.json`: run settings, cohort, source hashes and comparison protocol.
- `native_state/*/memory/slm_backend_metadata.json`: actual model IDs, devices, dtypes, Phase 3 source hashes.
- `native_state/*/memory/slm_backend_metrics.json`: native memory snapshot including serialized bytes and estimated FP16 footprint.

Keep the terminal/computer running for a local evaluation. This is not a detached Modal job.
The original runner exports summaries incrementally, but it has no automatic interrupted-run
resume support; do not mix partial and completed results without checking the manifest.

## Scientific comparability

The bridge imports your original v3 phase3_v3/slm_extractor.py, stage3_extractor.py,
TriGateEngine, and IG/FG/OG code from the sibling Phase 3 checkout in an isolated
persistent process. It locally runs the original fused NLI -> GLiNER -> BGE operations,
with batch sizes and device placements adapted to 4 GB VRAM. It uses v3's native
canonical keys, internal writer shortlist (12), original Phase 2 external query shortlist,
and v3's matched-session retrieval budget (40 KV / 6 snippets); the Phase 2 --top-k
is not used to change those native limits. Source snippet ordering is stabilized.
Models and a schema-only index are shared in the worker; case memory and text caches
are fresh. The setup/index time is separate from per-query metrics.

This is **v3 memory under the Phase 2 evaluation protocol**, not a reproduction of the
Phase 3 full-stream pipeline, nor the separate Phase 2 v8 delayed-binding backend.
The original Phase 2 reader and scorer remain unchanged and do not use Phase 3's
post-reader ground/fill step. New router traces will cost API calls and can differ
from the historical run. Compare case counts, case IDs, reader model, registry,
route settings and scoring semantics before using the historical Graphiti/Mem0/MemOS
numbers in the same table. An exact paired replay is not possible without the original
Phase 2 manifest and traces. If you recover those, the supplied bridge factory also
works with the existing run_slm_phase2.py replay launcher.

Zero generation applies to the memory path, not the Phase 2 router or reader.
Local embedding tokens are estimates by whitespace word counts; total LLM tokens
use the original Phase 2 accounting and include the router (can be much larger
than Phase 3's reported reader-only totals). Serialized bytes measure logical JSON
payload, not physical RAM/disk. The separate v3 fp16 footprint is an estimate;
do not compare it directly to a physical-storage metric.

## Validation status

All five files were syntax checked, and the persistent subprocess, existing SLMAdapter,
real v3 gate/extractor code, per-case isolation and memory usage fields were exercised
with test encoder and BM25 doubles. No real CUDA workload, model downloads, API calls
or benchmark scores were run in the preparation environment. Run the local integration
smoke and the five-case pilot before the full experiment.
