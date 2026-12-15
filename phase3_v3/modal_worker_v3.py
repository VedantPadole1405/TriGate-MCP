"""Co-located Modal CPU worker for TriGate-SLM (Phase 3 v3 — Zero-LLM Write Path).

Completely separate from phase3/modal_worker.py (retains v2 & v2.1 untouched).
Writes all checkpoints under Modal Volume `/checkpoints/v3/` and local results under `results/phase3_v3/`.
"""
import asyncio
import json
from pathlib import Path
import re
import sys
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHECKPOINT_DIR = "/checkpoints"
checkpoint_volume = modal.Volume.from_name("trigate-phase3-checkpoints", create_if_missing=True)

worker_v3_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "jsonschema>=4.22,<5",
        "openai>=1.50",
        "fastmcp>=2.0",
        "rank-bm25>=0.2.2",
        "numpy>=1.26",
        "httpx>=0.27",
        "pydantic>=2.7",
        "psycopg[binary]>=3.2",
    )
    .add_local_dir(str(ROOT / "core"), remote_path="/app/core")
    .add_local_dir(str(ROOT / "gates"), remote_path="/app/gates")
    .add_local_dir(str(ROOT / "memory"), remote_path="/app/memory")
    .add_local_dir(str(ROOT / "phase3"), remote_path="/app/phase3")
    .add_local_dir(str(ROOT / "phase3_v3"), remote_path="/app/phase3_v3")
    .add_local_file(str(ROOT / "trigate.py"), remote_path="/app/trigate.py")
    .add_local_file(str(ROOT / "experiment.py"), remote_path="/app/experiment.py")
    .add_local_file(str(ROOT / "mcp_adapter.py"), remote_path="/app/mcp_adapter.py")
    .add_local_dir(str(ROOT / "evaluation"), remote_path="/app/evaluation")
    .add_local_file(
        str(ROOT / "results" / "phase1" / "v2_final" / "20261208T205942Z_32833f8f" / "manifest.json"),
        remote_path="/app/results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json",
    )
    .add_local_dir(str(ROOT / "data" / "Mem2ActBench"), remote_path="/app/data/Mem2ActBench")
)

app = modal.App("trigate-phase3-v3-worker")


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=8192,
    timeout=7200,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_phase1_v3_on_modal(
    *,
    families: str = "distractors,corrections,cross_tool",
    modal_app: str = "trigate-phase3-v3-gpu",
    concurrency: int = 16,
    limit_configs: int | None = None,
) -> dict[str, Any]:
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3_v3.eval_phase1_v3 import run_phase1_v3_regression

    summary = asyncio.run(
        run_phase1_v3_regression(
            manifest_path=Path("/app/results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json"),
            out_dir=Path("/tmp/modal_p1_v3"),
            families=[f.strip() for f in families.split(",") if f.strip()],
            modal_app=modal_app,
            concurrency=concurrency,
            limit_configs=limit_configs,
            execution_env="modal_cpu_colocated_with_gpu",
        )
    )
    run_id = summary["run_id"]
    qcsv = (Path("/tmp/modal_p1_v3") / run_id / "queries.csv").read_text(encoding="utf-8")
    vol_dir = Path(CHECKPOINT_DIR) / "v3" / "phase1_regression" / run_id
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (vol_dir / "queries.csv").write_text(qcsv, encoding="utf-8")
    checkpoint_volume.commit()
    return {"summary": summary, "queries_csv": qcsv}


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=8192,
    timeout=14400,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_mem2act_v3_on_modal(
    *,
    dataset_subdir: str = "Mem2ACTBench_small",
    eval_scope: str = "matched_sessions",
    gold_tool_only: bool = True,
    top_k_tools: int = 16,
    limit: int | None = None,
    concurrency: int = 16,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> dict[str, Any]:
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3_v3.eval_mem2act_v3 import run_mem2act_v3_evaluation

    v3_dir = Path(CHECKPOINT_DIR) / "v3"
    v3_dir.mkdir(parents=True, exist_ok=True)
    ext_cache = v3_dir / f"session_extractions_slm_v3_{dataset_subdir}.jsonl"
    scope_tag = f"{eval_scope}_gold1" if gold_tool_only else eval_scope
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{dataset_subdir}_{scope_tag}_trigate_slm_v3m_k{1 if gold_tool_only else top_k_tools}_n{limit or 'all'}")
    ckpt_path = v3_dir / f"{slug}.jsonl"

    summary = asyncio.run(
        run_mem2act_v3_evaluation(
            dataset_dir=Path("/app/data/Mem2ActBench") / dataset_subdir,
            results_csv=Path("/tmp/modal_v3_eval.csv"),
            out_dir=Path("/tmp/modal_v3_runs"),
            modal_app=modal_app,
            top_k_tools=top_k_tools,
            gold_tool_only=gold_tool_only,
            eval_scope=eval_scope,
            limit=limit,
            concurrency=concurrency,
            execution_env="modal_cpu_colocated_with_gpu",
            checkpoint_jsonl=ckpt_path,
            extraction_cache_jsonl=ext_cache,
            on_checkpoint=checkpoint_volume.commit.aio,
        )
    )
    run_id = summary["run_id"]
    tasks_csv = (Path("/tmp/modal_v3_runs") / run_id / "tasks.csv").read_text(encoding="utf-8")
    comp_dir = v3_dir / "completed" / slug
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (comp_dir / "tasks.csv").write_text(tasks_csv, encoding="utf-8")
    checkpoint_volume.commit()
    return {"summary": summary, "tasks_csv": tasks_csv}


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=12288,
    timeout=14400,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_mem2act_v3_suite_on_modal(
    *,
    dataset_subdir: str = "Mem2ACTBench_small",
    limit: int | None = None,
    concurrency: int = 16,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> list[dict[str, Any]]:
    """Run all 4 Mem2ActBench sweeps in one worker so the embedding cache is warm across all 4!"""
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3.stage3_extractor import CachedBatchEmbedder
    from phase3_v3.eval_mem2act_v3 import run_mem2act_v3_evaluation
    from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async

    async def _run_all() -> list[dict[str, Any]]:
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app)
        async_embed = lambda texts: slm_svc.embed_batch.remote.aio(texts)
        async_nli = lambda p, h: slm_svc.nli_score.remote.aio(p, h)
        async_gliner = lambda text, labels, thr: slm_svc.extract_spans.remote.aio(text, labels, thr)
        async_fused = lambda turn_text, clauses, labels, hyps, thr: slm_svc.analyze_clauses_fused.remote.aio(
            turn_text, clauses, labels, hyps, thr
        )
        shared_embedder = CachedBatchEmbedder(None, async_embed_batch_fn=async_embed, max_entries=524288)

        v3_dir = Path(CHECKPOINT_DIR) / "v3"
        v3_dir.mkdir(parents=True, exist_ok=True)
        ext_cache = v3_dir / f"session_extractions_slm_v31_{dataset_subdir}.jsonl"

        outputs: list[dict[str, Any]] = []
        for label, scope, gold1, tk in V3_MEM2ACT_SUITE:
            print(
                f"\n================ [v3.1-suite] Running {dataset_subdir} / {label} "
                f"(warm_emb_cache={len(shared_embedder._cache)}) ================",
                flush=True,
            )
            scope_tag = f"{scope}_gold1" if gold1 else scope
            slug = re.sub(
                r"[^a-zA-Z0-9_.-]+",
                "_",
                f"{dataset_subdir}_{scope_tag}_trigate_slm_v31_k{1 if gold1 else tk}_n{limit or 'all'}",
            )
            ckpt_path = v3_dir / f"{slug}.jsonl"
            summary = await run_mem2act_v3_evaluation(
                dataset_dir=Path("/app/data/Mem2ActBench") / dataset_subdir,
                results_csv=Path("/tmp/modal_v3_eval.csv"),
                out_dir=Path("/tmp/modal_v3_runs"),
                modal_app=modal_app,
                top_k_tools=tk,
                gold_tool_only=gold1,
                eval_scope=scope,
                limit=limit,
                concurrency=concurrency,
                execution_env="modal_cpu_colocated_with_gpu",
                checkpoint_jsonl=ckpt_path,
                extraction_cache_jsonl=ext_cache,
                on_checkpoint=checkpoint_volume.commit.aio,
                shared_embedder=shared_embedder,
                async_nli_fn=async_nli,
                async_gliner_fn=async_gliner,
                async_fused_fn=async_fused,
                reader_client=rd_c,
            )
            run_id = summary["run_id"]
            tasks_csv = (Path("/tmp/modal_v3_runs") / run_id / "tasks.csv").read_text(encoding="utf-8")
            comp_dir = v3_dir / "completed" / slug
            comp_dir.mkdir(parents=True, exist_ok=True)
            (comp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (comp_dir / "tasks.csv").write_text(tasks_csv, encoding="utf-8")
            await checkpoint_volume.commit.aio()
            outputs.append({"label": label, "summary": summary, "tasks_csv": tasks_csv})
        return outputs

    return asyncio.run(_run_all())


V3_MEM2ACT_SUITE: list[tuple[str, str, bool, int]] = [
    ("full_stream_gold1", "full_stream", True, 1),
    ("full_stream_k16", "full_stream", False, 16),
    ("matched_sessions_gold1", "matched_sessions", True, 1),
    ("matched_sessions_k16", "matched_sessions", False, 16),
]


@app.local_entrypoint()
def main(
    phase1_regression: bool = False,
    v3_suite: bool = False,
    families: str = "distractors,corrections,cross_tool",
    dataset_subdir: str = "Mem2ACTBench_small",
    eval_scope: str = "matched_sessions",
    gold_tool_only: bool = True,
    top_k_tools: int = 16,
    limit: int = 0,
    concurrency: int = 16,
) -> None:
    from phase3.eval_mem2act import append_summary_csv
    from phase3_v3.eval_mem2act_v3 import append_detailed_csv

    if phase1_regression:
        out = run_phase1_v3_on_modal.remote(
            families=families,
            concurrency=concurrency,
            limit_configs=limit if limit > 0 else None,
        )
        summary = out["summary"]
        run_dir = Path("results/phase3_v3/phase1_regression") / summary["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "queries.csv").write_text(out["queries_csv"], encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Saved v3 Phase 1 regression locally to: {run_dir.resolve()}")
        return

    def _save_local(out: dict[str, Any]) -> None:
        summary = out["summary"]
        run_dir = Path("results/phase3_v3/runs") / summary["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "tasks.csv").write_text(out["tasks_csv"], encoding="utf-8")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        csv_path = Path("results/phase3_v3/eval_results.csv")
        append_summary_csv(csv_path, summary)
        append_detailed_csv(Path("results/phase3_v3/eval_results_detailed.csv"), summary)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Saved v3 Mem2ActBench run locally to: {run_dir.resolve()}", flush=True)

    if v3_suite:
        outputs = run_mem2act_v3_suite_on_modal.remote(
            dataset_subdir=dataset_subdir,
            limit=limit if limit > 0 else None,
            concurrency=concurrency,
        )
        for out in outputs:
            print(f"\n================ Saved {dataset_subdir} / {out['label']} ================", flush=True)
            _save_local(out)
        return

    out = run_mem2act_v3_on_modal.remote(
        dataset_subdir=dataset_subdir,
        eval_scope=eval_scope,
        gold_tool_only=gold_tool_only,
        top_k_tools=top_k_tools,
        limit=limit if limit > 0 else None,
        concurrency=concurrency,
    )
    _save_local(out)
