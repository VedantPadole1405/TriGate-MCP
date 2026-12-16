"""Run TriGate-SLM (Phase 3 v3 — Zero-LLM Write Path) on exact Phase 1 V2 (`final_060`) checkpoints.

Uses Phase 1's exact manifest, registries, host-supplied task scopes, Reader prompt/schema,
and `score()` evaluator without modifying any frozen Phase 1 or Phase 3 v2/v2.1 files.
Saves outputs strictly under `results/phase3_v3/phase1_regression/`.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from core.config import GateConfig
from core.models import Candidate, Context, Memory, Policy, Scope, Tool
from core.orchestrator import TriGateEngine
from experiment import config_for
from evaluation.phase1_unified_v2 import json_bytes, registry_views, score as phase1_score
from evaluation.phase1_v2_support import normalize_reader, reader_schema
from memory.memory_store import MemoryStore
from phase3.eval_phase1_regression import PHASE1_READER_PROMPT, PHASE1_TRIGATE_R_REF, _phase1_policy
from phase3.stage3_extractor import CachedBatchEmbedder, ToolShortlister
from phase3_v3.slm_extractor import TriGateSlmExtractor


async def resolve_v3_modal_clients_async(
    *,
    modal_app: str = "trigate-phase3-v3-gpu",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    reader_url: str | None = None,
) -> tuple[Any, OpenAI]:
    import modal

    slm_cls = modal.Cls.from_name(modal_app, "SlmEncoderService")
    slm_svc = slm_cls()
    if not reader_url:
        fn_name = "qwen_reader_32b" if "32b" in reader_model.lower() else "qwen_reader_7b"
        rd_fn = modal.Function.from_name(modal_app, fn_name)
        reader_url = await rd_fn.get_web_url.aio()
    if not reader_url:
        raise RuntimeError(f"Modal web endpoint not found for '{modal_app}'. Deploy phase3_v3/modal_services_v3.py first.")
    rd_client = OpenAI(base_url=reader_url.rstrip("/") + "/v1", api_key="modal-vllm", timeout=300.0)
    return slm_svc, rd_client


async def run_phase1_v3_regression(
    *,
    manifest_path: Path,
    out_dir: Path,
    families: Sequence[str] = ("distractors", "corrections", "cross_tool"),
    gate_mode: str = "rules_only",
    ig_threshold: float = 0.60,
    top_k_tools: int = 16,
    ingest_top_k: int = 12,
    modal_app: str = "trigate-phase3-v3-gpu",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    concurrency: int = 16,
    limit_configs: int | None = None,
    execution_env: str = "local_mac_to_modal_gpu",
    # Ablation & threshold sensitivity hooks (default = full locked TriGate-SLM v3)
    ablation_name: str = "full",
    use_nli: bool = True,
    use_forget_gate: bool = True,
    nli_other_thr: float = 0.35,
    nli_hyp_thr: float = 0.50,
    # Offline unit test hooks & suite-level embedder reuse
    shared_embedder: CachedBatchEmbedder | None = None,
    embed_batch_fn=None,
    async_embed_batch_fn=None,
    nli_fn=None,
    async_nli_fn=None,
    gliner_fn=None,
    async_gliner_fn=None,
    reader_client=None,
) -> dict[str, Any]:
    wall_start = perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    fam_set = set(families)
    selected_tasks = [t for t in manifest["tasks"] if t["case"]["family"] in fam_set]
    if limit_configs is not None:
        selected_tasks = selected_tasks[:limit_configs]

    if (
        (shared_embedder is None and embed_batch_fn is None and async_embed_batch_fn is None)
        or (use_nli and nli_fn is None and async_nli_fn is None)
        or (gliner_fn is None and async_gliner_fn is None)
        or reader_client is None
    ):
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
        async_embed_batch_fn = async_embed_batch_fn or (lambda texts: slm_svc.embed_batch.remote.aio(texts))
        async_nli_fn = async_nli_fn or (lambda p, h: slm_svc.nli_score.remote.aio(p, h))
        async_gliner_fn = async_gliner_fn or (lambda text, labels, thr: slm_svc.extract_spans.remote.aio(text, labels, thr))
        reader_client = reader_client or rd_c

    embedder = shared_embedder if shared_embedder is not None else CachedBatchEmbedder(embed_batch_fn, async_embed_batch_fn=async_embed_batch_fn)
    gate_cfg = config_for(gate_mode, base=GateConfig(theta_I=ig_threshold, novelty_mode="key_scope"))
    policy = _phase1_policy()

    all_tool_texts: list[str] = []
    for task in selected_tasks:
        for spec in task["registry"]:
            t_obj = Tool.from_mcp(spec, keys=spec.get("keys", {}))
            all_tool_texts.append(t_obj.semantic_text)
            for f in t_obj.all_fields:
                all_tool_texts.append(f.semantic_text)
    await embedder.aprecompute(all_tool_texts)

    sem = asyncio.Semaphore(max(1, concurrency))
    prog_lock = asyncio.Lock()
    done_configs = 0

    async def eval_config(cfg_idx: int, task: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        nonlocal done_configs
        async with sem:
            group = task["group"]
            case = task["case"]
            registry = task["registry"]
            tools = [Tool.from_mcp(spec, keys=spec.get("keys", {})) for spec in registry]
            tool_by_name = {t.name: t for t in tools}

            shortlister = ToolShortlister(tools, embedder, precompute_sync=False)
            await shortlister.abuild_index()
            extractor = TriGateSlmExtractor(
                shortlister,
                nli_fn=nli_fn,
                async_nli_fn=async_nli_fn,
                gliner_fn=gliner_fn,
                async_gliner_fn=async_gliner_fn,
                ingest_top_k=min(ingest_top_k, len(tools)),
                scoped_keys=False,
                allow_open_keys=False,
                default_scope_level="task",
                use_nli=use_nli,
                nli_other_thr=nli_other_thr,
                nli_hyp_thr=nli_hyp_thr,
            )

            ctx = Context("synthetic-user", "synthetic-account", "session1", case["case_id"])
            host_scope = Scope(ctx.user, ctx.account, "task", ctx.task)
            engine = TriGateEngine(embedder, policy, gate_cfg, store=MemoryStore())

            prior: list[str] = []
            pending_ingest_ms = 0.0
            pending_nli_ms = 0.0
            pending_gliner_ms = 0.0
            pending_dropped_nli = 0
            pending_emitted = 0
            pending_corr = 0
            query_index = 0
            history_seen = 0
            rows: list[dict[str, Any]] = []

            for ev_idx, ev in enumerate(case["events"]):
                now = 1_800_000_000.0 + ev_idx
                if ev["kind"] == "message":
                    msg = ev["text"]
                    history_seen += 1
                    active_map = {m.key: m.value for m in engine.store.snapshot(ctx, policy) if m.active}
                    ext, turn_tools, st = await extractor.aextract_turn(
                        msg, prior, ctx, now=now, active_memories=active_map
                    )
                    scoped_cands = [
                        Candidate(
                            memory=Memory(
                                key=c.memory.key,
                                value=c.memory.value,
                                scope=host_scope,
                                timestamp=now,
                                confidence=c.memory.confidence,
                                source="user",
                            ),
                            evidence=c.evidence,
                            durable_intent=False,
                        )
                        for c in ext.candidates
                    ]
                    cands_eff = (
                        scoped_cands
                        if use_forget_gate
                        else [c for c in scoped_cands if c.memory.identity not in engine.store._records]
                    )
                    if cands_eff or not gate_cfg.rules_only:
                        to_embed = [ext.intent] + [c.memory.semantic_text for c in cands_eff]
                        await embedder.aprecompute(to_embed)
                        t_g = perf_counter()
                        engine.process(ext.intent or msg, cands_eff, turn_tools, ctx, now=now)
                        g_ms = (perf_counter() - t_g) * 1000.0
                    else:
                        g_ms = 0.0
                    pending_nli_ms += st.nli_ms
                    pending_gliner_ms += st.gliner_ms
                    pending_ingest_ms += st.shortlist_ms + st.nli_ms + st.gliner_ms + st.bind_ms + g_ms
                    pending_dropped_nli += st.clauses_dropped_nli
                    pending_emitted += st.candidates_emitted
                    pending_corr += st.candidates_correction
                    prior.append(msg)
                    continue

                query_index += 1
                q_text = ev["text"]
                active_keys = [m.key for m in engine.store.snapshot(ctx, policy) if m.active]
                q_tools, sl_ms = await shortlister.ashortlist(
                    q_text, top_k=min(top_k_tools, len(tools)), active_memory_keys=active_keys
                )
                snap_q = engine.store.snapshot(ctx, policy)
                await embedder.aprecompute([q_text] + [m.semantic_text for m in snap_q])
                t_ret = perf_counter()
                turn = engine.process(q_text, [], q_tools, ctx, now=now)
                ret_ms = (perf_counter() - t_ret) * 1000.0
                context = turn.late_context

                t_rd = perf_counter()
                rd_resp = await asyncio.to_thread(
                    reader_client.chat.completions.create,
                    model=reader_model,
                    temperature=0,
                    max_tokens=512,
                    messages=[
                        {"role": "system", "content": PHASE1_READER_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"query": q_text, "tools": registry_views(q_tools), "memory_context": context},
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "phase1_reader_v3", "strict": True, "schema": reader_schema()},
                    },
                )
                rd_ms = (perf_counter() - t_rd) * 1000.0
                r_usage = getattr(rd_resp, "usage", None)
                r_in = int(getattr(r_usage, "prompt_tokens", 0) or 0)
                r_out = int(getattr(r_usage, "completion_tokens", 0) or 0)

                try:
                    raw_rd = json.loads(rd_resp.choices[0].message.content or "{}")
                    norm_rd = normalize_reader(raw_rd)
                except Exception:
                    norm_rd = {
                        "action": "clarify",
                        "tool": None,
                        "arguments": {},
                        "missing_fields": [],
                        "_format_errors": ["json_or_schema_error"],
                    }

                sc = phase1_score(norm_rd, ev, tool_by_name)
                q_ms = sl_ms + ret_ms + rd_ms
                c_ms = pending_ingest_ms + q_ms
                rows.append(
                    {
                        "run_id": run_id,
                        "group": group,
                        "case_id": case["case_id"],
                        "family": case["family"],
                        "history_messages": case["history_messages"],
                        "tool_count": len(tools),
                        "query_index": query_index,
                        "history_messages_seen": history_seen,
                        "arm": "TriGate-SLM-v3",
                        "shortlist_hit": int(any(t.name == ev["target_tool"] for t in q_tools)),
                        "strict_task_success": sc["strict_task_success"],
                        "task_success": sc["task_success"],
                        "tool_selection_correct": sc["tool_selection_correct"],
                        "parameter_exact_match": sc["parameter_exact_match"],
                        "parameter_accuracy": sc["parameter_accuracy"],
                        "parameter_precision": sc["parameter_precision"],
                        "parameter_f1": sc["parameter_f1"],
                        "schema_valid_call": sc["schema_valid_call"],
                        "unnecessary_clarification": sc["unnecessary_clarification"],
                        "stale_argument_query": sc["stale_argument_query"],
                        "unsupported_for_task_query": sc["unsupported_for_task_query"],
                        "wrong_tool_call": sc["wrong_tool_call"],
                        "malformed_response": int(sc["malformed_response"]),
                        "reader_memory_context_bytes": json_bytes(context),
                        "stored_records": len(snap_q),
                        "write_llm_input_tokens": 0,
                        "write_llm_output_tokens": 0,
                        "reader_input_tokens": r_in,
                        "reader_output_tokens": r_out,
                        "nli_ms_since_query": round(pending_nli_ms, 2),
                        "gliner_ms_since_query": round(pending_gliner_ms, 2),
                        "dropped_nli_since_query": pending_dropped_nli,
                        "corrections_detected_since_query": pending_corr,
                        "emitted_candidates_since_query": pending_emitted,
                        "query_ms": round(q_ms, 2),
                        "cycle_ms": round(c_ms, 2),
                        "expected_tool": sc["expected_tool"],
                        "predicted_tool": sc["predicted_tool"],
                        "gold_arguments": json.dumps(sc["gold_arguments"], ensure_ascii=False),
                        "predicted_arguments": json.dumps(sc["predicted_arguments"], ensure_ascii=False),
                    }
                )
                pending_ingest_ms = pending_nli_ms = pending_gliner_ms = 0.0
                pending_dropped_nli = pending_emitted = pending_corr = 0

            async with prog_lock:
                done_configs += 1
                ok_cfg = sum(r["strict_task_success"] for r in rows)
                if done_configs <= 5 or done_configs % 10 == 0 or done_configs == len(selected_tasks):
                    print(
                        f"[v3 {done_configs}/{len(selected_tasks)}] {group}/{case['family']} "
                        f"{case['case_id']} (tools={len(tools)}) strict_success={ok_cfg}/{len(rows)}",
                        flush=True,
                    )
            return cfg_idx, rows

    gathered = await asyncio.gather(*(eval_config(i, t) for i, t in enumerate(selected_tasks)))
    gathered.sort(key=lambda x: x[0])
    all_rows = [r for _, rs in gathered for r in rs]
    wall_s = perf_counter() - wall_start

    def _safe_mean(vals: Sequence[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(mean(clean), 6) if clean else None

    by_family: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in all_rows}):
        frows = [r for r in all_rows if r["family"] == fam]
        n_f = len(frows)
        ok_f = sum(r["strict_task_success"] for r in frows)
        ref_rate = PHASE1_TRIGATE_R_REF.get(fam, {}).get("strict_success")
        by_family[fam] = {
            "n_checkpoints": n_f,
            "strict_success_count": ok_f,
            "strict_success_rate": round(ok_f / n_f, 6) if n_f else 0.0,
            "phase1_trigate_r_rate": round(ref_rate, 6) if ref_rate is not None else None,
            "delta_vs_phase1_pp": round((ok_f / n_f - ref_rate) * 100.0, 2) if (n_f and ref_rate is not None) else None,
            "parameter_f1": _safe_mean([r["parameter_f1"] for r in frows]),
            "parameter_recall": _safe_mean([r["parameter_accuracy"] for r in frows]),
            "stale_argument_rate": _safe_mean([r["stale_argument_query"] for r in frows]),
            "unnecessary_clarification_rate": _safe_mean([r["unnecessary_clarification"] for r in frows]),
            "wrong_tool_call_rate": _safe_mean([r["wrong_tool_call"] for r in frows]),
            "dropped_nli_total": sum(r["dropped_nli_since_query"] for r in frows),
            "corrections_detected_total": sum(r["corrections_detected_since_query"] for r in frows),
            "mean_context_bytes": round(mean(r["reader_memory_context_bytes"] for r in frows), 2),
            "mean_query_ms": round(mean(r["query_ms"] for r in frows), 2),
            "mean_cycle_ms": round(mean(r["cycle_ms"] for r in frows), 2),
        }

    q_ms_all = [r["query_ms"] for r in all_rows]
    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_env": execution_env,
        "architecture": "TriGate-SLM-v3 (Zero-LLM Write Path: DeBERTa-v3-NLI + GLiNER + BGE-M3)",
        "ablation": ablation_name,
        "use_nli": use_nli,
        "use_forget_gate": use_forget_gate,
        "nli_other_thr": nli_other_thr,
        "nli_hyp_thr": nli_hyp_thr,
        "manifest_source": str(manifest_path),
        "families": list(families),
        "gate_mode": gate_mode,
        "ig_threshold": ig_threshold,
        "write_llm_model": None,
        "nli_model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "gliner_model": "urchade/gliner_medium-v2.1",
        "embed_model": "BAAI/bge-m3",
        "reader_model": reader_model,
        "n_configs": len(selected_tasks),
        "n_checkpoints": len(all_rows),
        "overall_strict_success_count": sum(r["strict_task_success"] for r in all_rows),
        "overall_strict_success_rate": round(mean(r["strict_task_success"] for r in all_rows), 6) if all_rows else 0.0,
        "overall_parameter_f1": _safe_mean([r["parameter_f1"] for r in all_rows]),
        "overall_stale_argument_count": sum(int(r["stale_argument_query"] or 0) for r in all_rows),
        "overall_unnecessary_clarification_count": sum(int(r["unnecessary_clarification"] or 0) for r in all_rows),
        "overall_wrong_tool_count": sum(int(r["wrong_tool_call"] or 0) for r in all_rows),
        "total_dropped_nli": sum(r["dropped_nli_since_query"] for r in all_rows),
        "total_write_llm_input_tokens": 0,
        "total_write_llm_output_tokens": 0,
        "total_reader_input_tokens": sum(r["reader_input_tokens"] for r in all_rows),
        "total_reader_output_tokens": sum(r["reader_output_tokens"] for r in all_rows),
        "total_llm_tokens": sum(r["reader_input_tokens"] + r["reader_output_tokens"] for r in all_rows),
        "mean_context_bytes": round(mean(r["reader_memory_context_bytes"] for r in all_rows), 2) if all_rows else 0.0,
        "mean_query_ms": round(mean(q_ms_all), 2) if q_ms_all else 0.0,
        "p50_query_ms": round(float(np.percentile(q_ms_all, 50)), 2) if q_ms_all else 0.0,
        "p95_query_ms": round(float(np.percentile(q_ms_all, 95)), 2) if q_ms_all else 0.0,
        "total_wall_s": round(wall_s, 2),
        "by_family": by_family,
    }

    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with (run_dir / "queries.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results/phase3_v3/phase1_regression"))
    p.add_argument("--families", default="distractors,corrections,cross_tool")
    p.add_argument("--modal-app", default="trigate-phase3-v3-gpu")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit-configs", type=int)
    args = p.parse_args()
    summary = asyncio.run(
        run_phase1_v3_regression(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            families=[f.strip() for f in args.families.split(",") if f.strip()],
            modal_app=args.modal_app,
            concurrency=args.concurrency,
            limit_configs=args.limit_configs,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
