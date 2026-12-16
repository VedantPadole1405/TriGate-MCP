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
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    suite_mode: str = "all4",
    limit: int | None = None,
    concurrency: int = 16,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> list[dict[str, Any]]:
    """Run Mem2ActBench sweeps in one worker so the embedding cache is warm across all sweeps!"""
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3.stage3_extractor import CachedBatchEmbedder
    from phase3_v3.eval_mem2act_v3 import run_mem2act_v3_evaluation
    from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async

    async def _run_all() -> list[dict[str, Any]]:
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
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
        reader_tag = "32b" if "32b" in reader_model.lower() else "7b"
        selected_suite = MUST_HAVE_2_SUITE if suite_mode == "must_have_2" else V3_MEM2ACT_SUITE

        outputs: list[dict[str, Any]] = []
        for label, scope, gold1, tk in selected_suite:
            print(
                f"\n================ [v3.1-suite/{reader_tag}] Running {dataset_subdir} / {label} "
                f"(reader={reader_model}, warm_emb_cache={len(shared_embedder._cache)}) ================",
                flush=True,
            )
            scope_tag = f"{scope}_gold1" if gold1 else scope
            slug = re.sub(
                r"[^a-zA-Z0-9_.-]+",
                "_",
                f"{dataset_subdir}_{scope_tag}_trigate_slm_v31_{reader_tag}_k{1 if gold1 else tk}_n{limit or 'all'}",
            )
            ckpt_path = v3_dir / f"{slug}.jsonl"
            summary = await run_mem2act_v3_evaluation(
                dataset_dir=Path("/app/data/Mem2ActBench") / dataset_subdir,
                results_csv=Path("/tmp/modal_v3_eval.csv"),
                out_dir=Path("/tmp/modal_v3_runs"),
                modal_app=modal_app,
                reader_model=reader_model,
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


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_latency_microbench_v3_on_modal(
    *,
    dataset_subdir: str = "Mem2ACTBench_small",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    n_write_turns: int = 100,
    n_queries: int = 50,
    warmup: int = 3,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> dict[str, Any]:
    """Must-Have 3: Clean concurrency=1 warm latency microbenchmark (zero queueing, zero cold-start skew)."""
    import sys as _sys
    from datetime import datetime, timezone
    from time import perf_counter
    from uuid import uuid4

    import numpy as np
    from rank_bm25 import BM25Okapi

    _sys.path.insert(0, "/app")
    from core.models import Context, Scope, Tool
    from core.orchestrator import TriGateEngine
    from mcp_adapter import discover
    from memory.memory_store import MemoryStore
    from phase3.eval_mem2act import (
        READER_PROMPT,
        _gold_tool_name,
        _rank_hybrid_snippets,
        build_gate_config,
        default_policy,
        reader_json_schema,
    )
    from phase3.fastmcp_server import LocalFastMCPClient, build_mem2act_mcp_server
    from phase3.schema_utils import load_mem2act_split, make_canonical_keys
    from phase3.stage3_extractor import (
        CachedBatchEmbedder,
        ToolShortlister,
        _tokenize,
        decode_scoped_key,
        resolve_hierarchical_hints,
    )
    from phase3_v3.eval_mem2act_v3 import (
        _deserialize_slm,
        _parallel_aprecompute,
        _pct_stats,
        _process_turn_scoped,
        project_tools_for_scoped_candidates_v3,
    )
    from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async
    from phase3_v3.slm_extractor import TriGateSlmExtractor

    async def _run() -> dict[str, Any]:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        sessions, qa_tasks, registry_specs = load_mem2act_split(Path("/app/data/Mem2ActBench") / dataset_subdir)
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
        async_embed = lambda texts: slm_svc.embed_batch.remote.aio(texts)
        async_fused = lambda turn_text, clauses, labels, hyps, thr: slm_svc.analyze_clauses_fused.remote.aio(
            turn_text, clauses, labels, hyps, thr
        )
        embedder = CachedBatchEmbedder(None, async_embed_batch_fn=async_embed, max_entries=262144)
        mcp_server, _ = build_mem2act_mcp_server(registry_specs)
        spec_keys = {s["name"]: make_canonical_keys(s) for s in registry_specs}
        gate_cfg = build_gate_config("rules_only", 0.60, None)
        policy = default_policy()

        async with LocalFastMCPClient(mcp_server) as mcp_client:
            tools: list[Tool] = await discover(
                mcp_client,
                configure=lambda raw: Tool.from_mcp(
                    raw,
                    keys=spec_keys.get(raw["name"] if isinstance(raw, dict) else getattr(raw, "name", ""), {}),
                ),
            )
            tool_by_name = {t.name: t for t in tools}
            field_index: dict[str, list[tuple[Tool, Any]]] = {}
            for t in tools:
                for f in t.all_fields:
                    field_index.setdefault(f.key, []).append((t, f))
            shortlister = ToolShortlister(tools, embedder, precompute_sync=False)
            await shortlister.abuild_index()
            extractor = TriGateSlmExtractor(
                shortlister,
                async_fused_fn=async_fused,
                ingest_top_k=12,
                scoped_keys=True,
                allow_open_keys=True,
                default_scope_level="persistent",
            )

            # ---- 1. Warmup GPU containers (discarded from all stats!) ----
            print(f"[microbench] Warming up T4 + Reader ({reader_model}) with {warmup} discarded calls...", flush=True)
            for wi in range(warmup):
                await slm_svc.embed_batch.remote.aio([f"warmup embedding query {wi}"])
                await slm_svc.analyze_clauses_fused.remote.aio(
                    f"My warmup trip destination is Berlin on day {wi}.",
                    [f"My warmup trip destination is Berlin on day {wi}."],
                    ["city", "date"],
                    ["This is about my own real plan, fact, or preference.", "This is about someone else, not me.", "This describes an article, book, or hypothetical scenario.", "I am changing or updating my previous choice.", "This is casual chitchat about a hobby or everyday errand."],
                    0.30,
                )
                await asyncio.to_thread(
                    rd_c.chat.completions.create,
                    model=reader_model,
                    temperature=0,
                    max_tokens=16,
                    messages=[{"role": "user", "content": f"Reply OK ({wi})"}],
                )
            print("[microbench] Warmup complete!", flush=True)

            # ---- 2. Live uncached concurrency=1 WRITE latency (n_write_turns real user turns) ----
            write_store = MemoryStore()
            write_total_ms: list[float] = []
            write_fused_rpc_ms: list[float] = []
            write_gate_ms_list: list[float] = []
            clock = 1_800_000_000.0
            collected = 0
            for s_idx, sess in enumerate(sessions):
                if collected >= n_write_turns:
                    break
                ctx = Context("bench_u", "mem2act-acct", sess["session_id"], f"t_{s_idx}")
                prior: list[str] = []
                for turn in sess.get("turns", []):
                    if turn.get("role") != "user":
                        continue
                    content = (turn.get("content") or "").strip()
                    if not content:
                        continue
                    clock += 1.0
                    # Ensure turn text is not cached so write path is 100% live!
                    embedder._cache.pop(content, None)
                    t0 = perf_counter()
                    active_map = {m.key: m.value for m in write_store._records.values() if m.active}
                    ext, ttools, st = await extractor.aextract_turn(content, prior, ctx, now=clock, active_memories=active_map)
                    t_ext_ms = (perf_counter() - t0) * 1000.0
                    g_ms = 0.0
                    if ext.candidates:
                        gtools = project_tools_for_scoped_candidates_v3(ttools, ext.candidates, tools, field_index=field_index)
                        await embedder.aprecompute(
                            [ext.intent]
                            + [c.memory.semantic_text for c in ext.candidates]
                            + [gt.semantic_text for gt in gtools]
                            + [gf.semantic_text for gt in gtools for gf in gt.all_fields]
                        )
                        tg0 = perf_counter()
                        _process_turn_scoped(write_store, embedder, policy, gate_cfg, ext.intent, ext.candidates, gtools, ctx, now=clock)
                        g_ms = (perf_counter() - tg0) * 1000.0
                    tot_w = (perf_counter() - t0) * 1000.0
                    write_total_ms.append(tot_w)
                    write_fused_rpc_ms.append(t_ext_ms)
                    write_gate_ms_list.append(g_ms)
                    prior.append(content)
                    collected += 1
                    if collected % 25 == 0 or collected == n_write_turns:
                        print(f"[microbench-write] {collected}/{n_write_turns} turns (last={tot_w:.1f}ms, gate={g_ms:.1f}ms)", flush=True)
                    if collected >= n_write_turns:
                        break

            # ---- 3. Load full_stream store (429 sessions) for realistic concurrency=1 QUERY latency ----
            v3_dir = Path(CHECKPOINT_DIR) / "v3"
            ext_cache = v3_dir / f"session_extractions_slm_v31_{dataset_subdir}.jsonl"
            if not ext_cache.exists():
                ext_cache = v3_dir / f"session_extractions_slm_v3_{dataset_subdir}.jsonl"
            sess_cache: dict[int, list[dict[str, Any]]] = {}
            for line in ext_cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    sess_cache[int(rec["session_idx"])] = list(rec["turns"])
            print(f"[microbench] Building 429-session full_stream index from {ext_cache.name} ({len(sess_cache)} sessions)...", flush=True)
            dummy_ctx = Context("mem2act_user", "mem2act-acct", "pre", "pre")
            pre_texts: list[str] = []
            for s_idx in range(len(sessions)):
                for rec in sess_cache.get(s_idx, []):
                    if rec.get("intent"):
                        pre_texts.append(str(rec["intent"]))
                    if rec.get("candidates"):
                        ep, tp, _ = _deserialize_slm(rec, tool_by_name=tool_by_name, ctx=dummy_ctx, now=clock)
                        for c in ep.candidates:
                            pre_texts.append(c.memory.semantic_text)
                        for gt in project_tools_for_scoped_candidates_v3(tp, ep.candidates, tools, field_index=field_index):
                            pre_texts.append(gt.semantic_text)
                            for gf in gt.all_fields:
                                pre_texts.append(gf.semantic_text)
            await _parallel_aprecompute(embedder, pre_texts, chunk_size=64, max_parallel=4)
            shared_store = MemoryStore()
            snippets_by_id: dict[tuple[str, Scope], str] = {}
            clk_s = 1_800_000_000.0
            for s_idx, sess in enumerate(sessions):
                ctx = Context("mem2act_user", "mem2act-acct", sess["session_id"], f"t_{s_idx}")
                for rec in sess_cache.get(s_idx, []):
                    clk_s += 1.0
                    ext, ttools, st = _deserialize_slm(rec, tool_by_name=tool_by_name, ctx=ctx, now=clk_s)
                    if ext.candidates:
                        gtools = project_tools_for_scoped_candidates_v3(ttools, ext.candidates, tools, field_index=field_index)
                        _process_turn_scoped(shared_store, embedder, policy, gate_cfg, ext.intent, ext.candidates, gtools, ctx, now=clk_s)
                        for c in ext.candidates:
                            r = shared_store._records.get(c.memory.identity)
                            if r is not None and r.active and st.source_snippet:
                                snippets_by_id[c.memory.identity] = st.source_snippet
            base_ctx = Context("mem2act_user", "mem2act-acct", "eval_idx", "eval_idx")
            active_snaps = [m for m in shared_store._records.values() if m.active and base_ctx.owns(m.scope)]
            rec_by_key: dict[str, list[Any]] = {}
            for m in active_snaps:
                rec_by_key.setdefault(m.key, []).append(m)
            conf_by_key: dict[str, set[tuple[str, Scope]]] = {}
            for cid in shared_store._conflicts:
                conf_by_key.setdefault(cid[0], set()).add(cid)
            await _parallel_aprecompute(embedder, [m.semantic_text for m in active_snaps], chunk_size=64, max_parallel=4)
            mem_mat = np.asarray(await embedder.aembed_many([m.semantic_text for m in active_snaps]), dtype=np.float16)
            active_ids = {m.identity for m in active_snaps}
            active_snips = list(dict.fromkeys(snippets_by_id[mid] for mid in active_ids if mid in snippets_by_id))
            await _parallel_aprecompute(embedder, active_snips, chunk_size=64, max_parallel=4)
            snip_mat = np.asarray(await embedder.aembed_many(active_snips), dtype=np.float16) if active_snips else None
            snip_bm25 = BM25Okapi([_tokenize(s) for s in active_snips]) if active_snips else None
            active_domains = list(dict.fromkeys(d for m in active_snaps for d in [decode_scoped_key(m.key)[0]] if d))
            active_keys = [m.key for m in active_snaps]
            print(f"[microbench] Index ready: {len(active_snaps)} active fp16 records, {len(active_snips)} snippets.", flush=True)

            # ---- 4. Sequential concurrency=1 QUERY benchmarks (N=1 and N=235) ----
            query_results: dict[str, Any] = {}
            for mode_label, gold1 in [("full_stream_N1", True), ("full_stream_N235", False)]:
                ret_ms_l: list[float] = []
                rd_ms_l: list[float] = []
                mcp_ms_l: list[float] = []
                e2e_ms_l: list[float] = []
                for qi, task in enumerate(qa_tasks[:n_queries]):
                    query = task["query"]
                    gold_name = _gold_tool_name(task, tool_by_name)
                    q_ctx = Context("mem2act_user", "mem2act-acct", f"mb_{qi}", f"mb_{qi}")
                    now_q = clk_s + 10_000.0 + qi
                    # Evict query string so query embedding is 100% LIVE (uncached)!
                    embedder._cache.pop(query, None)
                    t_q0 = perf_counter()
                    if gold1:
                        q_tools = [tool_by_name[gold_name]]
                    else:
                        q_tools, _ = await shortlister.ashortlist(query, top_k=16, active_memory_keys=active_keys)
                    q_vec = np.asarray((await embedder.aembed_many([query]))[0], dtype=np.float32)
                    tool_keys = {f.key for t in q_tools for f in t.all_fields}
                    q_local = MemoryStore()
                    for tk in tool_keys:
                        for m in rec_by_key.get(tk, ()):
                            q_local._records[m.identity] = m
                        for cid in conf_by_key.get(tk, ()):
                            q_local._conflicts.add(cid)
                    q_eng = TriGateEngine(embedder, policy, gate_cfg, store=q_local)
                    turn_res = q_eng.process(query, [], q_tools, q_ctx, now=now_q)
                    q_doms = shortlister.infer_query_domains(query, q_vec, active_domain_tags=active_domains)
                    hier_hints = resolve_hierarchical_hints(
                        q_tools, active_snaps, query=query, query_domains=q_doms,
                        tool_domains_by_name=shortlister.tool_domains_by_name,
                        ctx=q_ctx, now=now_q, policy=policy, cfg=gate_cfg, conflicts=set(shared_store._conflicts),
                    )
                    merged_hints = dict(hier_hints)
                    for tn, tc in turn_res.late_context.items():
                        merged_hints.setdefault(tn, tc)
                    sims = mem_mat.astype(np.float32) @ q_vec
                    order = np.argsort(-sims).tolist()
                    bounded_kv: dict[str, Any] = {}
                    q_dom_set = set(q_doms)
                    for idx_m in order:
                        if len(bounded_kv) >= 15:
                            break
                        m = active_snaps[idx_m]
                        d_tag, _, p_key = decode_scoped_key(m.key)
                        if p_key in tool_keys and (d_tag is None or d_tag in q_dom_set):
                            bounded_kv[m.key] = m.value
                    for idx_m in order:
                        if len(bounded_kv) >= 25:
                            break
                        bounded_kv.setdefault(active_snaps[idx_m].key, active_snaps[idx_m].value)
                    top_snips = (
                        _rank_hybrid_snippets(query, q_vec, active_snips, snip_mat.astype(np.float32), bm25=snip_bm25, top_k=6)
                        if snip_mat is not None
                        else []
                    )
                    ret_ms = (perf_counter() - t_q0) * 1000.0

                    tool_views = [{"name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in q_tools]
                    r_schema = reader_json_schema([t.name for t in q_tools])
                    mem_ctx = {"tool_hints": merged_hints, "validated_memory_kv": bounded_kv, "validated_source_snippets": top_snips}
                    payload = json.dumps({"query": query, "tools": tool_views, "memory_context": mem_ctx}, ensure_ascii=False)
                    t_rd0 = perf_counter()
                    rd_resp = await asyncio.to_thread(
                        rd_c.chat.completions.create,
                        model=reader_model,
                        temperature=0,
                        max_tokens=768,
                        messages=[{"role": "system", "content": READER_PROMPT}, {"role": "user", "content": payload}],
                        response_format={"type": "json_schema", "json_schema": {"name": "mem2act_mb", "strict": True, "schema": r_schema}},
                    )
                    rd_ms = (perf_counter() - t_rd0) * 1000.0
                    mcp_ms = 0.0
                    try:
                        raw_rd = json.loads(rd_resp.choices[0].message.content or "{}")
                    except json.JSONDecodeError:
                        raw_rd = {}
                    sel = next((t for t in q_tools if t.name == raw_rd.get("tool")), None)
                    if sel is not None and raw_rd.get("action") == "call":
                        p_args = {p["name"]: p["value"] for p in raw_rd.get("arguments", []) if isinstance(p, dict) and "name" in p}
                        t_m0 = perf_counter()
                        await mcp_client.call_tool(sel.name, arguments=p_args)
                        mcp_ms = (perf_counter() - t_m0) * 1000.0
                    e2e_ms = ret_ms + rd_ms + mcp_ms
                    ret_ms_l.append(ret_ms)
                    rd_ms_l.append(rd_ms)
                    mcp_ms_l.append(mcp_ms)
                    e2e_ms_l.append(e2e_ms)
                    if (qi + 1) % 10 == 0 or (qi + 1) == n_queries:
                        print(f"[microbench-{mode_label}] {qi+1}/{n_queries} ret={ret_ms:.1f}ms rd={rd_ms:.1f}ms mcp={mcp_ms:.1f}ms e2e={e2e_ms:.1f}ms", flush=True)

                r_mean, r_p50, r_p95 = _pct_stats(ret_ms_l)
                rd_mean, rd_p50, rd_p95 = _pct_stats(rd_ms_l)
                m_mean, m_p50, m_p95 = _pct_stats(mcp_ms_l)
                e_mean, e_p50, e_p95 = _pct_stats(e2e_ms_l)
                query_results[mode_label] = {
                    "n_queries": len(e2e_ms_l),
                    "retrieval_ms": {"mean": r_mean, "p50": r_p50, "p95": r_p95},
                    "reader_ms": {"mean": rd_mean, "p50": rd_p50, "p95": rd_p95},
                    "mcp_call_ms": {"mean": m_mean, "p50": m_p50, "p95": m_p95},
                    "e2e_query_ms": {"mean": e_mean, "p50": e_p50, "p95": e_p95},
                }

        wt_mean, wt_p50, wt_p95 = _pct_stats(write_total_ms)
        wf_mean, wf_p50, wf_p95 = _pct_stats(write_fused_rpc_ms)
        wg_mean, wg_p50, wg_p95 = _pct_stats(write_gate_ms_list)
        report = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_split": dataset_subdir,
            "reader_model": reader_model,
            "concurrency": 1,
            "warmup_discarded": warmup,
            "active_fp16_records_indexed": len(active_snaps),
            "active_snippets_indexed": len(active_snips),
            "write_live_uncached": {
                "n_turns": len(write_total_ms),
                "total_write_ms": {"mean": wt_mean, "p50": wt_p50, "p95": wt_p95},
                "fused_encoder_rpc_ms": {"mean": wf_mean, "p50": wf_p50, "p95": wf_p95},
                "gate_ms": {"mean": wg_mean, "p50": wg_p50, "p95": wg_p95},
            },
            "query_live_uncached": query_results,
        }
        out_p = Path(CHECKPOINT_DIR) / "v3" / f"latency_microbench_{run_id}.json"
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        await checkpoint_volume.commit.aio()
        return report

    return asyncio.run(_run())


V3_MEM2ACT_SUITE: list[tuple[str, str, bool, int]] = [
    ("full_stream_gold1", "full_stream", True, 1),
    ("full_stream_k16", "full_stream", False, 16),
    ("matched_sessions_gold1", "matched_sessions", True, 1),
    ("matched_sessions_k16", "matched_sessions", False, 16),
]

MUST_HAVE_2_SUITE: list[tuple[str, str, bool, int]] = [
    ("full_stream_gold1", "full_stream", True, 1),
    ("full_stream_k16", "full_stream", False, 16),
    ("matched_sessions_gold1", "matched_sessions", True, 1),
]

# Mem2ActBench Component Ablations (all on Mem2ACTBench_small, 400 tasks, Qwen2.5-7B-Instruct)
# Each dict specifies (label, eval_scope, gold_tool_only, top_k_tools, ext_cache_tag, kwargs)
MEM2ACT_ABLATION_SPECS: list[dict[str, Any]] = [
    {
        "label": "no_forget_gate",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "v31",
        "kwargs": {"use_forget_gate": False},
    },
    {
        "label": "no_scoping",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "v31",
        "kwargs": {"use_scoped_keys": False},
    },
    {
        "label": "no_domain_routing",
        "eval_scope": "full_stream",
        "gold_tool_only": False,
        "top_k_tools": 16,
        "ext_cache_tag": "v31",
        "kwargs": {"use_domain_routing": False},
    },
    {
        "label": "no_snippets",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "v31",
        "kwargs": {"use_snippets": False},
    },
    {
        "label": "fp32_vectors",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "v31",
        "kwargs": {"embed_dtype": "float32"},
    },
    {
        "label": "no_regex_codes",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "ablation_no_regex",
        "kwargs": {"use_regex_codes": False},
    },
    {
        "label": "no_nli",
        "eval_scope": "full_stream",
        "gold_tool_only": True,
        "top_k_tools": 1,
        "ext_cache_tag": "ablation_no_nli",
        "kwargs": {"use_nli": False},
    },
]

STRESS_ABLATION_SPECS: list[dict[str, Any]] = [
    {"label": "stress_no_nli", "families": "distractors,corrections,cross_tool", "kwargs": {"use_nli": False}},
    {"label": "stress_no_forget_gate", "families": "distractors,corrections,cross_tool", "kwargs": {"use_forget_gate": False}},
    {"label": "nli_thr_025", "families": "distractors,corrections", "kwargs": {"nli_other_thr": 0.25, "nli_hyp_thr": 0.40}},
    {"label": "nli_thr_035", "families": "distractors,corrections", "kwargs": {"nli_other_thr": 0.35, "nli_hyp_thr": 0.50}},
    {"label": "nli_thr_045", "families": "distractors,corrections", "kwargs": {"nli_other_thr": 0.45, "nli_hyp_thr": 0.60}},
    {"label": "nli_thr_055", "families": "distractors,corrections", "kwargs": {"nli_other_thr": 0.55, "nli_hyp_thr": 0.70}},
    {"label": "nli_thr_065", "families": "distractors,corrections", "kwargs": {"nli_other_thr": 0.65, "nli_hyp_thr": 0.80}},
]


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=12288,
    timeout=14400,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_mem2act_ablations_v3_on_modal(
    *,
    mode: str = "parity_7b",
    dataset_subdir: str = "Mem2ACTBench_small",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    limit: int | None = None,
    concurrency: int = 16,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> list[dict[str, Any]]:
    """Resumable, checkpointed Modal runner for 7B Table 3 Parity & Mem2ActBench Component Ablations."""
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3.stage3_extractor import CachedBatchEmbedder
    from phase3_v3.eval_mem2act_v3 import run_mem2act_v3_evaluation
    from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async

    async def _run_all() -> list[dict[str, Any]]:
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
        async_embed = lambda texts: slm_svc.embed_batch.remote.aio(texts)
        async_nli = lambda p, h: slm_svc.nli_score.remote.aio(p, h)
        async_gliner = lambda text, labels, thr: slm_svc.extract_spans.remote.aio(text, labels, thr)
        async_fused = lambda turn_text, clauses, labels, hyps, thr: slm_svc.analyze_clauses_fused.remote.aio(
            turn_text, clauses, labels, hyps, thr
        )
        shared_embedder = CachedBatchEmbedder(None, async_embed_batch_fn=async_embed, max_entries=524288)

        v3_dir = Path(CHECKPOINT_DIR) / "v3"
        abl_dir = v3_dir / "ablations"
        abl_dir.mkdir(parents=True, exist_ok=True)

        if mode == "parity_7b":
            specs = [
                {
                    "label": f"parity_7b_{lbl}",
                    "ablation_name": "full",
                    "eval_scope": sc,
                    "gold_tool_only": g1,
                    "top_k_tools": tk,
                    "ext_cache_tag": "v31",
                    "kwargs": {},
                }
                for lbl, sc, g1, tk in MUST_HAVE_2_SUITE
            ]
        else:
            specs = [dict(s, ablation_name=s["label"]) for s in MEM2ACT_ABLATION_SPECS]

        outputs: list[dict[str, Any]] = []
        for idx, spec in enumerate(specs, start=1):
            label = spec["label"]
            slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{dataset_subdir}_{label}_n{limit or 'all'}")
            comp_dir = abl_dir / slug
            sum_file = comp_dir / "summary.json"
            csv_file = comp_dir / "tasks.csv"
            if sum_file.exists() and csv_file.exists():
                print(f"\n[ablation {idx}/{len(specs)}] RESUME SKIP (already saved): {slug}", flush=True)
                outputs.append(
                    {
                        "label": label,
                        "slug": slug,
                        "summary": json.loads(sum_file.read_text(encoding="utf-8")),
                        "tasks_csv": csv_file.read_text(encoding="utf-8"),
                    }
                )
                continue

            print(
                f"\n================ [ablation {idx}/{len(specs)}] {label} "
                f"(scope={spec['eval_scope']}, gold1={spec['gold_tool_only']}, warm_emb={len(shared_embedder._cache)}) ================",
                flush=True,
            )
            ext_cache = v3_dir / f"session_extractions_slm_{spec['ext_cache_tag']}_{dataset_subdir}.jsonl"
            ckpt_path = abl_dir / f"ckpt_{slug}.jsonl"
            summary = await run_mem2act_v3_evaluation(
                dataset_dir=Path("/app/data/Mem2ActBench") / dataset_subdir,
                results_csv=Path("/tmp/modal_v3_abl.csv"),
                out_dir=Path("/tmp/modal_v3_abl_runs"),
                modal_app=modal_app,
                reader_model=reader_model,
                top_k_tools=spec["top_k_tools"],
                gold_tool_only=spec["gold_tool_only"],
                eval_scope=spec["eval_scope"],
                limit=limit,
                concurrency=concurrency,
                execution_env="modal_cpu_colocated_with_gpu",
                checkpoint_jsonl=ckpt_path,
                extraction_cache_jsonl=ext_cache,
                on_checkpoint=checkpoint_volume.commit.aio,
                ablation_name=spec["ablation_name"],
                shared_embedder=shared_embedder,
                async_nli_fn=async_nli,
                async_gliner_fn=async_gliner,
                async_fused_fn=async_fused,
                reader_client=rd_c,
                **spec["kwargs"],
            )
            run_id = summary["run_id"]
            tasks_csv = (Path("/tmp/modal_v3_abl_runs") / run_id / "tasks.csv").read_text(encoding="utf-8")
            comp_dir.mkdir(parents=True, exist_ok=True)
            sum_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            csv_file.write_text(tasks_csv, encoding="utf-8")
            await checkpoint_volume.commit.aio()
            print(
                f"[ablation {idx}/{len(specs)} DONE] {label}: TSA={summary['tool_selection_accuracy']*100:.2f}% "
                f"F1={summary['argument_f1']*100:.2f}% EM={summary['argument_exact_match']*100:.2f}% "
                f"Schema={summary['schema_valid_rate']*100:.2f}% ConfF1={(summary.get('conflict_resolution_f1') or 0)*100:.2f}% "
                f"Bytes={summary['stored_memory_total_bytes']/(1024*1024):.2f}MiB",
                flush=True,
            )
            outputs.append({"label": label, "slug": slug, "summary": summary, "tasks_csv": tasks_csv})
        return outputs

    return asyncio.run(_run_all())


@app.function(
    image=worker_v3_image,
    cpu=4.0,
    memory=8192,
    timeout=14400,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_stress_ablations_v3_on_modal(
    *,
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    concurrency: int = 16,
    limit_configs: int | None = None,
    modal_app: str = "trigate-phase3-v3-gpu",
) -> list[dict[str, Any]]:
    """Resumable, checkpointed Modal runner for 398-checkpoint stress ablations + 5-point NLI sensitivity curve."""
    import sys as _sys

    _sys.path.insert(0, "/app")
    from phase3.stage3_extractor import CachedBatchEmbedder
    from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async, run_phase1_v3_regression

    async def _run_all() -> list[dict[str, Any]]:
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
        async_embed = lambda texts: slm_svc.embed_batch.remote.aio(texts)
        async_nli = lambda p, h: slm_svc.nli_score.remote.aio(p, h)
        async_gliner = lambda text, labels, thr: slm_svc.extract_spans.remote.aio(text, labels, thr)
        shared_embedder = CachedBatchEmbedder(None, async_embed_batch_fn=async_embed, max_entries=262144)

        abl_dir = Path(CHECKPOINT_DIR) / "v3" / "ablations"
        abl_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[dict[str, Any]] = []
        for idx, spec in enumerate(STRESS_ABLATION_SPECS, start=1):
            label = spec["label"]
            slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{label}_n{limit_configs or 'all'}")
            comp_dir = abl_dir / slug
            sum_file = comp_dir / "summary.json"
            qcsv_file = comp_dir / "queries.csv"
            if sum_file.exists() and qcsv_file.exists():
                print(f"\n[stress-ablation {idx}/{len(STRESS_ABLATION_SPECS)}] RESUME SKIP (already saved): {slug}", flush=True)
                outputs.append(
                    {
                        "label": label,
                        "slug": slug,
                        "summary": json.loads(sum_file.read_text(encoding="utf-8")),
                        "queries_csv": qcsv_file.read_text(encoding="utf-8"),
                    }
                )
                continue

            print(
                f"\n================ [stress-ablation {idx}/{len(STRESS_ABLATION_SPECS)}] {label} "
                f"(families={spec['families']}, kwargs={spec['kwargs']}) ================",
                flush=True,
            )
            summary = await run_phase1_v3_regression(
                manifest_path=Path("/app/results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json"),
                out_dir=Path("/tmp/modal_p1_v3_abl"),
                families=[f.strip() for f in spec["families"].split(",") if f.strip()],
                modal_app=modal_app,
                reader_model=reader_model,
                concurrency=concurrency,
                limit_configs=limit_configs,
                execution_env="modal_cpu_colocated_with_gpu",
                ablation_name=label,
                shared_embedder=shared_embedder,
                async_nli_fn=async_nli,
                async_gliner_fn=async_gliner,
                reader_client=rd_c,
                **spec["kwargs"],
            )
            run_id = summary["run_id"]
            qcsv = (Path("/tmp/modal_p1_v3_abl") / run_id / "queries.csv").read_text(encoding="utf-8")
            comp_dir.mkdir(parents=True, exist_ok=True)
            sum_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            qcsv_file.write_text(qcsv, encoding="utf-8")
            await checkpoint_volume.commit.aio()
            print(
                f"[stress-ablation {idx}/{len(STRESS_ABLATION_SPECS)} DONE] {label}: "
                f"Overall={summary['overall_strict_success_rate']*100:.2f}% "
                f"F1={summary['overall_parameter_f1']*100:.2f}% "
                f"by_fam={ {k: round(v['strict_success_rate']*100, 2) for k, v in summary['by_family'].items()} }",
                flush=True,
            )
            outputs.append({"label": label, "slug": slug, "summary": summary, "queries_csv": qcsv})
        return outputs

    return asyncio.run(_run_all())


@app.local_entrypoint()
def main(
    phase1_regression: bool = False,
    v3_suite: bool = False,
    must_have_2: bool = False,
    must_have_3: bool = False,
    ablation_parity: bool = False,
    ablation_mem2act: bool = False,
    ablation_stress: bool = False,
    families: str = "distractors,corrections,cross_tool",
    dataset_subdir: str = "Mem2ACTBench_small",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    eval_scope: str = "matched_sessions",
    gold_tool_only: bool = True,
    top_k_tools: int = 16,
    limit: int = 0,
    concurrency: int = 16,
) -> None:
    from phase3.eval_mem2act import append_summary_csv
    from phase3_v3.eval_mem2act_v3 import append_detailed_csv

    if ablation_parity or ablation_mem2act:
        mode = "parity_7b" if ablation_parity else "mem2act_ablations"
        outputs = run_mem2act_ablations_v3_on_modal.remote(
            mode=mode,
            dataset_subdir=dataset_subdir,
            reader_model=reader_model,
            limit=limit if limit > 0 else None,
            concurrency=concurrency,
        )
        abl_local = Path("results/phase3_v3/ablations")
        abl_local.mkdir(parents=True, exist_ok=True)
        for out in outputs:
            d = abl_local / out["slug"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(json.dumps(out["summary"], indent=2), encoding="utf-8")
            (d / "tasks.csv").write_text(out["tasks_csv"], encoding="utf-8")
            s = out["summary"]
            print(
                f"SAVED {out['label']} -> {d}: TSA={s['tool_selection_accuracy']*100:.2f}% "
                f"F1={s['argument_f1']*100:.2f}% EM={s['argument_exact_match']*100:.2f}% "
                f"Schema={s['schema_valid_rate']*100:.2f}% ConfF1={(s.get('conflict_resolution_f1') or 0)*100:.2f}% "
                f"Tok/Q={s['avg_tokens_per_task']} Mem={s['stored_memory_total_bytes']/(1024*1024):.2f}MiB",
                flush=True,
            )
        return

    if ablation_stress:
        outputs = run_stress_ablations_v3_on_modal.remote(
            reader_model=reader_model,
            concurrency=concurrency,
            limit_configs=limit if limit > 0 else None,
        )
        abl_local = Path("results/phase3_v3/ablations")
        abl_local.mkdir(parents=True, exist_ok=True)
        for out in outputs:
            d = abl_local / out["slug"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(json.dumps(out["summary"], indent=2), encoding="utf-8")
            (d / "queries.csv").write_text(out["queries_csv"], encoding="utf-8")
            s = out["summary"]
            fams = {k: round(v["strict_success_rate"] * 100, 2) for k, v in s["by_family"].items()}
            print(
                f"SAVED {out['label']} -> {d}: Overall={s['overall_strict_success_rate']*100:.2f}% "
                f"F1={s['overall_parameter_f1']*100:.2f}% by_family={fams}",
                flush=True,
            )
        return

    if must_have_3:
        report = run_latency_microbench_v3_on_modal.remote(
            dataset_subdir=dataset_subdir,
            reader_model=reader_model,
            n_write_turns=100,
            n_queries=50,
            warmup=3,
        )
        out_path = Path("results/phase3_v3") / f"latency_microbench_{report['run_id']}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print(f"Saved Must-Have 3 latency microbench locally to: {out_path.resolve()}", flush=True)
        return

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

    if must_have_2:
        outputs = run_mem2act_v3_suite_on_modal.remote(
            dataset_subdir=dataset_subdir,
            reader_model="Qwen/Qwen2.5-32B-Instruct",
            suite_mode="must_have_2",
            limit=limit if limit > 0 else None,
            concurrency=concurrency,
        )
        for out in outputs:
            print(f"\n================ Saved Must-Have 2 (32B) {dataset_subdir} / {out['label']} ================", flush=True)
            _save_local(out)
        return

    if v3_suite:
        outputs = run_mem2act_v3_suite_on_modal.remote(
            dataset_subdir=dataset_subdir,
            reader_model=reader_model,
            suite_mode="all4",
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
