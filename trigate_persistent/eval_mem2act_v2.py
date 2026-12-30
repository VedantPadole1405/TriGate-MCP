"""TriGate-Persistent (v2 Decoupled 2-Frame) Evaluation on Mem2ActBench (Table 3 Parity).

Evaluates `Mem2ACTBench_small` (400 tasks, 429 chronological multi-session conversations,
235 MCP tools) on both:
  - `full_stream N=1`   (Gold Tool — exact Table 3 apples-to-apples vs Mem0, A-Mem, LangMem, v3!)
  - `full_stream N=235` (Open Registry — 12-domain TaskFrame + ToolsFrame top-16 shortlisting!)

Uses the exact official `load_mem2act_split`, `score_mem2act_task`, `READER_PROMPT`,
`reader_json_schema`, and live `build_mem2act_mcp_server` + `LocalFastMCPClient` from `phase3/`.

Key v2 architectural improvements over TriGate-SLM v3 on Mem2ActBench:
  1. Decoupled high-recall retrieval (`0.85*BGE-M3 + 0.13*BM25 + 0.02*TaskSlot`) over all
     chronological user turns (no brittle NLI write drops losing critical argument values!).
  2. Fine-grained pairwise `ForgetGate` conflict supersession (ONLY when two retrieved turns
     share pairwise `cos >= 0.68` AND later turn has `p_upd >= 0.45` or explicit correction cue).
  3. Zero truncated regex KV collisions; real FastMCP Draft 2020-12 schema validation via ToolsFrame.
  4. **0 write-path LLM tokens** (100% T4 encoder: BGE-M3 fp16 + DeBERTa-v3-NLI governance).

Usage:
    .venv/bin/modal deploy trigate_persistent/modal_encoder.py
    .venv/bin/modal run trigate_persistent/eval_mem2act_v2.py --reader 7b
"""
import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHECKPOINT_DIR = "/checkpoints"
checkpoint_volume = modal.Volume.from_name("trigate-phase3-checkpoints", create_if_missing=True)

worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "jsonschema>=4.22,<5",
        "openai>=1.50",
        "fastmcp>=2.0",
        "rank-bm25>=0.2.2",
        "numpy>=1.26",
        "httpx>=0.27",
        "pydantic>=2.7",
    )
    .add_local_dir(str(ROOT / "trigate_persistent"), remote_path="/app/trigate_persistent")
    .add_local_dir(str(ROOT / "data" / "Mem2ActBench" / "Mem2ACTBench_small"), remote_path="/app/data/Mem2ActBench/Mem2ACTBench_small")
)

app = modal.App("trigate-persistent-mem2act-worker")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> list[str]:
    return _TOKEN_RE.findall((s or "").lower())


def _parse_reader_json(raw: str) -> tuple[str, str | None, dict[str, Any]]:
    try:
        obj = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if not m:
            return "clarify", None, {}
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return "clarify", None, {}
    action = str(obj.get("action") or "clarify")
    tool = obj.get("tool")
    args_list = obj.get("arguments") or []
    args_dict: dict[str, Any] = {}
    if isinstance(args_list, dict):
        args_dict = dict(args_list)
    elif isinstance(args_list, list):
        for pair in args_list:
            if isinstance(pair, dict) and "name" in pair:
                args_dict[str(pair["name"])] = pair.get("value")
    return action, (str(tool) if tool else None), args_dict


@app.function(
    image=worker_image,
    cpu=4.0,
    memory=8192,
    timeout=7200,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_mem2act_v2_on_modal(
    *,
    dataset_subdir: str = "Mem2ACTBench_small",
    top_k_snippets: int = 10,
    top_k_tools: int = 16,
    concurrency: int = 20,
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    reader_fn_name: str = "qwen_reader_7b",
    reader_base_url: str = "",
    reader_api_key: str = "EMPTY",
    encoder_app: str = "trigate-persistent-gpu",
    run_open_registry: bool = True,
    limit_tasks: int = 0,
) -> dict[str, Any]:
    import sys as _sys

    import httpx
    import numpy as np
    from openai import AsyncOpenAI
    from rank_bm25 import BM25Okapi

    _sys.path.insert(0, "/app")
    from trigate_persistent.bench_utils import (
        READER_PROMPT,
        _gold_tool_name,
        reader_json_schema,
        score_mem2act_task,
    )
    from trigate_persistent.fastmcp_server import LocalFastMCPClient, build_mem2act_mcp_server
    from trigate_persistent.gates import PersistentForgetGate
    from trigate_persistent.models import EpisodicTurn, RetrievedEpisode, pack_fp16
    from trigate_persistent.schema_utils import load_mem2act_split
    from trigate_persistent.text_utils import DOMAIN_DESCRIPTIONS
    from trigate_persistent.sidecar import TriGatePersistentSidecar
    from trigate_persistent.store import TwoFrameMemoryStore

    t0 = perf_counter()
    dataset_dir = Path("/app/data/Mem2ActBench") / dataset_subdir
    sessions, qa_tasks, registry_specs = load_mem2act_split(dataset_dir)
    if limit_tasks > 0:
        qa_tasks = qa_tasks[:limit_tasks]
    spec_by_name = {s["name"]: s for s in registry_specs}

    print(
        f"[Mem2Act-v2] Loaded {len(sessions)} sessions, {len(qa_tasks)} tasks, {len(registry_specs)} MCP tools | reader={reader_model}",
        flush=True,
    )

    encoder = modal.Cls.from_name(encoder_app, "PersistentEncoderService")()
    if reader_base_url:
        base_url = reader_base_url.rstrip("/")
    else:
        reader_url = modal.Function.from_name(encoder_app, reader_fn_name).get_web_url()
        if not reader_url:
            raise RuntimeError(f"Could not resolve URL for {encoder_app}/{reader_fn_name}")
        base_url = reader_url.rstrip("/") + "/v1"

    cache_dir = Path(CHECKPOINT_DIR) / "trigate_persistent" / "mem2act"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract chronological user turns across all 429 sessions (preserving exact session_idx & timestamp)
    turns: list[dict[str, Any]] = []
    for s_idx, sess in enumerate(sessions):
        sid = str(sess.get("session_id") or f"s_{s_idx}")
        s_ts = str(sess.get("timestamp") or f"session_{s_idx:04d}")
        msgs = sess.get("turns") or sess.get("conversation") or sess.get("messages") or []
        for m_idx, msg in enumerate(msgs):
            if str(msg.get("role", "")).lower() != "user":
                continue
            txt = str(msg.get("content", "")).strip()
            if not txt:
                continue
            if txt.startswith("Role definition:") and "Historical dialog data is as follows:" in txt:
                txt = txt.split("Historical dialog data is as follows:", 1)[1].strip()
            if not txt:
                continue
            turns.append(
                {
                    "turn_id": f"{sid}::t{m_idx}",
                    "session_id": sid,
                    "session_idx": s_idx,
                    "timestamp": s_ts,
                    "order": s_idx * 1000 + m_idx,
                    "text": txt,
                }
            )

    domain_names = sorted(DOMAIN_DESCRIPTIONS.keys())
    domain_texts = [f"{d}: {DOMAIN_DESCRIPTIONS[d]}" for d in domain_names]
    tool_names_sorted = [s["name"] for s in registry_specs]
    tool_texts = [
        f"{s['name'].replace('_', ' ')} {s.get('description', '')} "
        + " ".join(
            f"{pk} {(pv.get('description') or '') if isinstance(pv, dict) else ''}"
            for pk, pv in (s["inputSchema"].get("properties") or {}).items()
        )
        for s in registry_specs
    ]
    q_texts = [str(t["query"]) for t in qa_tasks]
    turn_texts = [t["text"] for t in turns]

    all_keys = (
        [f"__dom__::{d}" for d in domain_names]
        + [f"__tool__::{tn}" for tn in tool_names_sorted]
        + [f"__q__::{i}" for i in range(len(qa_tasks))]
        + [t["turn_id"] for t in turns]
    )
    all_texts = domain_texts + tool_texts + q_texts + turn_texts
    print(f"[Mem2Act-v2 Stage 1/3] Embedding {len(all_texts)} texts ({len(turns)} user turns, {len(registry_specs)} tools) with BGE-M3 fp16...", flush=True)

    emb_npz = cache_dir / f"mem2act_{dataset_subdir}_bge_fp16_n{len(qa_tasks)}.npz"
    emb_keys_file = cache_dir / f"mem2act_{dataset_subdir}_bge_fp16_n{len(qa_tasks)}_keys.json"
    mat_fp16 = None
    if emb_npz.exists() and emb_keys_file.exists():
        if json.loads(emb_keys_file.read_text(encoding="utf-8")) == all_keys:
            mat_fp16 = np.load(emb_npz)["vecs"]
            print(f"[Mem2Act-v2 Stage 1/3] Loaded cached BGE-M3 matrix {mat_fp16.shape}!", flush=True)

    if mat_fp16 is None:
        t_e0 = perf_counter()
        chunks = [all_texts[i : i + 1000] for i in range(0, len(all_texts), 1000)]
        arrs = []
        for out in encoder.embed_batch.map(chunks):
            arrs.append(np.frombuffer(out["embeddings_fp16"], dtype=np.float16).reshape(out["count"], out["dim"]))
        mat_fp16 = np.concatenate(arrs, axis=0)
        np.savez(emb_npz, vecs=mat_fp16)
        emb_keys_file.write_text(json.dumps(all_keys), encoding="utf-8")
        checkpoint_volume.commit()
        print(f"[Mem2Act-v2 Stage 1/3] Embedded {mat_fp16.shape} fp16 ({mat_fp16.nbytes / 1e6:.2f} MB) in {perf_counter() - t_e0:.1f}s", flush=True)

    mat_f32 = mat_fp16.astype(np.float32)
    n_dom = len(domain_names)
    n_tools = len(tool_names_sorted)
    n_q = len(qa_tasks)
    dom_mat = mat_f32[:n_dom]
    tool_mat = mat_f32[n_dom : n_dom + n_tools]
    q_mat = mat_f32[n_dom + n_tools : n_dom + n_tools + n_q]
    turn_mat = mat_f32[n_dom + n_tools + n_q :]

    # Build Unified v2 2-Frame Memory Store (12 domain TaskSlots + 235 MCP ToolSlots with fp16 embeddings)
    store = TwoFrameMemoryStore(db_path=None, task_cache_capacity=32, tool_cache_capacity=256)
    for i, dname in enumerate(domain_names):
        store.register_task(dname, description=DOMAIN_DESCRIPTIONS[dname], centroid=dom_mat[i].tolist())
    tool_dom_idx = np.argmax(tool_mat @ dom_mat.T, axis=1)
    for i, spec in enumerate(registry_specs):
        dom = domain_names[int(tool_dom_idx[i])]
        store.register_tool(spec, source="mcp:mem2act", linked_task_id=dom, embedding=tool_mat[i])
    sidecar = TriGatePersistentSidecar(store)

    # Assign each turn to its best TaskSlot via BGE-M3
    turn_dom_idx = np.argmax(turn_mat @ dom_mat.T, axis=1)
    turn_doms = [domain_names[int(i)] for i in turn_dom_idx]

    # Build BM25 over all user turns once
    turn_bm25 = BM25Okapi([_tok(t["text"]) for t in turns])

    # Pre-select top-K candidate turns + unified ToolsFrame soft-partitioned shortlisting (pure CPU)
    cand_turns_by_q: list[list[dict[str, Any]]] = []
    q_top_doms: list[list[str]] = []
    shortlisted_tools_by_q: list[list[str]] = []
    for qi, task in enumerate(qa_tasks):
        qv = q_mat[qi]
        qt = str(task["query"])
        # Route query to top-2 TaskSlots
        d_sims = dom_mat @ qv
        top2_d = [domain_names[int(i)] for i in np.argsort(-d_sims)[:2]]
        q_top_doms.append(top2_d)
        top2_set = set(top2_d)

        # Retrieve top-K turns (unified global weights: 0.90*BGE + 0.08*BM25 + 0.02*TaskSlot)
        t_dense = turn_mat @ qv
        bm_raw = np.asarray(turn_bm25.get_scores(_tok(qt)), dtype=np.float32)
        bmax = float(bm_raw.max()) if bm_raw.size else 0.0
        bm_norm = (bm_raw / bmax) if bmax > 1e-6 else np.zeros_like(bm_raw)
        t_boost = np.asarray([1.0 if d in top2_set else 0.0 for d in turn_doms], dtype=np.float32)
        h_scores = 0.90 * t_dense + 0.08 * bm_norm + 0.02 * t_boost
        top_idx = np.argsort(-h_scores)[: min(top_k_snippets, len(turns))]
        cand_turns_by_q.append(
            [
                {
                    **turns[int(ti)],
                    "turn_row": int(ti),
                    "task_id": turn_doms[int(ti)],
                    "bge_sim": float(t_dense[int(ti)]),
                    "score": float(h_scores[int(ti)]),
                }
                for ti in top_idx
            ]
        )

        # Unified ToolsFrame Stage-0 soft-partitioned shortlister (75% in-domain + 25% global fallback)
        sl_slots = store.shortlist_tools(
            qt,
            query_vec=qv,
            active_task_ids=top2_d,
            top_k=top_k_tools,
            in_domain_ratio=0.75,
            w_bge=0.72,
            w_bm25=0.28,
        )
        shortlisted_tools_by_q.append([s.tool_id for s in sl_slots])

    # 2. Batched DeBERTa-v3-NLI governance (H_OTHER, H_UPD, H_PREF) ONLY on the retrieved turns (unique dedup!)
    uniq_ret_ids: dict[str, str] = {}
    for clist in cand_turns_by_q:
        for c in clist:
            uniq_ret_ids[c["turn_id"]] = c["text"]
    ret_keys = list(uniq_ret_ids.keys())
    nli_cache_file = cache_dir / f"mem2act_{dataset_subdir}_deberta_gov_n{len(qa_tasks)}_k{top_k_snippets}.json"
    nli_by_tid: dict[str, list[float]] = {}
    if nli_cache_file.exists():
        nli_by_tid = json.loads(nli_cache_file.read_text(encoding="utf-8"))
    missing_keys = [rk for rk in ret_keys if rk not in nli_by_tid]
    if not missing_keys:
        print(f"[Mem2Act-v2 Stage 2/3] Loaded cached DeBERTa-v3 governance scores for {len(nli_by_tid)} turns!", flush=True)
    else:
        t_n0 = perf_counter()
        hyps = [
            "This is about someone else, not me.",
            "I am changing, updating, or replacing my previous choice or plan.",
            "This states an ongoing personal preference or standing rule.",
        ]
        flat_p, flat_h = [], []
        for rk in missing_keys:
            clip = uniq_ret_ids[rk][:850]
            flat_p.extend([clip, clip, clip])
            flat_h.extend(hyps)
        p_chunks = [flat_p[i : i + 2000] for i in range(0, len(flat_p), 2000)]
        h_chunks = [flat_h[i : i + 2000] for i in range(0, len(flat_h), 2000)]
        print(f"[Mem2Act-v2 Stage 2/3] Running DeBERTa-v3-NLI governance on {len(flat_p)} missing pairs ({len(missing_keys)} turns) via T4 .remote()...", flush=True)
        sc_all: list[float] = []
        for pc, hc in zip(p_chunks, h_chunks):
            out = encoder.nli_score_pairs.remote(pc, hc)
            sc_all.extend(out["scores"])
        for i, rk in enumerate(missing_keys):
            nli_by_tid[rk] = [sc_all[i * 3], sc_all[i * 3 + 1], sc_all[i * 3 + 2]]
        nli_cache_file.write_text(json.dumps(nli_by_tid), encoding="utf-8")
        checkpoint_volume.commit()
        print(f"[Mem2Act-v2 Stage 2/3] DeBERTa-v3-NLI governance done in {perf_counter() - t_n0:.1f}s", flush=True)

    # 3. Evaluate on live FastMCP + Query-Time Reader LLM
    mcp_server, _ = build_mem2act_mcp_server(registry_specs)

    async def _run_sweep(gold_tool_only: bool) -> dict[str, Any]:
        sweep_name = "full_stream_N1" if gold_tool_only else f"full_stream_N{len(registry_specs)}"
        t_s0 = perf_counter()
        if not reader_base_url:
            async with httpx.AsyncClient(timeout=600.0) as hc:
                for _ in range(30):
                    try:
                        if (await hc.get(f"{base_url}/models")).status_code == 200:
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(5.0)

        client = AsyncOpenAI(base_url=base_url, api_key=reader_api_key or "EMPTY", timeout=180.0)
        sem = asyncio.Semaphore(concurrency)
        rows: list[dict[str, Any]] = [{}] * len(qa_tasks)
        done = 0

        async with LocalFastMCPClient(mcp_server) as mcp_client:
            async def _eval_one(qi: int) -> None:
                nonlocal done
                task = qa_tasks[qi]
                gold_tname = _gold_tool_name(task, spec_by_name)
                if gold_tool_only:
                    cand_tnames = [gold_tname]
                    shortlist_hit = 1
                else:
                    cand_tnames = shortlisted_tools_by_q[qi]
                    shortlist_hit = int(gold_tname in cand_tnames)

                cand_specs = [spec_by_name[tn] for tn in cand_tnames if tn in spec_by_name]

                # Filter strong 3rd-party distractors only (p_other >= 0.65), then apply unified ForgetGate
                ep_cands: list[RetrievedEpisode] = []
                for c in cand_turns_by_q[qi]:
                    p_other, p_upd, p_pref = nli_by_tid.get(c["turn_id"], [0.0, 0.0, 0.0])
                    if p_other >= 0.65:
                        continue
                    ep_cands.append(
                        RetrievedEpisode(
                            turn=EpisodicTurn(
                                turn_id=c["turn_id"],
                                text=c["text"],
                                role="user",
                                task_id=c["task_id"],
                                session_id=c["session_id"],
                                date_label=str(c["timestamp"]),
                                order=int(c["order"]),
                                embedding_fp16=pack_fp16(turn_mat[c["turn_row"]]),
                                p_other=float(p_other),
                                p_upd=float(p_upd),
                                p_pref=float(p_pref),
                            ),
                            bge_sim=float(c["bge_sim"]),
                            score=float(c["score"]),
                        )
                    )
                if not ep_cands:
                    ep_cands = [
                        RetrievedEpisode(
                            turn=EpisodicTurn(
                                turn_id=c["turn_id"],
                                text=c["text"],
                                role="user",
                                task_id=c["task_id"],
                                session_id=c["session_id"],
                                date_label=str(c["timestamp"]),
                                order=int(c["order"]),
                                embedding_fp16=pack_fp16(turn_mat[c["turn_row"]]),
                            ),
                            bge_sim=float(c["bge_sim"]),
                            score=float(c["score"]),
                        )
                        for c in cand_turns_by_q[qi][:6]
                    ]

                tagged = PersistentForgetGate.tag_pairwise_supersession(
                    ep_cands,
                    pairwise_cos_thr=0.68,
                    upd_thr=0.45,
                    pref_thr=0.55,
                )

                mem_lines: list[str] = []
                for idx_m, ep in enumerate(tagged, start=1):
                    t = ep.turn
                    tags = [f"task:{t.task_id}"]
                    if ep.is_latest_update:
                        tags.append("LATER UPDATE — CURRENT")
                    elif ep.is_superseded:
                        tags.append("EARLIER STATE — SUPERSEDED")
                    if ep.is_preference:
                        tags.append("USER PREFERENCE")
                    mem_lines.append(f"[{idx_m} | {t.date_label} | {', '.join(tags)}] {t.text[:900]}")

                tools_json = json.dumps(cand_specs, ensure_ascii=False)
                usr_prompt = (
                    f"Available Tools (JSON Schemas):\n{tools_json}\n\n"
                    f"Validated Persistent Memory (ordered chronologically, latest update wins):\n"
                    + "\n".join(mem_lines)
                    + f"\n\nUser Query:\n{task['query']}\n\nReturn JSON."
                )

                schema_obj = reader_json_schema([s["name"] for s in cand_specs])
                async with sem:
                    resp = await client.chat.completions.create(
                        model=reader_model,
                        messages=[
                            {"role": "system", "content": READER_PROMPT},
                            {"role": "user", "content": usr_prompt},
                        ],
                        temperature=0.0,
                        max_tokens=256,
                        extra_body={"guided_json": schema_obj},
                    )
                raw_out = (resp.choices[0].message.content or "").strip()
                ptoks = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                ctoks = int(getattr(resp.usage, "completion_tokens", 0) or 0)
                act_type, pred_tool, pred_args = _parse_reader_json(raw_out)

                schema_valid = False
                if act_type == "call" and pred_tool and pred_tool in spec_by_name:
                    # Hook 2 + FastMCP execution + Hook 3 telemetry via ToolsFrame
                    bound = sidecar.on_before_tool_call(pred_tool, pred_args)
                    pred_args_exec = bound.arguments
                    mcp_res = await mcp_client.call_tool(pred_tool, pred_args_exec)
                    schema_valid = not bool(mcp_res.get("isError", False))
                    sidecar.on_after_tool_call(pred_tool, pred_args_exec, success=schema_valid, latency_ms=1.0)
                    pred_args = pred_args_exec

                sc = score_mem2act_task(
                    pred_tool if act_type == "call" else None,
                    pred_args,
                    task,
                    schema_valid=schema_valid,
                )
                rows[qi] = {
                    **sc,
                    "shortlist_hit": shortlist_hit,
                    "prompt_tokens": ptoks,
                    "completion_tokens": ctoks,
                    "total_tokens": ptoks + ctoks,
                }
                done += 1
                if done % 100 == 0 or done == len(qa_tasks):
                    ta_now = sum(r["tool_selection_correct"] for r in rows if r) / done
                    f1_now = sum(r["arg_f1"] for r in rows if r) / done
                    print(f"  [Mem2Act-v2 {sweep_name}] {done}/{len(qa_tasks)} | TA={ta_now:.3f} ArgF1={f1_now:.3f} ({perf_counter() - t_s0:.1f}s)", flush=True)

            await asyncio.gather(*(_eval_one(i) for i in range(len(qa_tasks))))
        await client.close()

        n = len(rows)
        conf_rows = [r for r in rows if r["has_temporal_conflict"]]
        l_f1 = {}
        for lvl in ("L1", "L2", "L3", "L4"):
            sub = [r["arg_f1"] for r in rows if r["level"] == lvl]
            l_f1[lvl] = round(sum(sub) / len(sub), 4) if sub else None
        return {
            "sweep": sweep_name,
            "n_tasks": n,
            "write_llm_tokens": 0,
            "recall_at_k": round(sum(r["shortlist_hit"] for r in rows) / n, 4),
            "tool_accuracy": round(sum(r["tool_selection_correct"] for r in rows) / n, 4),
            "arg_f1": round(sum(r["arg_f1"] for r in rows) / n, 4),
            "arg_em": round(sum(r["exact_match"] for r in rows) / n, 4),
            "schema_valid": round(sum(r["schema_valid"] for r in rows) / n, 4),
            "conflict_count": len(conf_rows),
            "conflict_f1": round(sum(r["arg_f1"] for r in conf_rows) / len(conf_rows), 4) if conf_rows else None,
            "conflict_em": round(sum(r["exact_match"] for r in conf_rows) / len(conf_rows), 4) if conf_rows else None,
            "level_f1": l_f1,
            "mean_total_tokens_per_query": round(sum(r["total_tokens"] for r in rows) / n, 1),
            "stored_fp16_mb": round(mat_fp16.nbytes / 1e6, 2),
        }

    sweeps: dict[str, Any] = {}
    print("[Mem2Act-v2 Stage 3/3] Running full_stream N=1 (Table 3 parity)...", flush=True)
    sweeps["full_stream_N1"] = asyncio.run(_run_sweep(gold_tool_only=True))
    if run_open_registry:
        print(f"[Mem2Act-v2 Stage 3/3] Running full_stream N={len(registry_specs)} (open registry)...", flush=True)
        sweeps[f"full_stream_N{len(registry_specs)}"] = asyncio.run(_run_sweep(gold_tool_only=False))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "run_id": run_id,
        "benchmark": f"Mem2ActBench/{dataset_subdir}",
        "reader_model": reader_model,
        "top_k_snippets": top_k_snippets,
        "top_k_tools": top_k_tools,
        "wall_time_sec": round(perf_counter() - t0, 1),
        "sweeps": sweeps,
    }
    out_vol = cache_dir / "runs" / run_id
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    checkpoint_volume.commit()
    return payload


@app.local_entrypoint()
def main(
    dataset_subdir: str = "Mem2ACTBench_small",
    top_k_snippets: int = 10,
    top_k_tools: int = 16,
    concurrency: int = 20,
    reader: str = "7b",
    reader_base_url: str = "",
    reader_api_key: str = "",
    reader_model: str = "",
    no_open_registry: bool = False,
    limit_tasks: int = 0,
) -> None:
    if reader_model:
        model_name, fn_name = reader_model, "qwen_reader_7b"
    elif reader == "32b":
        model_name, fn_name = "Qwen/Qwen2.5-32B-Instruct", "qwen_reader_32b"
    else:
        model_name, fn_name = "Qwen/Qwen2.5-7B-Instruct", "qwen_reader_7b"

    result = run_mem2act_v2_on_modal.remote(
        dataset_subdir=dataset_subdir,
        top_k_snippets=top_k_snippets,
        top_k_tools=top_k_tools,
        concurrency=concurrency,
        reader_model=model_name,
        reader_fn_name=fn_name,
        reader_base_url=reader_base_url,
        reader_api_key=reader_api_key or "EMPTY",
        run_open_registry=not no_open_registry,
        limit_tasks=limit_tasks,
    )
    out_dir = ROOT / "results" / "trigate_persistent" / "mem2act"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"summary_{result['run_id']}_{dataset_subdir}_{reader}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== MEM2ACTBENCH V2 SUMMARY ===")
    print(json.dumps(result, indent=2))
    print(f"Saved local summary to: {out_path}")
