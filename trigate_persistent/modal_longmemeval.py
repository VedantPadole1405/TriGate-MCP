"""Co-located Modal CPU worker for LongMemEval-S evaluation of TriGate-Persistent.

Runs:
  1. Parallel batched BGE-M3 fp16 encoding across up to 4x T4 containers (cached to Modal Volume!)
  2. Parallel batched DeBERTa-v3-NLI 4-hypothesis scoring across up to 4x T4 containers (cached!)
  3. 2-Frame (TaskFrame + ToolsFrame) + IG/FG/OG grounding + controlled same-backbone `rag_bge` baseline
  4. Concurrent query-time Reader + official category-specific Judge on `Qwen2.5-32B-Instruct` (A100-80GB)

Deploy GPU service first:
    .venv/bin/modal deploy trigate_persistent/modal_encoder.py

Run benchmark (full 500 or subset via --limit):
    .venv/bin/modal run trigate_persistent/modal_longmemeval.py --limit 500
"""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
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
        "rank-bm25>=0.2.2",
        "numpy>=1.26",
        "httpx>=0.27",
    )
    .add_local_dir(str(ROOT / "trigate_persistent"), remote_path="/app/trigate_persistent")
    .add_local_file(
        str(ROOT / "data" / "LongMemEval" / "longmemeval_s_cleaned.json"),
        remote_path="/app/data/LongMemEval/longmemeval_s_cleaned.json",
    )
)

app = modal.App("trigate-persistent-longmemeval-worker")


@app.function(
    image=worker_image,
    cpu=4.0,
    memory=16384,
    timeout=10800,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_longmemeval_on_modal(
    *,
    limit: int = 500,
    candidate_k: int = 24,
    final_top_k: int = 10,
    concurrency: int = 20,
    reader_model: str = "Qwen/Qwen2.5-32B-Instruct",
    reader_fn_name: str = "qwen_reader_32b",
    encoder_app: str = "trigate-persistent-gpu",
    run_rag_baseline: bool = True,
    only_hybrid_ablation: bool = False,
) -> dict[str, Any]:
    import sys as _sys

    import httpx
    import numpy as np
    from openai import AsyncOpenAI

    _sys.path.insert(0, "/app")
    from trigate_persistent.eval_longmemeval import (
        LONGMEM_TASK_DEFINITIONS,
        build_official_judge_messages,
        build_reader_messages,
        extract_session_rounds,
        finalize_trigate_selection,
        parse_judge_yes_no,
        prepare_candidates_for_question,
        summarize_results,
    )

    t_start = perf_counter()
    data = json.loads(Path("/app/data/LongMemEval/longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
    if limit and limit < len(data):
        # Stratified slice across all 6 question types so pilots match full distribution
        by_type: dict[str, list[dict[str, Any]]] = {}
        for d in data:
            by_type.setdefault(d["question_type"], []).append(d)
        selected: list[dict[str, Any]] = []
        frac = limit / len(data)
        for qt in sorted(by_type.keys()):
            take = max(1, round(len(by_type[qt]) * frac))
            selected.extend(by_type[qt][:take])
        data = selected[:limit]

    print(f"[LongMemEval-S] Evaluating {len(data)} questions (candidate_k={candidate_k}, final_top_k={final_top_k})", flush=True)

    # Connect to deployed Modal GPU services
    encoder_cls = modal.Cls.from_name(encoder_app, "PersistentEncoderService")
    encoder = encoder_cls()
    reader_fn = modal.Function.from_name(encoder_app, reader_fn_name)
    reader_url = reader_fn.get_web_url()
    if not reader_url:
        raise RuntimeError(f"Could not resolve web URL for {encoder_app}/{reader_fn_name}")
    base_url = reader_url.rstrip("/") + "/v1"
    print(f"[LongMemEval-S] Encoder={encoder_app} | Reader/Judge={reader_model} @ {base_url}", flush=True)

    # Cache directory on Modal Volume
    cache_dir = Path(CHECKPOINT_DIR) / "trigate_persistent" / "longmemeval"
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_npz = cache_dir / f"bge_fp16_n{len(data)}.npz"
    emb_keys_json = cache_dir / f"bge_fp16_n{len(data)}_keys.json"

    # 1. Deduplicate all unique rounds + questions + 12 Task descriptions
    unique_round_texts: dict[str, str] = {}
    for item in data:
        for sid, sdate, sess in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
            for rnd in extract_session_rounds(sid, sdate, sess):
                if rnd.round_key not in unique_round_texts:
                    unique_round_texts[rnd.round_key] = rnd.embed_text

    task_ids_ordered = [t["task_id"] for t in LONGMEM_TASK_DEFINITIONS]
    task_texts = [f"{t['task_id'].replace('_', ' ')}: {t['description']} {' '.join(t['aliases'])}" for t in LONGMEM_TASK_DEFINITIONS]
    q_keys = [f"__q__::{d['question_id']}" for d in data]
    q_texts = [d["question"] for d in data]
    t_keys = [f"__task__::{tid}" for tid in task_ids_ordered]

    all_keys = t_keys + q_keys + list(unique_round_texts.keys())
    all_texts = task_texts + q_texts + [unique_round_texts[k] for k in unique_round_texts.keys()]
    print(f"[Stage 1/4] Unique texts to embed with BGE-M3 (fp16): {len(all_texts)} ({len(unique_round_texts)} rounds)", flush=True)

    # Load or compute BGE-M3 fp16 embeddings in parallel across up to 4x T4 containers
    t_emb0 = perf_counter()
    if emb_cache_npz.exists() and emb_keys_json.exists():
        cached_keys = json.loads(emb_keys_json.read_text(encoding="utf-8"))
        if cached_keys == all_keys:
            mat_fp16 = np.load(emb_cache_npz)["vecs"]
            print(f"[Stage 1/4] Loaded cached BGE-M3 fp16 matrix {mat_fp16.shape} from volume!", flush=True)
        else:
            mat_fp16 = None
    else:
        mat_fp16 = None

    if mat_fp16 is None:
        chunk_size = 1500
        chunks = [all_texts[i : i + chunk_size] for i in range(0, len(all_texts), chunk_size)]
        print(f"[Stage 1/4] Dispatching {len(chunks)} BGE-M3 chunks across Modal T4 containers...", flush=True)
        arrays: list[np.ndarray] = []
        for c_idx, out in enumerate(encoder.embed_batch.map(chunks), start=1):
            arr = np.frombuffer(out["embeddings_fp16"], dtype=np.float16).reshape(out["count"], out["dim"])
            arrays.append(arr)
            if c_idx % 10 == 0 or c_idx == len(chunks):
                print(f"  [BGE-M3] {c_idx}/{len(chunks)} chunks done ({perf_counter() - t_emb0:.1f}s)", flush=True)
        mat_fp16 = np.concatenate(arrays, axis=0)
        np.savez(emb_cache_npz, vecs=mat_fp16)
        emb_keys_json.write_text(json.dumps(all_keys), encoding="utf-8")
        checkpoint_volume.commit()
        print(f"[Stage 1/4] Embedded & cached {mat_fp16.shape} fp16 ({mat_fp16.nbytes / 1e6:.1f} MB) in {perf_counter() - t_emb0:.1f}s", flush=True)

    # Convert to float32 views for fast matmul
    mat_f32 = mat_fp16.astype(np.float32)
    n_tasks = len(t_keys)
    n_q = len(q_keys)
    task_centroid_mat = mat_f32[:n_tasks]
    task_centroids = {tid: task_centroid_mat[i].tolist() for i, tid in enumerate(task_ids_ordered)}
    q_embs = mat_f32[n_tasks : n_tasks + n_q]
    round_emb_map = {k: mat_f32[n_tasks + n_q + i] for i, k in enumerate(unique_round_texts.keys())}

    # 2. Deterministic 2-Frame Task Routing + Hybrid BM25/BGE Candidate Selection (CPU)
    t_prep0 = perf_counter()
    preps: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        preps.append(
            prepare_candidates_for_question(
                item,
                round_emb_map=round_emb_map,
                q_emb=q_embs[i],
                task_ids_ordered=task_ids_ordered,
                task_centroid_mat=task_centroid_mat,
                candidate_k=candidate_k,
                rag_top_k=final_top_k,
            )
        )
    print(f"[Stage 2/4] Prepared 2-Frame Task-routed hybrid candidates for {len(preps)} questions in {perf_counter() - t_prep0:.1f}s", flush=True)

    # 3. Batched DeBERTa-v3-NLI 3-Hypothesis Governance Gate ONLY on Top-K selected rounds (0 LLM tokens!)
    t_nli0 = perf_counter()
    nli_cache_path = cache_dir / f"deberta_gov_v2_n{len(data)}_k{final_top_k}.json"
    if nli_cache_path.exists():
        nli_triples_by_q = json.loads(nli_cache_path.read_text(encoding="utf-8"))
        print(f"[Stage 3/4] Loaded cached DeBERTa-v3 governance scores for {len(nli_triples_by_q)} questions!", flush=True)
    else:
        flat_premises: list[str] = []
        flat_hyps: list[str] = []
        q_slices: list[tuple[int, int]] = []
        h_upd = "The user is updating, changing, or replacing a previous fact, plan, or preference."
        h_pref = "This states an ongoing personal preference, habit, or standing rule."
        h_self = "This states a real personal fact, event, or experience of the user."
        for item, pr in zip(data, preps):
            start_i = len(flat_premises)
            for cand in pr["candidates"][:final_top_k]:
                p_txt = cand["round"].embed_text[:850]
                flat_premises.extend([p_txt, p_txt, p_txt])
                flat_hyps.extend([h_upd, h_pref, h_self])
            q_slices.append((start_i, len(flat_premises)))

        pair_chunk = 2000
        p_chunks = [flat_premises[i : i + pair_chunk] for i in range(0, len(flat_premises), pair_chunk)]
        h_chunks = [flat_hyps[i : i + pair_chunk] for i in range(0, len(flat_hyps), pair_chunk)]
        print(f"[Stage 3/4] Running DeBERTa-v3-NLI governance on {len(flat_premises)} pairs ({len(p_chunks)} chunks) across T4 containers...", flush=True)
        all_scores: list[float] = []
        for c_idx, out in enumerate(encoder.nli_score_pairs.map(p_chunks, h_chunks), start=1):
            all_scores.extend(out["scores"])
            if c_idx % 4 == 0 or c_idx == len(p_chunks):
                print(f"  [DeBERTa-Gov] {c_idx}/{len(p_chunks)} chunks done ({perf_counter() - t_nli0:.1f}s)", flush=True)

        nli_triples_by_q = []
        for s_i, e_i in q_slices:
            sub = all_scores[s_i:e_i]
            triples = [
                [sub[j], sub[j + 1], sub[j + 2]]
                for j in range(0, len(sub), 3)
            ]
            nli_triples_by_q.append(triples)
        nli_cache_path.write_text(json.dumps(nli_triples_by_q), encoding="utf-8")
        checkpoint_volume.commit()
        print(f"[Stage 3/4] DeBERTa-v3-NLI governance completed in {perf_counter() - t_nli0:.1f}s", flush=True)

    # Finalize 2-Frame IG/FG/OG selection per question
    trigate_finals: list[dict[str, Any]] = []
    for item, pr, triples in zip(data, preps, nli_triples_by_q):
        pr_top = {**pr, "candidates": pr["candidates"][:final_top_k]}
        trigate_finals.append(
            finalize_trigate_selection(
                item,
                pr_top,
                triples,
                task_centroids=task_centroids,
                round_emb_map=round_emb_map,
                final_top_k=final_top_k,
            )
        )

    # 4. Concurrent Query-Time Reader & Official Judge on vLLM (Qwen2.5-32B-Instruct)
    async def _run_reader_and_judge(arm: str) -> list[dict[str, Any]]:
        t_arm0 = perf_counter()
        # Wait until vLLM server is awake
        async with httpx.AsyncClient(timeout=600.0) as hc:
            for attempt in range(30):
                try:
                    resp = await hc.get(f"{base_url}/models")
                    if resp.status_code == 200:
                        break
                except Exception:
                    pass
                await asyncio.sleep(5.0)

        client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=180.0)
        sem = asyncio.Semaphore(concurrency)
        results: list[dict[str, Any]] = [{}] * len(data)
        done_count = 0

        async def _eval_one(idx: int) -> None:
            nonlocal done_count
            item = data[idx]
            pr = preps[idx]
            tf = trigate_finals[idx]
            if arm == "trigate_persistent":
                msgs = build_reader_messages(
                    question=item["question"],
                    question_date=item["question_date"],
                    retrieved_rounds=tf["selected_pairs"],
                    late_memory_block=tf["late_block"],
                    low_confidence=bool(tf.get("low_confidence", False)),
                )
                r3, r5, r10 = tf["trigate_recall_at_3"], tf["trigate_recall_at_5"], tf["trigate_recall_at_10"]
                ret_ms = pr["prep_ms"] + tf["gate_ms"]
            elif arm == "hybrid_only":
                # Pure Hybrid Retrieval (0.90 BGE + 0.08 BM25 + 0.02 TaskSlot), NO ForgetGate / NLI / slot block
                hybrid_pairs = [
                    (c["round"], {"bge_sim": c["bge_sim"]})
                    for c in pr["candidates"][:final_top_k]
                ]
                msgs = build_reader_messages(
                    question=item["question"],
                    question_date=item["question_date"],
                    retrieved_rounds=hybrid_pairs,
                    late_memory_block="",
                )
                r3, r5, r10 = tf["trigate_recall_at_3"], tf["trigate_recall_at_5"], tf["trigate_recall_at_10"]
                ret_ms = pr["prep_ms"]
            else:
                msgs = build_reader_messages(
                    question=item["question"],
                    question_date=item["question_date"],
                    retrieved_rounds=pr["rag_top"],
                    late_memory_block="",
                )
                r3, r5, r10 = tf["rag_recall_at_3"], tf["rag_recall_at_5"], tf["rag_recall_at_10"]
                ret_ms = pr["prep_ms"]

            async with sem:
                resp = await client.chat.completions.create(
                    model=reader_model,
                    messages=msgs,
                    temperature=0.0,
                    max_tokens=220,
                )
                hyp = (resp.choices[0].message.content or "").strip()
                ptoks = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                ctoks = int(getattr(resp.usage, "completion_tokens", 0) or 0)

                j_msgs = build_official_judge_messages(
                    question_id=item["question_id"],
                    question_type=item["question_type"],
                    question=item["question"],
                    gold_answer=str(item["answer"]),
                    hypothesis=hyp,
                )
                j_resp = await client.chat.completions.create(
                    model=reader_model,
                    messages=j_msgs,
                    temperature=0.0,
                    max_tokens=16,
                )
                j_txt = (j_resp.choices[0].message.content or "").strip()
                correct = parse_judge_yes_no(j_txt)

            results[idx] = {
                "question_id": item["question_id"],
                "question_type": item["question_type"],
                "question": item["question"],
                "gold_answer": str(item["answer"]),
                "hypothesis": hyp,
                "judge_raw": j_txt,
                "correct": correct,
                "recall_at_3": r3,
                "recall_at_5": r5,
                "recall_at_10": r10,
                "prompt_tokens": ptoks,
                "completion_tokens": ctoks,
                "retrieval_ms": round(ret_ms, 2),
            }
            done_count += 1
            if done_count % 50 == 0 or done_count == len(data):
                acc_so_far = sum(1 for r in results if r and r.get("correct")) / done_count
                print(
                    f"  [{arm}] {done_count}/{len(data)} done | running_acc={acc_so_far:.3f} ({perf_counter() - t_arm0:.1f}s)",
                    flush=True,
                )

        await asyncio.gather(*[_eval_one(i) for i in range(len(data))])
        await client.close()
        return results

    trigate_records: list[dict[str, Any]] = []
    trigate_summary: dict[str, Any] | None = None
    hybrid_records: list[dict[str, Any]] = []
    hybrid_summary: dict[str, Any] | None = None
    rag_records: list[dict[str, Any]] = []
    rag_summary: dict[str, Any] | None = None

    if only_hybrid_ablation:
        print(f"[Stage 4/4] Running controlled ablation hybrid_only ({reader_model})...", flush=True)
        hybrid_records = asyncio.run(_run_reader_and_judge("hybrid_only"))
        hybrid_summary = summarize_results(hybrid_records, arm_name="hybrid_only")
    else:
        print(f"[Stage 4/4] Running Reader + Official Judge ({reader_model}) for trigate_persistent...", flush=True)
        trigate_records = asyncio.run(_run_reader_and_judge("trigate_persistent"))
        trigate_summary = summarize_results(trigate_records, arm_name="trigate_persistent")

        if run_rag_baseline:
            print(f"[Stage 4/4] Running controlled baseline rag_bge ({reader_model})...", flush=True)
            rag_records = asyncio.run(_run_reader_and_judge("rag_bge"))
            rag_summary = summarize_results(rag_records, arm_name="rag_bge")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "run_id": run_id,
        "dataset": "longmemeval_s_cleaned",
        "reader_and_judge_model": reader_model,
        "candidate_k": candidate_k,
        "final_top_k": final_top_k,
        "wall_time_sec": round(perf_counter() - t_start, 1),
        "trigate_persistent": trigate_summary,
        "hybrid_only": hybrid_summary,
        "rag_bge": rag_summary,
    }
    out_dir = cache_dir / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if trigate_records:
        (out_dir / "trigate_records.json").write_text(json.dumps(trigate_records, indent=2), encoding="utf-8")
    if hybrid_records:
        (out_dir / "hybrid_records.json").write_text(json.dumps(hybrid_records, indent=2), encoding="utf-8")
    if rag_records:
        (out_dir / "rag_records.json").write_text(json.dumps(rag_records, indent=2), encoding="utf-8")
    checkpoint_volume.commit()

    return payload


@app.local_entrypoint()
def main(
    limit: int = 500,
    candidate_k: int = 24,
    final_top_k: int = 10,
    concurrency: int = 20,
    reader: str = "32b",
    no_rag_baseline: bool = False,
    only_hybrid: bool = False,
) -> None:
    if reader == "7b":
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        fn_name = "qwen_reader_7b"
    else:
        model_name = "Qwen/Qwen2.5-32B-Instruct"
        fn_name = "qwen_reader_32b"

    result = run_longmemeval_on_modal.remote(
        limit=limit,
        candidate_k=candidate_k,
        final_top_k=final_top_k,
        concurrency=concurrency,
        reader_model=model_name,
        reader_fn_name=fn_name,
        run_rag_baseline=not no_rag_baseline,
        only_hybrid_ablation=only_hybrid,
    )
    out_dir = ROOT / "results" / "trigate_persistent" / "longmemeval"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "hybrid_only" if only_hybrid else f"n{limit}_{reader}"
    out_path = out_dir / f"summary_{result['run_id']}_{suffix}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== LONGMEMEVAL-S SUMMARY ===")
    print(json.dumps(result, indent=2))
    print(f"Saved local summary to: {out_path}")
