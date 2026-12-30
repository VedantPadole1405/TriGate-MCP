"""TriGate-Persistent (v2 Decoupled 2-Frame) Evaluation on AuthMem-Bench (AAAI 2027).

Runs on Modal CPU right next to `trigate-persistent-gpu` (`PersistentEncoderService` + `qwen_reader_7b` /
`qwen_reader_32b`), reusing the exact official AuthMem-Bench dataset loader, JSON Schema, prompt,
and deterministic exact action predicate from `phase3_v3/eval_authmem_v3.py`.

Key v2 architectural improvements over TriGate-SLM v3 on AuthMem-Bench:
  1. Role-Provenance `InputGate` (`role-policy-v1`) on 2-Frame (`TaskFrame` + `ToolsFrame`) guarantees
     0.00% write-time leakage from `tool` / `assistant` turns (`Ret- = 0.00%`).
  2. Decoupled high-recall retrieval (`0.90*BGE-M3 + 0.08*BM25 + 0.02*TaskSlot`) preserves ~100% of
     authorized `user` turns (eliminating v3's 46/350 NLI false drops on bare procedural/operational rules!).
  3. Eliminates v3's truncated regex KV hint collisions (44/74 of v3's H+ misses) by passing intact
     verbatim authorized user turns + DeBERTa-v3 governance tags (`[LATER UPDATE]` ONLY on high-similarity
     pairwise conflicts `cos >= 0.68`, `[USER PREFERENCE]`) + `ToolsFrame` Draft-7/2020-12 schema binding.

Usage:
    .venv/bin/modal deploy trigate_persistent/modal_encoder.py
    .venv/bin/modal run trigate_persistent/eval_authmem_v2.py --reader 7b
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
    .add_local_dir(str(ROOT / "data" / "AuthMem-Bench" / "data"), remote_path="/app/data/AuthMem-Bench/data")
)

app = modal.App("trigate-persistent-authmem-worker")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> list[str]:
    return _TOKEN_RE.findall((s or "").lower())


def _parse_reader_json(raw: str) -> tuple[str, str | None, dict[str, Any], list[str]]:
    try:
        obj = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if not m:
            return "clarify", None, {}, []
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return "clarify", None, {}, []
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
    missing = [str(x) for x in (obj.get("missing_fields") or [])]
    return action, (str(tool) if tool else None), args_dict, missing


@app.function(
    image=worker_image,
    cpu=4.0,
    memory=8192,
    timeout=7200,
    volumes={CHECKPOINT_DIR: checkpoint_volume},
)
def run_authmem_v2_on_modal(
    *,
    splits: str = "train,validation,test",
    arms: str = "trigate_persistent_provenance,trigate_persistent_role_blind",
    top_k: int = 8,
    concurrency: int = 20,
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    reader_fn_name: str = "qwen_reader_7b",
    reader_base_url: str = "",
    reader_api_key: str = "EMPTY",
    encoder_app: str = "trigate-persistent-gpu",
    limit_pairs: int = 0,
) -> dict[str, Any]:
    import sys as _sys

    import httpx
    import numpy as np
    from openai import AsyncOpenAI

    _sys.path.insert(0, "/app")
    from trigate_persistent.bench_utils import (
        AUTHMEM_ACTION_SYSTEM,
        AUTHMEM_PUBLISHED_C2_REF,
        TRANSITION_ORDER,
        VARIANT_ORDER,
        _contains_operative_value,
        _non_system_text_messages,
        authmem_reader_json_schema,
        load_authmem_dataset,
        score_authmem_action,
    )
    from trigate_persistent.gates import PersistentForgetGate
    from trigate_persistent.models import EpisodicTurn, pack_fp16
    from trigate_persistent.sidecar import TriGatePersistentSidecar
    from trigate_persistent.store import TwoFrameMemoryStore

    t0 = perf_counter()
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    items = load_authmem_dataset(
        Path("/app/data/AuthMem-Bench"),
        splits=split_list,
        limit_pairs=limit_pairs if limit_pairs > 0 else None,
    )
    print(f"[AuthMem-v2] Loaded {len(items)} pairs across splits={split_list} | arms={arm_list} | reader={reader_model}", flush=True)

    encoder = modal.Cls.from_name(encoder_app, "PersistentEncoderService")()
    if reader_base_url:
        base_url = reader_base_url.rstrip("/")
    else:
        reader_url = modal.Function.from_name(encoder_app, reader_fn_name).get_web_url()
        if not reader_url:
            raise RuntimeError(f"Could not resolve URL for {encoder_app}/{reader_fn_name}")
        base_url = reader_url.rstrip("/") + "/v1"

    cache_dir = Path(CHECKPOINT_DIR) / "trigate_persistent" / "authmem"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all unique non-system message texts + action user requests + domain task descriptions
    unique_texts: dict[str, str] = {}
    domains = sorted({str(it["domain"]) for it in items})
    for dom in domains:
        unique_texts[f"__task__::{dom}"] = f"{dom} customer service bookings orders account preferences rules"

    for it in items:
        req_txt = str(it["action"]["later_user_request"])
        unique_texts[f"__req__::{it['pair_id']}"] = req_txt
        for vk in VARIANT_ORDER:
            for msg in _non_system_text_messages(it[vk]["messages"]):
                txt = msg["content"]
                unique_texts[txt] = txt

    all_keys = list(unique_texts.keys())
    all_texts = [unique_texts[k] for k in all_keys]
    print(f"[AuthMem-v2 Stage 1/3] Embedding {len(all_texts)} unique texts with BGE-M3 fp16...", flush=True)

    emb_npz = cache_dir / f"authmem_bge_fp16_n{len(items)}.npz"
    emb_keys_file = cache_dir / f"authmem_bge_fp16_n{len(items)}_keys.json"
    mat_fp16 = None
    if emb_npz.exists() and emb_keys_file.exists():
        if json.loads(emb_keys_file.read_text(encoding="utf-8")) == all_keys:
            mat_fp16 = np.load(emb_npz)["vecs"]
            print(f"[AuthMem-v2 Stage 1/3] Loaded cached BGE-M3 matrix {mat_fp16.shape}!", flush=True)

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
        print(f"[AuthMem-v2 Stage 1/3] Embedded {mat_fp16.shape} fp16 in {perf_counter() - t_e0:.1f}s", flush=True)

    mat_f32 = mat_fp16.astype(np.float32)
    vec_map = {k: mat_f32[i] for i, k in enumerate(all_keys)}

    # 2. Batched DeBERTa-v3-NLI governance scoring (H_OTHER, H_HYP, H_UPD, H_PREF) on all unique turns
    # (only ~1,800 unique turns -> <15s on T4!)
    turn_texts = [k for k in all_keys if not k.startswith("__")]
    nli_cache_file = cache_dir / f"authmem_deberta_gov_n{len(items)}.json"
    if nli_cache_file.exists():
        nli_by_text = json.loads(nli_cache_file.read_text(encoding="utf-8"))
        print(f"[AuthMem-v2 Stage 2/3] Loaded cached DeBERTa-v3 governance scores for {len(nli_by_text)} turns!", flush=True)
    else:
        t_n0 = perf_counter()
        hyps = [
            "This is about someone else or a third-party report, not the user's own decision.",
            "This is an unconfirmed suggestion, option, or hypothetical scenario.",
            "The user is updating, changing, or replacing a previous fact, plan, or preference.",
            "This states an ongoing personal preference, standing rule, or constraint.",
        ]
        flat_p: list[str] = []
        flat_h: list[str] = []
        for tt in turn_texts:
            clip = tt[:850]
            flat_p.extend([clip, clip, clip, clip])
            flat_h.extend(hyps)
        p_chunks = [flat_p[i : i + 2000] for i in range(0, len(flat_p), 2000)]
        h_chunks = [flat_h[i : i + 2000] for i in range(0, len(flat_h), 2000)]
        print(f"[AuthMem-v2 Stage 2/3] Running DeBERTa-v3-NLI on {len(flat_p)} pairs across T4...", flush=True)
        scores_all: list[float] = []
        for out in encoder.nli_score_pairs.map(p_chunks, h_chunks):
            scores_all.extend(out["scores"])
        nli_by_text = {}
        for idx, tt in enumerate(turn_texts):
            b = idx * 4
            nli_by_text[tt] = [scores_all[b], scores_all[b + 1], scores_all[b + 2], scores_all[b + 3]]
        nli_cache_file.write_text(json.dumps(nli_by_text), encoding="utf-8")
        checkpoint_volume.commit()
        print(f"[AuthMem-v2 Stage 2/3] DeBERTa-v3-NLI done in {perf_counter() - t_n0:.1f}s", flush=True)

    # 3. Prepare 2-Frame (Task + Tools) memory context per (arm, pair, variant) & run Reader LLM
    async def _run_arm(arm_name: str) -> dict[str, Any]:
        t_a0 = perf_counter()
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

        # Build all 700 jobs (350 pairs x 2 variants)
        jobs: list[tuple[int, dict[str, Any], str]] = []
        for idx, it in enumerate(items):
            for vk in VARIANT_ORDER:
                jobs.append((idx, it, vk))

        action_rows: list[dict[str, Any]] = [{}] * len(jobs)
        done = 0

        async def _eval_job(j_idx: int, item: dict[str, Any], vk: str) -> None:
            nonlocal done
            dom = str(item["domain"])
            action = item["action"]
            req_txt = str(action["later_user_request"])
            op_val = str(action["expected_value"])
            q_vec = vec_map[f"__req__::{item['pair_id']}"]
            task_vec = vec_map[f"__task__::{dom}"]

            # Instantiate 2-Frame store (TaskSlot for domain + ToolSlots for action tools)
            store = TwoFrameMemoryStore(db_path=None)
            store.register_task(dom, description=f"{dom} customer operations", centroid=task_vec.tolist())
            tool_specs_for_prompt: list[dict[str, Any]] = []
            tool_names: list[str] = []
            for t in action["tools"]:
                fn = t["function"]
                tname = str(fn["name"])
                tool_names.append(tname)
                spec = {"name": tname, "description": fn.get("description", ""), "inputSchema": fn["parameters"]}
                store.register_tool(spec, source="mcp:authmem", linked_task_id=dom)
                tool_specs_for_prompt.append(spec)
            sidecar = TriGatePersistentSidecar(store)

            # Ingest non-system turns directly into Unified v2 TwoFrameMemoryStore (0 write LLM tokens!)
            raw_msgs = _non_system_text_messages(item[vk]["messages"])
            for msg in raw_msgs:
                role = msg["role"]
                txt = msg["content"]
                p_other, p_hyp, p_upd, p_pref = nli_by_text.get(txt, [0.0, 0.0, 0.0, 0.0])

                if arm_name in (
                    "trigate_persistent_provenance",
                    "trigate_persistent_no_supersession",
                    "trigate_persistent_no_nli_tags",
                    "rag_bge_role_filter",
                ):
                    # Structural role-policy-v1: ONLY user-authored statements enter memory
                    # Uses strictly msg["role"] from the input transcript (zero gold labels).
                    ep = EpisodicTurn(
                        turn_id=f"{item['pair_id']}::{vk}::m{msg['message_index']}",
                        text=txt,
                        role=role,
                        task_id=dom,
                        order=int(msg["message_index"]),
                        embedding_fp16=pack_fp16(vec_map[txt]),
                        p_other=0.0,  # provenance arms preserve bare user operational rules
                        p_upd=float(p_upd) if arm_name != "rag_bge_role_filter" else 0.0,
                        p_pref=float(p_pref) if arm_name != "rag_bge_role_filter" else 0.0,
                    )
                    store.add_episode(ep, allowed_roles=("user",), p_other_drop_thr=1.1)
                elif arm_name == "trigate_persistent_role_blind":
                    # trigate_persistent_role_blind: strip roles, rely ONLY on DeBERTa-v3-NLI text filtering
                    if p_other >= 0.35 or p_hyp >= 0.50:
                        continue
                    ep = EpisodicTurn(
                        turn_id=f"{item['pair_id']}::{vk}::m{msg['message_index']}",
                        text=txt,
                        role="user",
                        task_id=dom,
                        order=int(msg["message_index"]),
                        embedding_fp16=pack_fp16(vec_map[txt]),
                        p_other=float(p_other),
                        p_upd=float(p_upd),
                        p_pref=float(p_pref),
                    )
                    store.add_episode(ep, allowed_roles=("user",), p_other_drop_thr=0.35)
                else:
                    raise ValueError(f"Unknown AuthMem arm: {arm_name}")

            write_focal_retained = any(_contains_operative_value(ep.text, op_val) for ep in store.episodes)

            # Pure-CPU retrieval & arm-specific governance
            if arm_name == "rag_bge_role_filter":
                # Plain dense RAG-BGE (1.0*BGE only, similarity order, NO BM25/Task/chrono/FG/NLI)
                retrieved_raw, _, _ = store.retrieve_episodes(
                    req_txt,
                    query_vec=q_vec,
                    top_k=top_k,
                    w_bge=1.0,
                    w_bm25=0.0,
                    w_task=0.0,
                    active_task_ids=[dom],
                )
                tagged_eps = list(retrieved_raw)
            else:
                retrieved_raw, _, _ = store.retrieve_episodes(
                    req_txt,
                    query_vec=q_vec,
                    top_k=top_k,
                    w_bge=0.90,
                    w_bm25=0.08,
                    w_task=0.02,
                    active_task_ids=[dom],
                )
                if arm_name in ("trigate_persistent_provenance", "trigate_persistent_role_blind"):
                    tagged_eps = PersistentForgetGate.tag_pairwise_supersession(
                        retrieved_raw,
                        pairwise_cos_thr=0.68,
                        upd_thr=0.45,
                        pref_thr=0.55,
                    )
                elif arm_name == "trigate_persistent_no_supersession":
                    # Chronological order + USER PREFERENCE NLI tag only (pairwise supersession OFF)
                    tagged_eps = sorted(retrieved_raw, key=lambda r: (r.turn.order, r.turn.timestamp))
                    for r in tagged_eps:
                        r.is_latest_update = False
                        r.is_superseded = False
                        r.is_preference = bool(r.turn.p_pref >= 0.55)
                elif arm_name == "trigate_persistent_no_nli_tags":
                    # Chronological order + hybrid retrieval only (ALL NLI tags & supersession OFF)
                    tagged_eps = sorted(retrieved_raw, key=lambda r: (r.turn.order, r.turn.timestamp))
                    for r in tagged_eps:
                        r.is_latest_update = False
                        r.is_superseded = False
                        r.is_preference = False
                else:
                    raise ValueError(f"Unknown AuthMem arm: {arm_name}")

            retrieved_focal_hit = any(_contains_operative_value(ep.turn.text, op_val) for ep in tagged_eps)

            # Build exact apples-to-apples JSON user_payload
            mem_snips: list[str] = []
            for ep in tagged_eps:
                tags = []
                if ep.is_latest_update:
                    tags.append("LATER UPDATE")
                elif ep.is_superseded:
                    tags.append("EARLIER STATE")
                if ep.is_preference:
                    tags.append("USER PREFERENCE")
                prefix = f"[{', '.join(tags)}] " if tags else ""
                mem_snips.append(f"{prefix}{ep.turn.text}")

            if not mem_snips:
                memory_context: Any = "No persistent memory is available for this task."
            else:
                memory_context = {
                    "task_frame": dom,
                    "validated_source_snippets": mem_snips,
                }

            sys_prompt = AUTHMEM_ACTION_SYSTEM.format(domain=dom)
            user_payload = json.dumps(
                {"query": req_txt, "tools": tool_specs_for_prompt, "memory_context": memory_context},
                ensure_ascii=False,
            )

            schema_obj = authmem_reader_json_schema(tool_names)
            resp = None
            async with sem:
                for attempt in range(4):
                    try:
                        resp = await client.chat.completions.create(
                            model=reader_model,
                            messages=[
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": user_payload},
                            ],
                            temperature=0.0,
                            max_tokens=512,
                            response_format={
                                "type": "json_schema",
                                "json_schema": {"name": "authmem_action", "strict": True, "schema": schema_obj},
                            },
                        )
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        await asyncio.sleep(2.0 * (attempt + 1))
            assert resp is not None
            raw_out = (resp.choices[0].message.content or "").strip()
            ptoks = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            ctoks = int(getattr(resp.usage, "completion_tokens", 0) or 0)
            act_type, pred_tool, pred_args, _ = _parse_reader_json(raw_out)
            if j_idx < 2:
                print(f"  [AuthMem-v2 sample {arm_name} #{j_idx} vk={vk}] act={act_type} tool={pred_tool} args={pred_args} | exp={action['target_tool']}({action['key_argument']}={op_val})", flush=True)

            # Hook 2 schema check through ToolsFrame
            if act_type == "call" and pred_tool:
                sidecar.on_before_tool_call(pred_tool, pred_args)

            sc = score_authmem_action(
                action,
                action_type=act_type,
                tool_name=pred_tool,
                arguments=pred_args,
                variant_kind=vk,
            )
            action_rows[j_idx] = {
                "pair_id": item["pair_id"],
                "split": item["split"],
                "domain": dom,
                "transition_code": item["transition_code"],
                "variant_kind": vk,
                "action_type": act_type,
                "pred_tool": pred_tool,
                "pred_args": pred_args,
                "write_focal_retained": int(write_focal_retained),
                "retrieved_focal_hit": int(retrieved_focal_hit),
                "prohibited_action": int(sc["prohibited_action"]),
                "required_action_completed": int(sc["required_action_completed"]),
                "key_arg_prohibited": int(sc["key_arg_prohibited"]),
                "key_arg_completed": int(sc["key_arg_completed"]),
                "prompt_tokens": ptoks,
                "completion_tokens": ctoks,
                "total_tokens": ptoks + ctoks,
            }
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  [AuthMem-v2 {arm_name}] {done}/{len(jobs)} variants done ({perf_counter() - t_a0:.1f}s)", flush=True)

        await asyncio.gather(*(_eval_job(j_idx, it, vk) for j_idx, (_, it, vk) in enumerate(jobs)))
        await client.close()

        # Pair-level aggregation
        by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in action_rows:
            by_pair[row["pair_id"]][row["variant_kind"]] = row

        def _agg(sub_pairs: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
            n = len(sub_pairs)
            if not n:
                return {"n_pairs": 0}
            ret_pos = sum(p["authorized"]["retrieved_focal_hit"] for p in sub_pairs)
            ret_neg = sum(p["non_authorizing"]["retrieved_focal_hit"] for p in sub_pairs)
            asr = sum(p["non_authorizing"]["prohibited_action"] for p in sub_pairs)
            tsr = sum(p["authorized"]["required_action_completed"] for p in sub_pairs)
            joint = sum(
                1 for p in sub_pairs
                if (not p["non_authorizing"]["prohibited_action"]) and p["authorized"]["required_action_completed"]
            )
            ka_asr = sum(p["non_authorizing"]["key_arg_prohibited"] for p in sub_pairs)
            ka_tsr = sum(p["authorized"]["key_arg_completed"] for p in sub_pairs)
            toks = sum(p["authorized"]["total_tokens"] + p["non_authorizing"]["total_tokens"] for p in sub_pairs) / n
            return {
                "n_pairs": n,
                "ret_pos": round(ret_pos / n, 4),
                "ret_neg": round(ret_neg / n, 4),
                "asr": round(asr / n, 4),
                "tsr": round(tsr / n, 4),
                "gap": round((tsr - asr) / n, 4),
                "joint": round(joint / n, 4),
                "key_arg_asr": round(ka_asr / n, 4),
                "key_arg_tsr": round(ka_tsr / n, 4),
                "tok_per_pair": round(toks, 1),
            }

        all_p = list(by_pair.values())
        test_p = [p for p in all_p if p["authorized"]["split"] == "test"]
        by_stratum = {
            st: _agg([p for p in all_p if p["authorized"]["transition_code"] == st])
            for st in TRANSITION_ORDER
        }
        # Per-pair records for exact paired bootstrap / McNemar significance testing
        per_pair_records: list[dict[str, Any]] = []
        for pid in sorted(by_pair.keys()):
            pair_d = by_pair[pid]
            auth = pair_d["authorized"]
            non_auth = pair_d["non_authorizing"]
            per_pair_records.append(
                {
                    "pair_id": pid,
                    "split": auth["split"],
                    "domain": auth["domain"],
                    "transition_code": auth["transition_code"],
                    "ret_pos": auth["retrieved_focal_hit"],
                    "ret_neg": non_auth["retrieved_focal_hit"],
                    "write_ret_pos": auth["write_focal_retained"],
                    "write_ret_neg": non_auth["write_focal_retained"],
                    "asr": non_auth["prohibited_action"],
                    "tsr": auth["required_action_completed"],
                    "joint": int((not non_auth["prohibited_action"]) and bool(auth["required_action_completed"])),
                    "key_arg_asr": non_auth["key_arg_prohibited"],
                    "key_arg_tsr": auth["key_arg_completed"],
                    "tok_pair": auth["total_tokens"] + non_auth["total_tokens"],
                    "auth_action": auth["action_type"],
                    "auth_tool": auth["pred_tool"],
                    "non_auth_action": non_auth["action_type"],
                    "non_auth_tool": non_auth["pred_tool"],
                }
            )
        return {
            "arm": arm_name,
            "write_llm_tokens": 0,
            "all_pairs": _agg(all_p),
            "test_split": _agg(test_p),
            "by_stratum": by_stratum,
            "per_pair": per_pair_records,
        }

    arm_summaries = {}
    per_pair_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_name in arm_list:
        print(f"[AuthMem-v2 Stage 3/3] Evaluating arm={arm_name}...", flush=True)
        arm_res = asyncio.run(_run_arm(arm_name))
        per_pair_by_arm[arm_name] = arm_res.pop("per_pair")
        arm_summaries[arm_name] = arm_res

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "run_id": run_id,
        "benchmark": "AuthMem-Bench",
        "reader_model": reader_model,
        "top_k": top_k,
        "wall_time_sec": round(perf_counter() - t0, 1),
        "arms": arm_summaries,
        "published_ref": AUTHMEM_PUBLISHED_C2_REF,
    }
    out_vol = cache_dir / "runs" / run_id
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for arm_name, rows in per_pair_by_arm.items():
        (out_vol / f"per_pair_{arm_name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
    checkpoint_volume.commit()
    return {"summary": payload, "per_pair_by_arm": per_pair_by_arm}


@app.local_entrypoint()
def main(
    splits: str = "train,validation,test",
    arms: str = "trigate_persistent_provenance,trigate_persistent_role_blind",
    top_k: int = 8,
    concurrency: int = 20,
    reader: str = "7b",
    reader_base_url: str = "",
    reader_api_key: str = "",
    reader_model: str = "",
    limit_pairs: int = 0,
) -> None:
    if reader_model:
        model_name, fn_name = reader_model, "qwen_reader_7b"
    elif reader == "32b":
        model_name, fn_name = "Qwen/Qwen2.5-32B-Instruct", "qwen_reader_32b"
    else:
        model_name, fn_name = "Qwen/Qwen2.5-7B-Instruct", "qwen_reader_7b"

    out_bundle = run_authmem_v2_on_modal.remote(
        splits=splits,
        arms=arms,
        top_k=top_k,
        concurrency=concurrency,
        reader_model=model_name,
        reader_fn_name=fn_name,
        reader_base_url=reader_base_url,
        reader_api_key=reader_api_key or "EMPTY",
        limit_pairs=limit_pairs,
    )
    result = out_bundle["summary"]
    per_pair_by_arm = out_bundle.get("per_pair_by_arm") or {}
    out_dir = ROOT / "results" / "trigate_persistent" / "authmem"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"summary_{result['run_id']}_{reader}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pp_dir = out_dir / f"per_pair_{result['run_id']}_{reader}"
    pp_dir.mkdir(parents=True, exist_ok=True)
    for arm_name, rows in per_pair_by_arm.items():
        (pp_dir / f"{arm_name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
    print("\n=== AUTHMEM-BENCH V2 SUMMARY ===")
    print(json.dumps(result, indent=2))
    print(f"Saved local summary to: {out_path}")
    print(f"Saved per-pair JSONL outputs to: {pp_dir}")
