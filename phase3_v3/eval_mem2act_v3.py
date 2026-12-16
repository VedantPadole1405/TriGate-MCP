"""Mem2ActBench Evaluation Runner for TriGate-SLM (Phase 3 v3 — Zero-LLM Write Path).

Reuses phase3's read-only schema utils, FastMCP mock server, ToolShortlister, hierarchical OG,
and hybrid BGE-M3 + BM25 active-snippet retrieval while keeping all v3 code & results isolated
in `phase3_v3/` and `results/phase3_v3/`.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.models import Candidate, Context, Field, Memory, Scope, Tool
from core.orchestrator import TriGateEngine
from mcp_adapter import discover
from memory.memory_store import MemoryStore
from phase3.eval_mem2act import (
    READER_PROMPT,
    _gold_tool_name,
    _maybe_call_checkpoint,
    _rank_hybrid_snippets,
    append_summary_csv,
    build_gate_config,
    default_policy,
    reader_json_schema,
    score_mem2act_task,
    write_tasks_csv,
)
from phase3.fastmcp_server import LocalFastMCPClient, build_mem2act_mcp_server
from phase3.schema_utils import load_mem2act_split, make_canonical_keys
from phase3.stage3_extractor import (
    CachedBatchEmbedder,
    Extraction,
    SCOPED_KEY_SEP,
    ToolShortlister,
    _json_type_for_value,
    _tokenize,
    decode_scoped_key,
    resolve_hierarchical_hints,
)
from phase3_v3.eval_phase1_v3 import resolve_v3_modal_clients_async
from phase3_v3.slm_extractor import SlmExtractionStats, TriGateSlmExtractor


def _pct_stats(vals: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    clean = [float(x) for x in vals if x is not None]
    if not clean:
        return None, None, None
    arr = np.asarray(clean, dtype=np.float64)
    return (
        round(float(arr.mean()), 3),
        round(float(np.percentile(arr, 50)), 3),
        round(float(np.percentile(arr, 95)), 3),
    )


def _measure_store_memory_bytes(
    store: MemoryStore,
    snippets: Sequence[str],
    *,
    embed_dim: int,
    embed_dtype_bytes: int = 2,
) -> dict[str, int]:
    """Compute exact stored memory footprint in bytes (records + metadata + snippets + fp16 embeddings)."""
    rec_meta_bytes = 0
    active_records = 0
    total_records = len(store._records)
    for ident, m in store._records.items():
        if m.active:
            active_records += 1
        rec_obj = {
            "key": m.key,
            "value": m.value,
            "scope": {
                "user": m.scope.user,
                "account": m.scope.account,
                "level": m.scope.level,
                "identifier": m.scope.identifier,
            },
            "timestamp": m.timestamp,
            "confidence": m.confidence,
            "source": m.source,
            "active": m.active,
            "expires_at": None if m.expires_at == float("inf") else m.expires_at,
            "reuse": store._reuse.get(ident, []),
            "last_reuse": store._last_reuse.get(ident),
            "conflict": ident in store._conflicts,
        }
        rec_meta_bytes += len(json.dumps(rec_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    snip_text_bytes = sum(len(s.encode("utf-8")) for s in snippets)
    # fp16 embeddings (2 bytes/dim by default) stored for every active record and every active validated snippet
    bytes_per_vec = max(0, int(embed_dim)) * max(1, int(embed_dtype_bytes))
    rec_emb_bytes = active_records * bytes_per_vec
    snip_emb_bytes = len(snippets) * bytes_per_vec
    emb_bytes = rec_emb_bytes + snip_emb_bytes
    total_bytes = rec_meta_bytes + snip_text_bytes + emb_bytes
    return {
        "total_records": total_records,
        "active_records": active_records,
        "deactivated_records": total_records - active_records,
        "active_snippets": len(snippets),
        "active_conflicts": len(store._conflicts),
        "records_metadata_bytes": rec_meta_bytes,
        "snippets_text_bytes": snip_text_bytes,
        "embeddings_bytes": emb_bytes,
        "total_bytes": total_bytes,
    }


async def _parallel_aprecompute(
    embedder: CachedBatchEmbedder,
    texts: Sequence[str],
    *,
    chunk_size: int = 64,
    max_parallel: int = 4,
) -> None:
    """Concurrently precompute missing embeddings across up to 4 T4 GPU containers."""
    missing = list(dict.fromkeys(t for t in texts if t not in embedder._cache))
    if not missing:
        return
    if embedder._async_embed_batch_fn is None or max_parallel <= 1 or len(missing) <= chunk_size:
        await embedder.aprecompute(missing, chunk_size=chunk_size)
        return
    chunks = [missing[i : i + chunk_size] for i in range(0, len(missing), chunk_size)]
    sem = asyncio.Semaphore(max_parallel)

    async def _run_chunk(batch: list[str]) -> None:
        async with sem:
            t0 = perf_counter()
            res = embedder._async_embed_batch_fn(batch)
            if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                res = await res
            embedder._record_batch(batch, res, (perf_counter() - t0) * 1000.0)

    await asyncio.gather(*(_run_chunk(c) for c in chunks))


def project_tools_for_scoped_candidates_v3(
    turn_tools: Sequence[Tool],
    candidates: Sequence[Candidate],
    all_tools: Sequence[Tool] | None = None,
    *,
    field_index: Mapping[str, list[tuple[Tool, Field]]] | None = None,
) -> list[Tool]:
    """Fast minimal 1-field schema projection for scoped/open keys (preserves exact IG/FG schema validation).

    Unlike the full-tool copy in v2, each scoped or open candidate projects ONLY its matched Field into
    a compact 1-field Tool wrapper (still validating against the parent tool's full JSON `input_schema`).
    This reduces unique projected `Tool.semantic_text` strings by ~20x and cuts `full_stream` precompute
    from ~20 min down to <30 s with identical schema validation semantics.
    """
    if not candidates:
        return list(turn_tools)

    turn_key_set = {f.key for t in turn_tools for f in t.all_fields}
    if not any((SCOPED_KEY_SEP in c.memory.key) or (c.memory.key not in turn_key_set) for c in candidates):
        return list(turn_tools)

    # Index turn_tools fields by base key for O(1) lookup.
    turn_by_key: dict[str, list[tuple[Tool, Field]]] = {}
    for t in turn_tools:
        for f in t.all_fields:
            turn_by_key.setdefault(f.key, []).append((t, f))

    projected: list[Tool] = []
    seen_wrapper_keys: set[tuple[str, str]] = set()
    included_base_tools: set[str] = set()

    for c in candidates:
        full_k = c.memory.key
        _, _, base_k = decode_scoped_key(full_k)
        is_scoped = SCOPED_KEY_SEP in full_k

        # Unscoped candidate already present in turn_tools -> reuse original tool directly (already embedded!)
        if not is_scoped and full_k in turn_by_key:
            for t, _ in turn_by_key[full_k]:
                if t.name not in included_base_tools:
                    projected.append(t)
                    included_base_tools.add(t.name)
            continue

        # Find best single schema-matching (Tool, Field): prefer turn_tools, then global field_index/all_tools.
        match_pair: tuple[Tool, Field] | None = None
        for pool_pairs in (
            turn_by_key.get(base_k, ()),
            field_index.get(base_k, ()) if field_index is not None else (),
        ):
            for t, f in pool_pairs:
                if t.accepts(f, c.memory.value):
                    match_pair = (t, f)
                    break
            if match_pair is not None:
                break
            if pool_pairs and match_pair is None:
                match_pair = pool_pairs[0]
                break

        if match_pair is None and field_index is None and all_tools:
            for t in all_tools:
                for f in t.all_fields:
                    if f.key == base_k:
                        if t.accepts(f, c.memory.value):
                            match_pair = (t, f)
                            break
                        if match_pair is None:
                            match_pair = (t, f)
                if match_pair is not None and match_pair[0].accepts(match_pair[1], c.memory.value):
                    break

        if match_pair is not None:
            t, f = match_pair
            if not is_scoped:
                if t.name not in included_base_tools:
                    projected.append(t)
                    included_base_tools.add(t.name)
                continue
            wkey = (t.name, full_k)
            if wkey in seen_wrapper_keys:
                continue
            seen_wrapper_keys.add(wkey)
            pf = Field(
                name=f.name,
                key=full_k,
                description=f.description,
                schema=f.schema,
                sources=f.sources,
                contextual=f.contextual,
            )
            projected.append(
                Tool(
                    t.name,
                    t.description,
                    t.input_schema,
                    () if pf.contextual else (pf,),
                    (pf,) if pf.contextual else (),
                    t.eligibility,
                )
            )
        else:
            # Open-key user fact: 1-field wrapper per unique key so identical keys share cached embeddings.
            wkey = ("__open_user_memory__", full_k)
            if wkey in seen_wrapper_keys:
                continue
            seen_wrapper_keys.add(wkey)
            jtype = _json_type_for_value(c.memory.value)
            prop_schema = {"type": jtype}
            of = Field(name=base_k, key=full_k, description=base_k.replace("_", " "), schema=prop_schema)
            projected.append(
                Tool(
                    name="__open_user_memory__",
                    description="Typed user fact extracted from conversation",
                    input_schema={"type": "object", "properties": {full_k: prop_schema}},
                    fields=(of,),
                )
            )

    return projected


def _shortlist_no_domain_routing(
    shortlister: ToolShortlister,
    query: str,
    q_vec: np.ndarray,
    *,
    top_k: int,
    active_memory_keys: Sequence[str] = (),
) -> tuple[list[Tool], float]:
    """Ablation helper (`- Domain Routing`): plain global hybrid BGE-M3 + BM25 ranking without 12-domain partitioning."""
    t0 = perf_counter()
    if not shortlister.tools:
        return [], 0.0
    scores = shortlister._rank_scores(
        query,
        q_vec,
        active_memory_keys=active_memory_keys,
        dense_weight=0.65,
        memory_boost=0.06,
    )
    order = np.argsort(-scores)[: min(top_k, len(shortlister.tools))].tolist()
    return [shortlister.tools[i] for i in order], (perf_counter() - t0) * 1000.0


def _process_turn_scoped(
    shared_store: MemoryStore,
    embedder: CachedBatchEmbedder,
    policy: Any,
    gate_cfg: Any,
    intent: str,
    candidates: Sequence[Candidate],
    gtools: Sequence[Tool],
    ctx: Context,
    now: float,
    *,
    use_forget_gate: bool = True,
) -> Any:
    """Run unmodified TriGateEngine IG/FG on only the candidate-matching identities in shared_store.

    Mathematically bit-for-bit equivalent to running on the full store under `rules_only=True` and
    `novelty_mode='key_scope'` (where IG & FG only inspect records sharing `(key, scope)` identity),
    while avoiding O(N^2) `deepcopy` over 10k+ unrelated records during `full_stream` ingestion.
    When `use_forget_gate=False` (ablation), InputGate still runs for novel keys while ForgetGate
    reconciliation (`Replace`/`Refresh`/`Deactivate`) is bypassed.
    """
    if not use_forget_gate:
        novel_cands = [c for c in candidates if c.memory.identity not in shared_store._records]
        if not novel_cands:
            from types import SimpleNamespace
            return SimpleNamespace(decisions=[], late_context={})
        candidates = novel_cands
    local_store = MemoryStore()
    touched_ids = {c.memory.identity for c in candidates}
    for ident in touched_ids:
        existing = shared_store._records.get(ident)
        if existing is not None:
            local_store._records[ident] = existing
        if ident in shared_store._conflicts:
            local_store._conflicts.add(ident)
        if ident in shared_store._reuse:
            local_store._reuse[ident] = list(shared_store._reuse[ident])
        if ident in shared_store._last_reuse:
            local_store._last_reuse[ident] = shared_store._last_reuse[ident]

    turn_engine = TriGateEngine(
        embedder,
        policy,
        replace(gate_cfg, rendering="no_enrichment"),
        store=local_store,
    )
    tr = turn_engine.process(intent, candidates, gtools, ctx, now=now)

    # Sync mutated records, conflicts, and reuse ledgers back into shared_store.
    for ident, rec in local_store._records.items():
        shared_store._records[ident] = rec
    for ident in touched_ids:
        if ident in local_store._conflicts:
            shared_store._conflicts.add(ident)
        else:
            shared_store._conflicts.discard(ident)
        if ident in local_store._reuse:
            shared_store._reuse[ident] = local_store._reuse[ident]
        else:
            shared_store._reuse.pop(ident, None)
        if ident in local_store._last_reuse:
            shared_store._last_reuse[ident] = local_store._last_reuse[ident]
        else:
            shared_store._last_reuse.pop(ident, None)
    shared_store.revision += 1
    return tr


def append_detailed_csv(csv_path: Path, row: Mapping[str, Any]) -> None:
    """Append full detailed summary metrics (all keys) to a v3 detailed CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    flat = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()}
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            existing_cols = next(csv.reader(f), [])
        cols = list(existing_cols) + [k for k in flat if k not in existing_cols]
        if cols != existing_cols:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                old_rows = list(csv.DictReader(f))
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for r in old_rows:
                    w.writerow(r)
                w.writerow(flat)
            return
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writerow(flat)
    else:
        cols = list(flat.keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow(flat)


def _serialize_slm(ext: Extraction, turn_tools: Sequence[Tool], st: SlmExtractionStats) -> dict[str, Any]:
    return {
        "intent": ext.intent,
        "tool_names": [t.name for t in turn_tools],
        "source_snippet": st.source_snippet,
        "candidates": [
            {
                "key": c.memory.key,
                "value": c.memory.value,
                "scope_level": c.memory.scope.level,
                "confidence": c.memory.confidence,
                "source": c.memory.source,
                "evidence": c.evidence,
                "durable_intent": c.durable_intent,
            }
            for c in ext.candidates
        ],
        "stats": {
            "shortlist_ms": st.shortlist_ms,
            "nli_ms": st.nli_ms,
            "gliner_ms": st.gliner_ms,
            "bind_ms": st.bind_ms,
        },
    }


def _deserialize_slm(
    rec: Mapping[str, Any],
    *,
    tool_by_name: Mapping[str, Tool],
    ctx: Context,
    now: float,
    flatten_scoped_keys: bool = False,
) -> tuple[Extraction, list[Tool], SlmExtractionStats]:
    cands: list[Candidate] = []
    seen_flat: set[tuple[str, str]] = set()
    for raw in rec.get("candidates", []):
        lvl = raw.get("scope_level", "persistent")
        if lvl == "persistent":
            scope = Scope(ctx.user, ctx.account, "persistent")
        elif lvl == "session":
            scope = Scope(ctx.user, ctx.account, "session", ctx.session)
        else:
            scope = Scope(ctx.user, ctx.account, "task", ctx.task)
        key_str = str(raw["key"])
        if flatten_scoped_keys:
            _, _, key_str = decode_scoped_key(key_str)
            dedup_k = (key_str, lvl)
            if dedup_k in seen_flat:
                continue
            seen_flat.add(dedup_k)
        mem = Memory(
            key=key_str,
            value=raw["value"],
            scope=scope,
            timestamp=now,
            confidence=float(raw.get("confidence", 0.8)),
            source=str(raw.get("source", "user")),
        )
        cands.append(
            Candidate(
                memory=mem,
                evidence=str(raw.get("evidence", "new")),
                durable_intent=bool(raw.get("durable_intent", True)),
            )
        )
    turn_tools = [tool_by_name[n] for n in rec.get("tool_names", []) if n in tool_by_name]
    s = rec.get("stats") or {}
    st = SlmExtractionStats(
        shortlist_ms=float(s.get("shortlist_ms", 0.0)),
        nli_ms=float(s.get("nli_ms", 0.0)),
        gliner_ms=float(s.get("gliner_ms", 0.0)),
        bind_ms=float(s.get("bind_ms", 0.0)),
        source_snippet=str(rec.get("source_snippet", "")),
    )
    return Extraction(intent=str(rec.get("intent", "")), candidates=cands), turn_tools, st


async def run_mem2act_v3_evaluation(
    *,
    dataset_dir: Path,
    results_csv: Path,
    out_dir: Path,
    gate_mode: str = "rules_only",
    ig_threshold: float = 0.60,
    modal_app: str = "trigate-phase3-v3-gpu",
    reader_model: str = "Qwen/Qwen2.5-7B-Instruct",
    top_k_tools: int = 16,
    ingest_top_k: int = 12,
    gold_tool_only: bool = False,
    eval_scope: str = "matched_sessions",
    limit: int | None = None,
    concurrency: int = 16,
    execution_env: str = "local_mac_to_modal_gpu",
    checkpoint_jsonl: Path | None = None,
    checkpoint_every: int = 20,
    extraction_cache_jsonl: Path | None = None,
    on_checkpoint=None,
    # Ablation switches (all default to full locked TriGate-SLM v3 behavior)
    ablation_name: str = "full",
    use_nli: bool = True,
    use_forget_gate: bool = True,
    use_scoped_keys: bool = True,
    use_domain_routing: bool = True,
    use_snippets: bool = True,
    use_regex_codes: bool = True,
    embed_dtype: str = "float16",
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
    fused_fn=None,
    async_fused_fn=None,
    reader_client=None,
) -> dict[str, Any]:
    wall_start = perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    sessions, qa_tasks, registry_specs = load_mem2act_split(dataset_dir)
    if limit is not None:
        qa_tasks = qa_tasks[:limit]

    has_write_hooks = (fused_fn is not None or async_fused_fn is not None) or (
        (nli_fn is not None or async_nli_fn is not None) and (gliner_fn is not None or async_gliner_fn is not None)
    )
    if (
        (shared_embedder is None and embed_batch_fn is None and async_embed_batch_fn is None)
        or not has_write_hooks
        or reader_client is None
    ):
        slm_svc, rd_c = await resolve_v3_modal_clients_async(modal_app=modal_app, reader_model=reader_model)
        async_embed_batch_fn = async_embed_batch_fn or (lambda texts: slm_svc.embed_batch.remote.aio(texts))
        async_nli_fn = async_nli_fn or (lambda p, h: slm_svc.nli_score.remote.aio(p, h))
        async_gliner_fn = async_gliner_fn or (lambda text, labels, thr: slm_svc.extract_spans.remote.aio(text, labels, thr))
        async_fused_fn = async_fused_fn or (
            lambda turn_text, clauses, labels, hyps, thr: slm_svc.analyze_clauses_fused.remote.aio(
                turn_text, clauses, labels, hyps, thr
            )
        )
        reader_client = reader_client or rd_c

    mcp_server, _ = build_mem2act_mcp_server(registry_specs)
    spec_keys = {s["name"]: make_canonical_keys(s) for s in registry_specs}
    embedder = shared_embedder if shared_embedder is not None else CachedBatchEmbedder(embed_batch_fn, async_embed_batch_fn=async_embed_batch_fn)
    gate_cfg = build_gate_config(gate_mode, ig_threshold, None)
    policy = default_policy()

    cid_to_session_idx: dict[str, int] = {}
    for idx, sess in enumerate(sessions):
        for cid in sess.get("original_conversation_ids", []):
            cid_to_session_idx[cid] = idx

    task_rows: list[dict[str, Any]] = []
    tot_rd_in = tot_rd_out = 0
    reader_in_list: list[float] = []
    shortlist_times: list[float] = []
    gliner_times: list[float] = []
    nli_times: list[float] = []
    gate_times: list[float] = []
    write_gate_times: list[float] = []
    write_turn_times: list[float] = []
    write_task_times: list[float] = []
    retrieval_times: list[float] = []
    reader_times: list[float] = []
    mcp_times: list[float] = []
    query_times: list[float] = []
    cycle_times: list[float] = []
    shortlist_hits = 0
    total_sessions_ingested = 0
    total_user_turns_ingested = 0
    final_kv_rows = 0
    gate_counts: dict[str, int] = {
        "ig_insert": 0,
        "ig_reconcile": 0,
        "ig_ignore": 0,
        "fg_replace": 0,
        "fg_refresh": 0,
        "fg_deactivate_conflict": 0,
        "fg_deactivate_other": 0,
        "slm_correction_candidates": 0,
    }

    def _accumulate_decisions(decisions: Sequence[Any], target: dict[str, int]) -> None:
        for d in decisions:
            if d.gate == "IG":
                if d.action == "Insert":
                    target["ig_insert"] += 1
                elif d.action == "Reconcile":
                    target["ig_reconcile"] += 1
                elif d.action == "Ignore":
                    target["ig_ignore"] += 1
            elif d.gate == "FG":
                if d.action == "Replace":
                    target["fg_replace"] += 1
                elif d.action == "Refresh":
                    target["fg_refresh"] += 1
                elif d.action == "Deactivate":
                    if d.reason == "unresolved conflict":
                        target["fg_deactivate_conflict"] += 1
                    else:
                        target["fg_deactivate_other"] += 1

    async with LocalFastMCPClient(mcp_server) as mcp_client:
        tools: list[Tool] = await discover(
            mcp_client,
            configure=lambda raw: Tool.from_mcp(
                raw,
                keys=spec_keys.get(raw["name"] if isinstance(raw, Mapping) else getattr(raw, "name", ""), {}),
            ),
        )
        tool_by_name = {t.name: t for t in tools}
        field_index: dict[str, list[tuple[Tool, Field]]] = {}
        for t in tools:
            for f in t.all_fields:
                field_index.setdefault(f.key, []).append((t, f))
        shortlister = ToolShortlister(tools, embedder, precompute_sync=False)
        await shortlister.abuild_index()
        embed_dim = int(shortlister.tool_matrix.shape[1]) if getattr(shortlister, "tool_matrix", None) is not None else 1024
        np_embed_dtype = np.float32 if str(embed_dtype).lower() == "float32" else np.float16
        embed_dtype_bytes = 4 if np_embed_dtype is np.float32 else 2
        embed_dtype_label = "float32" if np_embed_dtype is np.float32 else "float16"
        extractor = TriGateSlmExtractor(
            shortlister,
            nli_fn=nli_fn,
            async_nli_fn=async_nli_fn,
            gliner_fn=gliner_fn,
            async_gliner_fn=async_gliner_fn,
            fused_fn=fused_fn,
            async_fused_fn=async_fused_fn,
            ingest_top_k=ingest_top_k,
            scoped_keys=use_scoped_keys,
            allow_open_keys=True,
            default_scope_level="persistent",
            use_nli=use_nli,
            use_regex_codes=use_regex_codes,
            nli_other_thr=nli_other_thr,
            nli_hyp_thr=nli_hyp_thr,
        )

        clock_base = 1_800_000_000.0
        session_ext_cache: dict[int, list[dict[str, Any]]] = {}
        if extraction_cache_jsonl is not None and extraction_cache_jsonl.exists():
            for line in extraction_cache_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                session_ext_cache[int(rec["session_idx"])] = list(rec["turns"])
            if session_ext_cache:
                print(
                    f"[v3] Loaded {len(session_ext_cache)}/{len(sessions)} cached SLM session extractions",
                    flush=True,
                )

        async def ensure_sessions_extracted(sess_indices: Sequence[int]) -> None:
            if extraction_cache_jsonl is None:
                return
            missing = [idx for idx in sess_indices if idx not in session_ext_cache]
            if not missing:
                return
            ext_sem = asyncio.Semaphore(max(1, concurrency))
            ext_lock = asyncio.Lock()
            pending_ext: list[dict[str, Any]] = []
            done_ext = len(session_ext_cache)

            async def _flush_ext(force: bool = False) -> None:
                if not pending_ext or (not force and len(pending_ext) < checkpoint_every):
                    return
                extraction_cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with extraction_cache_jsonl.open("a", encoding="utf-8") as f:
                    for item in pending_ext:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
                flushed = len(pending_ext)
                pending_ext.clear()
                await _maybe_call_checkpoint(on_checkpoint)
                print(f"[v3-extract-cache] Saved +{flushed} sessions ({done_ext}/{len(sessions)} cached)", flush=True)

            async def _extract_one(s_idx: int) -> None:
                nonlocal done_ext
                async with ext_sem:
                    sess = sessions[s_idx]
                    ctx = Context("cache_user", "mem2act-acct", sess["session_id"], f"task_{s_idx}")
                    local_active: dict[str, Any] = {}
                    prior: list[str] = []
                    turn_recs: list[dict[str, Any]] = []
                    clock = clock_base + s_idx * 1000.0
                    for turn in sess.get("turns", []):
                        if turn.get("role") != "user":
                            continue
                        content = (turn.get("content") or "").strip()
                        if not content:
                            continue
                        clock += 1.0
                        ext, ttools, st = await extractor.aextract_turn(
                            content, prior, ctx, now=clock, active_memories=local_active
                        )
                        for c in ext.candidates:
                            local_active[c.memory.key] = c.memory.value
                        turn_recs.append(_serialize_slm(ext, ttools, st))
                        prior.append(content)
                    async with ext_lock:
                        session_ext_cache[s_idx] = turn_recs
                        pending_ext.append({"session_idx": s_idx, "session_id": sess["session_id"], "turns": turn_recs})
                        done_ext += 1
                        if done_ext <= 5 or done_ext % 50 == 0 or done_ext == len(sessions):
                            print(f"[v3-extract-cache] {done_ext}/{len(sessions)} sessions extracted", flush=True)
                        await _flush_ext(force=(len(session_ext_cache) >= len(sess_indices)))

            await asyncio.gather(*(_extract_one(i) for i in missing))
            async with ext_lock:
                await _flush_ext(force=True)

        def _record_active_snippets(
            engine: TriGateEngine,
            cands: Sequence[Candidate],
            snippet: str,
            snippet_map: dict[tuple[str, Scope], str],
        ) -> None:
            if not snippet or not cands:
                return
            for c in cands:
                rec = engine.store._records.get(c.memory.identity)
                if rec is not None and rec.active:
                    snippet_map[c.memory.identity] = snippet

        async def _precompute_cached_texts(sess_indices: Sequence[int], user_id: str) -> None:
            t_pre = perf_counter()
            batch_texts: list[str] = []
            dummy_ctx = Context(user_id, "mem2act-acct", "pre", "pre")
            for s_idx in sess_indices:
                for rec in session_ext_cache.get(s_idx, []):
                    if rec.get("intent"):
                        batch_texts.append(str(rec["intent"]))
                    if rec.get("candidates"):
                        ext_p, ttools_p, _ = _deserialize_slm(
                            rec,
                            tool_by_name=tool_by_name,
                            ctx=dummy_ctx,
                            now=clock_base,
                            flatten_scoped_keys=not use_scoped_keys,
                        )
                        for c in ext_p.candidates:
                            batch_texts.append(c.memory.semantic_text)
                        gtools_p = project_tools_for_scoped_candidates_v3(
                            ttools_p, ext_p.candidates, tools, field_index=field_index
                        )
                        for gt in gtools_p:
                            batch_texts.append(gt.semantic_text)
                            for gf in gt.all_fields:
                                batch_texts.append(gf.semantic_text)
            if batch_texts:
                uniq = list(dict.fromkeys(batch_texts))
                print(
                    f"[v3-precompute] Embedding {len(uniq)} unique strings (from {len(batch_texts)} refs)...",
                    flush=True,
                )
                await _parallel_aprecompute(embedder, uniq, chunk_size=64, max_parallel=4)
                print(
                    f"[v3-precompute] Done in {perf_counter() - t_pre:.1f}s",
                    flush=True,
                )

        shared_store: MemoryStore | None = None
        shared_engine: TriGateEngine | None = None
        shared_mem_snaps: list[Memory] = []
        shared_mem_matrix: np.ndarray | None = None
        shared_snippets_by_id: dict[tuple[str, Scope], str] = {}
        shared_active_snippets: list[str] = []
        shared_snippet_matrix: np.ndarray | None = None
        shared_snippet_bm25: BM25Okapi | None = None
        shared_mem_footprint: dict[str, int] = {}
        shared_records_by_key: dict[str, list[Memory]] = {}
        shared_conflicts_by_key: dict[str, set[tuple[str, Scope]]] = {}
        shared_engine_lock = asyncio.Lock()
        full_stream_ingest_ms = 0.0

        if eval_scope == "full_stream":
            all_idxs = list(range(len(sessions)))
            if extraction_cache_jsonl is not None:
                await ensure_sessions_extracted(all_idxs)
                await _precompute_cached_texts(all_idxs, "mem2act_user")
            shared_store = MemoryStore()
            shared_engine = TriGateEngine(embedder, policy, gate_cfg, store=shared_store)
            orig_cfg = shared_engine.config
            shared_engine.config = replace(orig_cfg, rendering="no_enrichment")
            clock = clock_base
            prior: list[str] = []
            try:
                for pos_i, s_idx in enumerate(all_idxs, start=1):
                    sess = sessions[s_idx]
                    total_sessions_ingested += 1
                    ctx = Context("mem2act_user", "mem2act-acct", sess["session_id"], f"task_{s_idx}")
                    cached_turns = session_ext_cache.get(s_idx)
                    c_idx = 0
                    for turn in sess.get("turns", []):
                        if turn.get("role") != "user":
                            continue
                        content = (turn.get("content") or "").strip()
                        if not content:
                            continue
                        clock += 1.0
                        total_user_turns_ingested += 1
                        if cached_turns is not None and c_idx < len(cached_turns):
                            ext, ttools, st = _deserialize_slm(
                                cached_turns[c_idx],
                                tool_by_name=tool_by_name,
                                ctx=ctx,
                                now=clock,
                                flatten_scoped_keys=not use_scoped_keys,
                            )
                            c_idx += 1
                        else:
                            active_map = {m.key: m.value for m in shared_store._records.values() if m.active}
                            ext, ttools, st = await extractor.aextract_turn(
                                content, prior, ctx, now=clock, active_memories=active_map
                            )
                        gate_counts["slm_correction_candidates"] += sum(1 for c in ext.candidates if c.evidence == "correction")
                        shortlist_times.append(st.shortlist_ms)
                        gliner_times.append(st.gliner_ms)
                        nli_times.append(st.nli_ms + st.bind_ms)
                        if ext.candidates:
                            gtools = project_tools_for_scoped_candidates_v3(
                                ttools, ext.candidates, tools, field_index=field_index
                            )
                            await embedder.aprecompute(
                                [ext.intent]
                                + [c.memory.semantic_text for c in ext.candidates]
                                + [gt.semantic_text for gt in gtools]
                                + [gf.semantic_text for gt in gtools for gf in gt.all_fields]
                            )
                            t_g = perf_counter()
                            if orig_cfg.rules_only and getattr(orig_cfg, "novelty_mode", "key_scope") == "key_scope":
                                tr_w = _process_turn_scoped(
                                    shared_store,
                                    embedder,
                                    policy,
                                    orig_cfg,
                                    ext.intent,
                                    ext.candidates,
                                    gtools,
                                    ctx,
                                    now=clock,
                                    use_forget_gate=use_forget_gate,
                                )
                            else:
                                cands_eff = (
                                    ext.candidates
                                    if use_forget_gate
                                    else [c for c in ext.candidates if c.memory.identity not in shared_store._records]
                                )
                                tr_w = (
                                    shared_engine.process(ext.intent, cands_eff, gtools, ctx, now=clock)
                                    if cands_eff
                                    else type("_EmptyTurn", (), {"decisions": []})()
                                )
                            g_ms = (perf_counter() - t_g) * 1000.0
                            _accumulate_decisions(tr_w.decisions, gate_counts)
                            _record_active_snippets(
                                shared_engine, ext.candidates, st.source_snippet or content[:400], shared_snippets_by_id
                            )
                        else:
                            g_ms = 0.0
                        gate_times.append(g_ms)
                        write_gate_times.append(g_ms)
                        turn_w_ms = st.shortlist_ms + st.nli_ms + st.gliner_ms + st.bind_ms + g_ms
                        write_turn_times.append(turn_w_ms)
                        full_stream_ingest_ms += turn_w_ms
                        prior.append(content)
                    if pos_i % 100 == 0 or pos_i == len(all_idxs):
                        print(
                            f"[v3 full_stream-gate] Gated {pos_i}/{len(all_idxs)} sessions (records={len(shared_engine.store._records)})",
                            flush=True,
                        )
            finally:
                shared_engine.config = orig_cfg

            base_ctx = Context("mem2act_user", "mem2act-acct", "eval_index", "eval_index")
            shared_mem_snaps = [m for m in shared_store._records.values() if m.active and base_ctx.owns(m.scope) and policy.can_read(m, base_ctx)]
            for m in shared_mem_snaps:
                shared_records_by_key.setdefault(m.key, []).append(m)
            for ident in shared_store._conflicts:
                shared_conflicts_by_key.setdefault(ident[0], set()).add(ident)
            if shared_mem_snaps:
                sem_texts = [m.semantic_text for m in shared_mem_snaps]
                await _parallel_aprecompute(embedder, sem_texts, chunk_size=64, max_parallel=4)
                shared_mem_matrix = np.asarray(await embedder.aembed_many(sem_texts), dtype=np_embed_dtype)
                embed_dim = int(shared_mem_matrix.shape[1])
            active_ids = {m.identity for m in shared_mem_snaps}
            shared_active_snippets = list(
                dict.fromkeys(
                    shared_snippets_by_id[mid]
                    for mid in active_ids
                    if mid in shared_snippets_by_id and shared_snippets_by_id[mid]
                )
            )
            if shared_active_snippets:
                await _parallel_aprecompute(embedder, shared_active_snippets, chunk_size=64, max_parallel=4)
                shared_snippet_matrix = np.asarray(await embedder.aembed_many(shared_active_snippets), dtype=np_embed_dtype)
                shared_snippet_bm25 = BM25Okapi([_tokenize(s) for s in shared_active_snippets])
            shared_mem_footprint = _measure_store_memory_bytes(
                shared_store, shared_active_snippets, embed_dim=embed_dim, embed_dtype_bytes=embed_dtype_bytes
            )
            print(
                f"[v3 full_stream] {shared_mem_footprint['active_records']}/{shared_mem_footprint['total_records']} "
                f"active KV records, {len(shared_active_snippets)} validated snippets, "
                f"stored={shared_mem_footprint['total_bytes'] / (1024 * 1024):.2f} MiB",
                flush=True,
            )
        elif extraction_cache_jsonl is not None:
            needed = sorted(
                {cid_to_session_idx[c] for t in qa_tasks for c in t.get("source_conversation_ids", []) if c in cid_to_session_idx}
            )
            await ensure_sessions_extracted(needed)
            await _precompute_cached_texts(needed, "pre_u")

        sem = asyncio.Semaphore(max(1, concurrency))
        ckpt_lock = asyncio.Lock()
        cached_results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        if checkpoint_jsonl is not None and checkpoint_jsonl.exists():
            for line in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cached_results[rec["row"]["qa_id"]] = (rec["row"], rec["acc"])
        pending_ckpt: list[dict[str, Any]] = []
        completed_count = len(cached_results)

        async def _flush_ckpt(force: bool = False) -> None:
            if checkpoint_jsonl is None or not pending_ckpt or (not force and len(pending_ckpt) < checkpoint_every):
                return
            checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_jsonl.open("a", encoding="utf-8") as f:
                for rec in pending_ckpt:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            pending_ckpt.clear()
            await _maybe_call_checkpoint(on_checkpoint)

        async def eval_single(q_idx: int, task: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any]]:
            nonlocal completed_count
            qa_id = task["qa_id"]
            if qa_id in cached_results:
                rc, ac = cached_results[qa_id]
                return q_idx, rc, ac
            async with sem:
                query = task["query"]
                gold_tool_name = _gold_tool_name(task, tool_by_name)
                ingest_ms = 0.0
                loc_sl: list[float] = []
                loc_gl: list[float] = []
                loc_nli: list[float] = []
                loc_gate: list[float] = []
                loc_wgate: list[float] = []
                loc_wturns: list[float] = []
                loc_gc: dict[str, int] = {k: 0 for k in gate_counts}
                loc_sess = loc_turns = 0

                if eval_scope == "matched_sessions":
                    sess_indices = sorted(
                        {cid_to_session_idx[c] for c in task.get("source_conversation_ids", []) if c in cid_to_session_idx}
                    )
                    store = MemoryStore()
                    engine = TriGateEngine(embedder, policy, gate_cfg, store=store)
                    local_snips: dict[tuple[str, Scope], str] = {}
                    clock = clock_base
                    prior_t: list[str] = []
                    user_id = f"user_{qa_id}"
                    for s_idx in sess_indices:
                        sess = sessions[s_idx]
                        loc_sess += 1
                        ctx = Context(user_id, "mem2act-acct", sess["session_id"], f"task_{s_idx}")
                        cached_turns = session_ext_cache.get(s_idx)
                        c_idx = 0
                        for turn in sess.get("turns", []):
                            if turn.get("role") != "user":
                                continue
                            content = (turn.get("content") or "").strip()
                            if not content:
                                continue
                            clock += 1.0
                            loc_turns += 1
                            if cached_turns is not None and c_idx < len(cached_turns):
                                ext, ttools, st = _deserialize_slm(
                                    cached_turns[c_idx],
                                    tool_by_name=tool_by_name,
                                    ctx=ctx,
                                    now=clock,
                                    flatten_scoped_keys=not use_scoped_keys,
                                )
                                c_idx += 1
                            else:
                                active_map = {m.key: m.value for m in engine.store.snapshot(ctx, policy) if m.active}
                                ext, ttools, st = await extractor.aextract_turn(
                                    content, prior_t, ctx, now=clock, active_memories=active_map
                                )
                            loc_gc["slm_correction_candidates"] += sum(1 for c in ext.candidates if c.evidence == "correction")
                            loc_sl.append(st.shortlist_ms)
                            loc_gl.append(st.gliner_ms)
                            loc_nli.append(st.nli_ms + st.bind_ms)
                            if ext.candidates or not gate_cfg.rules_only:
                                cands_m = (
                                    ext.candidates
                                    if use_forget_gate
                                    else [c for c in ext.candidates if c.memory.identity not in engine.store._records]
                                )
                                if cands_m or not gate_cfg.rules_only:
                                    gtools = project_tools_for_scoped_candidates_v3(
                                        ttools, cands_m, tools, field_index=field_index
                                    )
                                    await embedder.aprecompute(
                                        [ext.intent]
                                        + [c.memory.semantic_text for c in cands_m]
                                        + [gt.semantic_text for gt in gtools]
                                        + [gf.semantic_text for gt in gtools for gf in gt.all_fields]
                                    )
                                    t_g = perf_counter()
                                    tr_w = engine.process(ext.intent, cands_m, gtools, ctx, now=clock)
                                    g_ms = (perf_counter() - t_g) * 1000.0
                                    _accumulate_decisions(tr_w.decisions, loc_gc)
                                    _record_active_snippets(
                                        engine, cands_m, st.source_snippet or content[:400], local_snips
                                    )
                                else:
                                    g_ms = 0.0
                            else:
                                g_ms = 0.0
                            loc_gate.append(g_ms)
                            loc_wgate.append(g_ms)
                            turn_w_ms = st.shortlist_ms + st.nli_ms + st.gliner_ms + st.bind_ms + g_ms
                            loc_wturns.append(turn_w_ms)
                            ingest_ms += turn_w_ms
                            prior_t.append(content)
                    query_ctx = Context(user_id, "mem2act-acct", f"eval_{qa_id}", f"eval_{qa_id}")
                else:
                    assert shared_engine is not None and shared_store is not None
                    store = shared_store
                    engine = shared_engine
                    local_snips = shared_snippets_by_id
                    query_ctx = Context("mem2act_user", "mem2act-acct", f"eval_{qa_id}", f"eval_{qa_id}")

                if gold_tool_only:
                    gold_obj = tool_by_name.get(gold_tool_name)
                    if gold_obj is None:
                        raise KeyError(f"Gold tool {gold_tool_name!r} not found")
                    q_tools = [gold_obj]
                    q_sl_ms = 0.0
                    shortlist_hit = 1
                else:
                    active_keys = (
                        [m.key for m in shared_mem_snaps]
                        if eval_scope == "full_stream"
                        else [m.key for m in engine.store.snapshot(query_ctx, policy) if m.active]
                    )
                    if use_domain_routing:
                        q_tools, q_sl_ms = await shortlister.ashortlist(query, top_k=top_k_tools, active_memory_keys=active_keys)
                    else:
                        q_vec_pre = np.asarray((await embedder.aembed_many([query]))[0], dtype=np.float32)
                        q_tools, q_sl_ms = _shortlist_no_domain_routing(
                            shortlister, query, q_vec_pre, top_k=top_k_tools, active_memory_keys=active_keys
                        )
                    shortlist_hit = int(any(t.name == gold_tool_name for t in q_tools))
                loc_sl.append(q_sl_ms)

                t_ret = perf_counter()
                now_q = clock_base + 100_000.0 + q_idx
                q_vec = np.asarray((await embedder.aembed_many([query]))[0], dtype=np.float32)
                if eval_scope == "full_stream":
                    active_snaps = shared_mem_snaps
                    tool_keys = {f.key for t in q_tools for f in t.all_fields}
                    # Build a lock-free query-local MemoryStore containing ONLY records/conflicts matching tool_keys.
                    # Bit-for-bit equivalent to full store for OutputGate.resolve() + ground() without O(N) deepcopy!
                    q_local_store = MemoryStore()
                    for tk in tool_keys:
                        for m in shared_records_by_key.get(tk, ()):
                            q_local_store._records[m.identity] = m
                        for cid in shared_conflicts_by_key.get(tk, ()):
                            q_local_store._conflicts.add(cid)
                    query_engine = TriGateEngine(embedder, policy, gate_cfg, store=q_local_store)
                    turn_res = query_engine.process(query, [], q_tools, query_ctx, now=now_q)
                    conflicts_snap = set(shared_store._conflicts)
                    active_domains = list(dict.fromkeys(d for m in active_snaps for d in [decode_scoped_key(m.key)[0]] if d))
                    q_domains = shortlister.infer_query_domains(query, q_vec, active_domain_tags=active_domains)
                    hier_hints = resolve_hierarchical_hints(
                        q_tools, active_snaps, query=query, query_domains=q_domains,
                        tool_domains_by_name=shortlister.tool_domains_by_name,
                        ctx=query_ctx, now=now_q, policy=policy, cfg=gate_cfg, conflicts=conflicts_snap,
                    )
                    merged_hints = dict(hier_hints)
                    for tn, tc in turn_res.late_context.items():
                        merged_hints.setdefault(tn, tc)
                    bounded_kv: dict[str, Any] = {}
                    q_dom_set = set(q_domains)
                    if shared_mem_matrix is not None and active_snaps:
                        sims = shared_mem_matrix.astype(np.float32) @ q_vec
                        order = np.argsort(-sims).tolist()
                        # Top-15 most query-similar tool/domain-matched records, then top-10 global records (<=25 total)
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
                            m = active_snaps[idx_m]
                            bounded_kv.setdefault(m.key, m.value)
                    else:
                        for m in active_snaps:
                            if len(bounded_kv) >= 25:
                                break
                            d_tag, _, p_key = decode_scoped_key(m.key)
                            if p_key in tool_keys and (d_tag is None or d_tag in q_dom_set):
                                bounded_kv[m.key] = m.value
                    top_snips = (
                        _rank_hybrid_snippets(
                            query, q_vec, shared_active_snippets, shared_snippet_matrix.astype(np.float32), bm25=shared_snippet_bm25, top_k=6
                        )
                        if (use_snippets and shared_snippet_matrix is not None and shared_active_snippets)
                        else []
                    )
                    mem_context = {
                        "tool_hints": merged_hints,
                        "validated_memory_kv": bounded_kv,
                        "validated_source_snippets": top_snips,
                    }
                else:
                    query_engine = engine
                    snap_q = engine.store.snapshot(query_ctx, policy)
                    active_snaps = [m for m in snap_q if m.active]
                    await embedder.aprecompute([query] + [m.semantic_text for m in snap_q])
                    turn_res = engine.process(query, [], q_tools, query_ctx, now=now_q)
                    active_domains = list(dict.fromkeys(d for m in active_snaps for d in [decode_scoped_key(m.key)[0]] if d))
                    q_domains = shortlister.infer_query_domains(query, q_vec, active_domain_tags=active_domains)
                    hier_hints = resolve_hierarchical_hints(
                        q_tools, active_snaps, query=query, query_domains=q_domains,
                        tool_domains_by_name=shortlister.tool_domains_by_name,
                        ctx=query_ctx, now=now_q, policy=policy, cfg=gate_cfg, conflicts=set(engine.store._conflicts),
                    )
                    merged_hints = dict(hier_hints)
                    for tn, tc in turn_res.late_context.items():
                        merged_hints.setdefault(tn, tc)
                    active_kv: dict[str, Any] = {}
                    if len(active_snaps) > 40:
                        m_vecs = np.asarray(
                            await embedder.aembed_many([m.semantic_text for m in active_snaps]), dtype=np_embed_dtype
                        )
                        sims_m = m_vecs.astype(np.float32) @ q_vec
                        for idx_m in np.argsort(-sims_m)[:40].tolist():
                            active_kv[active_snaps[idx_m].key] = active_snaps[idx_m].value
                    else:
                        active_kv = {m.key: m.value for m in active_snaps}
                    active_ids = {m.identity for m in active_snaps}
                    cand_snips = list(dict.fromkeys(local_snips[mid] for mid in active_ids if mid in local_snips and local_snips[mid]))
                    top_snips = []
                    if use_snippets and cand_snips:
                        await embedder.aprecompute(cand_snips)
                        s_vecs = np.asarray(await embedder.aembed_many(cand_snips), dtype=np_embed_dtype)
                        top_snips = _rank_hybrid_snippets(query, q_vec, cand_snips, s_vecs.astype(np.float32), top_k=6)
                    mem_context = {
                        "tool_hints": merged_hints,
                        "validated_memory_kv": active_kv,
                        "validated_source_snippets": top_snips,
                    }
                    task_footprint = _measure_store_memory_bytes(
                        store, cand_snips, embed_dim=embed_dim, embed_dtype_bytes=embed_dtype_bytes
                    )
                ret_ms = (perf_counter() - t_ret) * 1000.0
                retrieval_ms = q_sl_ms + ret_ms
                loc_gate.append(ret_ms)
                if eval_scope == "full_stream":
                    task_footprint = shared_mem_footprint

                tool_views = [{"name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in q_tools]
                r_schema = reader_json_schema([t.name for t in q_tools])
                reader_payload = {"query": query, "tools": tool_views, "memory_context": mem_context}
                reader_content = json.dumps(reader_payload, ensure_ascii=False)
                # Guard against vLLM 8192-token context ceiling on unusually verbose 16-tool schemas.
                if len(reader_content) > 20000:
                    trimmed_ctx = {
                        "tool_hints": mem_context.get("tool_hints") or {},
                        "validated_memory_kv": dict(list((mem_context.get("validated_memory_kv") or {}).items())[:15]),
                        "validated_source_snippets": [
                            s[:280] for s in (mem_context.get("validated_source_snippets") or [])[:4]
                        ],
                    }
                    reader_content = json.dumps(
                        {"query": query, "tools": tool_views, "memory_context": trimmed_ctx}, ensure_ascii=False
                    )
                if len(reader_content) > 23000:
                    compact_tools = [
                        {
                            "name": t["name"],
                            "description": (t.get("description") or "")[:200],
                            "inputSchema": t["inputSchema"],
                        }
                        for t in tool_views
                    ]
                    reader_content = json.dumps(
                        {"query": query, "tools": compact_tools, "memory_context": trimmed_ctx}, ensure_ascii=False
                    )
                t_rd = perf_counter()
                rd_resp = await asyncio.to_thread(
                    reader_client.chat.completions.create,
                    model=reader_model,
                    temperature=0,
                    max_tokens=768,
                    messages=[
                        {"role": "system", "content": READER_PROMPT},
                        {"role": "user", "content": reader_content},
                    ],
                    response_format={"type": "json_schema", "json_schema": {"name": "mem2act_reader_v3", "strict": True, "schema": r_schema}},
                )
                rd_ms = (perf_counter() - t_rd) * 1000.0
                r_usage = getattr(rd_resp, "usage", None)
                r_in = int(getattr(r_usage, "prompt_tokens", 0) or 0)
                r_out = int(getattr(r_usage, "completion_tokens", 0) or 0)

                try:
                    raw_rd = json.loads(rd_resp.choices[0].message.content or "{}")
                except json.JSONDecodeError:
                    raw_rd = {"action": "clarify", "tool": None, "arguments": [], "missing_fields": []}
                pred_tool = raw_rd.get("tool")
                pred_args = {p["name"]: p["value"] for p in raw_rd.get("arguments", []) if isinstance(p, dict) and "name" in p}

                mcp_ms = 0.0
                schema_valid = False
                selected_obj = next((t for t in q_tools if t.name == pred_tool), None)
                if selected_obj is not None and raw_rd.get("action") == "call":
                    final_args = dict(pred_args)
                    grounded = query_engine.ground(turn_res, selected_obj, pred_args, now=now_q)
                    for k, v in grounded.arguments.items():
                        final_args.setdefault(k, v)
                    sel_hints = ((mem_context.get("tool_hints") or {}).get(selected_obj.name) or {}).get("argument_hints") or {}
                    f_by_name = {f.name: f for f in selected_obj.fields}
                    for hk, hv in sel_hints.items():
                        if hk not in final_args and hk in f_by_name and selected_obj.accepts(f_by_name[hk], hv):
                            final_args[hk] = hv

                    t_mcp = perf_counter()
                    mcp_res = await mcp_client.call_tool(selected_obj.name, arguments=final_args)
                    mcp_ms = (perf_counter() - t_mcp) * 1000.0
                    schema_valid = not bool(mcp_res.get("isError", True))
                    if schema_valid and grounded.ready:
                        if eval_scope == "full_stream":
                            query_engine.mark_validated_reuse(grounded, query_ctx, now=now_q)
                        else:
                            engine.mark_validated_reuse(grounded, query_ctx, now=now_q)
                    pred_args = final_args

                q_ms = retrieval_ms + rd_ms + mcp_ms
                task_write_ms = (
                    full_stream_ingest_ms / max(len(qa_tasks), 1)
                    if eval_scope == "full_stream"
                    else ingest_ms
                )
                c_ms = task_write_ms + q_ms
                sc = score_mem2act_task(pred_tool, pred_args, task, schema_valid=schema_valid)
                meta = task.get("complexity_metadata") or {}
                level_name = str(meta.get("level_name", ""))
                source_count = int(meta.get("source_count", 1) or 1)
                kv_now = int(task_footprint.get("total_records", len(store._records)))
                active_kv_now = int(task_footprint.get("active_records", kv_now))
                stored_bytes_now = int(task_footprint.get("total_bytes", 0))

                row = {
                    "run_id": run_id,
                    "qa_id": qa_id,
                    "arm": "trigate_slm_v3",
                    "gold_tool": gold_tool_name,
                    "pred_tool": pred_tool,
                    "shortlist_hit": shortlist_hit,
                    **sc,
                    "level_name": level_name,
                    "source_count": source_count,
                    "system1_input_tokens": 0,
                    "system1_output_tokens": 0,
                    "reader_input_tokens": r_in,
                    "reader_output_tokens": r_out,
                    "write_ms": round(task_write_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "reader_ms": round(rd_ms, 2),
                    "query_ms": round(q_ms, 2),
                    "cycle_ms": round(c_ms, 2),
                    "mcp_call_ms": round(mcp_ms, 2),
                    "kv_rows": kv_now,
                    "active_records": active_kv_now,
                    "stored_memory_bytes": stored_bytes_now,
                }
                acc = {
                    "r_in": r_in, "r_out": r_out, "sl": loc_sl, "gl": loc_gl, "nli": loc_nli,
                    "gate": loc_gate, "wgate": loc_wgate, "wturns": loc_wturns, "wtask_ms": task_write_ms,
                    "ret_ms": retrieval_ms, "rd_ms": rd_ms, "mcp_ms": mcp_ms, "q_ms": q_ms, "c_ms": c_ms,
                    "hit": shortlist_hit, "sess": loc_sess, "turns": loc_turns,
                    "kv": kv_now, "footprint": task_footprint, "gc": loc_gc,
                }
                async with ckpt_lock:
                    completed_count += 1
                    if completed_count <= 5 or completed_count % 20 == 0 or completed_count == len(qa_tasks):
                        print(
                            f"[v3 {completed_count}/{len(qa_tasks)}] {qa_id} lvl={sc['level']} "
                            f"tool_ok={sc['tool_selection_correct']} F1={sc['arg_f1']:.3f} "
                            f"ret_ms={retrieval_ms:.0f} q_ms={q_ms:.0f} active={active_kv_now}",
                            flush=True,
                        )
                    pending_ckpt.append({"row": row, "acc": acc})
                    await _flush_ckpt(force=(completed_count == len(qa_tasks)))
                return q_idx, row, acc

        results_list = await asyncio.gather(*(eval_single(i, t) for i, t in enumerate(qa_tasks)))
        async with ckpt_lock:
            await _flush_ckpt(force=True)
        results_list.sort(key=lambda x: x[0])
        task_footprints: list[dict[str, int]] = []
        for _, row, acc in results_list:
            task_rows.append(row)
            tot_rd_in += acc["r_in"]
            tot_rd_out += acc["r_out"]
            reader_in_list.append(float(acc["r_in"]))
            shortlist_times.extend(acc["sl"])
            gliner_times.extend(acc["gl"])
            nli_times.extend(acc["nli"])
            gate_times.extend(acc["gate"])
            write_gate_times.extend(acc.get("wgate", []))
            write_turn_times.extend(acc.get("wturns", []))
            write_task_times.append(float(acc.get("wtask_ms", 0.0)))
            retrieval_times.append(float(acc.get("ret_ms", 0.0)))
            reader_times.append(acc["rd_ms"])
            mcp_times.append(acc["mcp_ms"])
            query_times.append(acc["q_ms"])
            cycle_times.append(acc["c_ms"])
            shortlist_hits += acc["hit"]
            total_sessions_ingested += acc["sess"]
            total_user_turns_ingested += acc["turns"]
            final_kv_rows += acc["kv"]
            if acc.get("footprint"):
                task_footprints.append(acc["footprint"])
            for k, v in (acc.get("gc") or {}).items():
                gate_counts[k] = gate_counts.get(k, 0) + int(v)
        if eval_scope == "full_stream" and shared_store is not None:
            final_kv_rows = len(shared_store._records)
            final_footprint = shared_mem_footprint
            mean_active_records = float(shared_mem_footprint.get("active_records", 0))
            mean_total_bytes = float(shared_mem_footprint.get("total_bytes", 0))
            mean_meta_bytes = float(shared_mem_footprint.get("records_metadata_bytes", 0))
            mean_snip_bytes = float(shared_mem_footprint.get("snippets_text_bytes", 0))
            mean_emb_bytes = float(shared_mem_footprint.get("embeddings_bytes", 0))
            active_conflicts_count = len(shared_store._conflicts)
        else:
            final_footprint = {
                "total_records": sum(fp["total_records"] for fp in task_footprints),
                "active_records": sum(fp["active_records"] for fp in task_footprints),
                "deactivated_records": sum(fp["deactivated_records"] for fp in task_footprints),
                "active_snippets": sum(fp["active_snippets"] for fp in task_footprints),
                "records_metadata_bytes": sum(fp["records_metadata_bytes"] for fp in task_footprints),
                "snippets_text_bytes": sum(fp["snippets_text_bytes"] for fp in task_footprints),
                "embeddings_bytes": sum(fp["embeddings_bytes"] for fp in task_footprints),
                "total_bytes": sum(fp["total_bytes"] for fp in task_footprints),
            }
            n_fp = max(len(task_footprints), 1)
            mean_active_records = round(final_footprint["active_records"] / n_fp, 2)
            mean_total_bytes = round(final_footprint["total_bytes"] / n_fp, 2)
            mean_meta_bytes = round(final_footprint["records_metadata_bytes"] / n_fp, 2)
            mean_snip_bytes = round(final_footprint["snippets_text_bytes"] / n_fp, 2)
            mean_emb_bytes = round(final_footprint["embeddings_bytes"] / n_fp, 2)
            active_conflicts_count = sum(int(fp.get("active_conflicts", 0)) for fp in task_footprints)

    wall_s = perf_counter() - wall_start
    emb_stats = embedder.stats()

    def _safe_mean(vals: Sequence[float | None]) -> float | None:
        clean = [float(x) for x in vals if x is not None]
        return round(mean(clean), 6) if clean else None

    def _level_f1(lvl: str) -> float | None:
        return _safe_mean([r["arg_f1"] for r in task_rows if r["level"] == lvl])

    conflict_rows = [r for r in task_rows if r.get("has_temporal_conflict")]
    multihop_l4_rows = [r for r in task_rows if r.get("level") == "L4" and not r.get("has_temporal_conflict")]
    multi_source_rows = [r for r in task_rows if int(r.get("source_count", 1) or 1) >= 2]

    w_turn_mean, w_turn_p50, w_turn_p95 = _pct_stats(write_turn_times)
    w_task_mean, w_task_p50, w_task_p95 = _pct_stats(write_task_times)
    ret_mean, ret_p50, ret_p95 = _pct_stats(retrieval_times)
    q_mean, q_p50, q_p95 = _pct_stats(query_times)
    cyc_mean, cyc_p50, cyc_p95 = _pct_stats(cycle_times)
    rd_in_mean, rd_in_p50, rd_in_p95 = _pct_stats(reader_in_list)

    tot_llm_tokens = tot_rd_in + tot_rd_out
    n_tasks = len(task_rows)
    reported_scope = f"{eval_scope}_gold1" if gold_tool_only else eval_scope
    summary_row = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_env": execution_env,
        "dataset_split": dataset_dir.name,
        "eval_scope": reported_scope,
        "arm": "trigate_slm_v3" if ablation_name == "full" else f"trigate_slm_v3_ablation_{ablation_name}",
        "ablation": ablation_name,
        "gate_mode": gate_mode,
        "store_backend": "memory",
        "system1_model": "DeBERTa-v3-NLI+GLiNER+BGE-M3 (0-LLM)",
        "reader_model": reader_model,
        "embed_model": "BAAI/bge-m3",
        "gliner_model": "urchade/gliner_medium-v2.1",
        "top_k_tools": 1 if gold_tool_only else top_k_tools,
        "ig_threshold": ig_threshold,
        "n_tasks": n_tasks,
        "n_sessions_ingested": total_sessions_ingested,
        "n_user_turns_ingested": total_user_turns_ingested,
        "shortlist_recall_at_k": round(shortlist_hits / n_tasks, 6) if n_tasks else 0.0,
        "tool_selection_accuracy": _safe_mean([r["tool_selection_correct"] for r in task_rows]),
        "argument_precision": _safe_mean([r["arg_precision"] for r in task_rows]),
        "argument_recall": _safe_mean([r["arg_recall"] for r in task_rows]),
        "argument_f1": _safe_mean([r["arg_f1"] for r in task_rows]),
        "argument_exact_match": _safe_mean([r["exact_match"] for r in task_rows]),
        "schema_valid_rate": _safe_mean([r["schema_valid"] for r in task_rows]),
        "explicit_arg_recall": _safe_mean([r["explicit_recall"] for r in task_rows]),
        "inferred_arg_recall": _safe_mean([r["inferred_recall"] for r in task_rows]),
        "temporal_conflict_f1": _safe_mean([r["arg_f1"] for r in conflict_rows]),
        "conflict_resolution_n": len(conflict_rows),
        "conflict_resolution_f1": _safe_mean([r["arg_f1"] for r in conflict_rows]),
        "conflict_resolution_exact_match": _safe_mean([r["exact_match"] for r in conflict_rows]),
        "conflict_resolution_tsa": _safe_mean([r["tool_selection_correct"] for r in conflict_rows]),
        "l4_multihop_f1": _safe_mean([r["arg_f1"] for r in multihop_l4_rows]),
        "multi_source_evolution_n": len(multi_source_rows),
        "multi_source_evolution_f1": _safe_mean([r["arg_f1"] for r in multi_source_rows]),
        "multi_source_evolution_em": _safe_mean([r["exact_match"] for r in multi_source_rows]),
        "l1_f1": _level_f1("L1"),
        "l2_f1": _level_f1("L2"),
        "l3_f1": _level_f1("L3"),
        "l4_f1": _level_f1("L4"),
        # Token accounting: split cleanly into write / gate / retrieval / reader
        "system1_input_tokens": 0,
        "system1_output_tokens": 0,
        "llm_tokens_write": 0,
        "llm_tokens_gate": 0,
        "llm_tokens_retrieval": 0,
        "llm_tokens_reader": tot_llm_tokens,
        "reader_input_tokens": tot_rd_in,
        "reader_input_tokens_mean": rd_in_mean,
        "reader_input_tokens_p50": rd_in_p50,
        "reader_input_tokens_p95": rd_in_p95,
        "reader_output_tokens": tot_rd_out,
        "embedding_tokens": emb_stats["embedding_tokens"],
        "total_llm_tokens": tot_llm_tokens,
        "avg_tokens_per_task": round(tot_llm_tokens / n_tasks, 2) if n_tasks else 0.0,
        # Stored memory size (bytes, including fp16 embeddings + metadata) & active records
        "embed_dim": embed_dim,
        "embed_dtype": embed_dtype_label,
        "postgres_kv_rows": final_kv_rows,
        "total_memory_records": final_footprint["total_records"],
        "active_memory_records": final_footprint["active_records"],
        "deactivated_memory_records": final_footprint["deactivated_records"],
        "mean_active_memory_records_per_task": mean_active_records,
        "active_validated_snippets": final_footprint["active_snippets"],
        "stored_records_metadata_bytes": final_footprint["records_metadata_bytes"],
        "stored_snippets_text_bytes": final_footprint["snippets_text_bytes"],
        "stored_embeddings_bytes": final_footprint["embeddings_bytes"],
        "stored_memory_total_bytes": final_footprint["total_bytes"],
        "mean_stored_memory_bytes_per_task": mean_total_bytes,
        "mean_stored_metadata_bytes_per_task": mean_meta_bytes,
        "mean_stored_snippets_bytes_per_task": mean_snip_bytes,
        "mean_stored_embeddings_bytes_per_task": mean_emb_bytes,
        # Write-path gate/reconciliation telemetry
        "ig_insert_count": gate_counts["ig_insert"],
        "ig_reconcile_count": gate_counts["ig_reconcile"],
        "ig_ignore_count": gate_counts["ig_ignore"],
        "fg_replace_count": gate_counts["fg_replace"],
        "fg_refresh_count": gate_counts["fg_refresh"],
        "fg_deactivate_conflict_count": gate_counts["fg_deactivate_conflict"],
        "fg_deactivate_other_count": gate_counts["fg_deactivate_other"],
        "slm_correction_candidates": gate_counts["slm_correction_candidates"],
        "active_conflicts_count": active_conflicts_count,
        # Latency: write (per-turn + per-task), retrieval, end-to-end (query + full cycle), each mean/P50/P95
        "index_ms": round(shortlister.index_ms, 2),
        "mean_shortlist_ms": _safe_mean(shortlist_times),
        "mean_gliner_ms": _safe_mean(gliner_times),
        "mean_system1_ms": _safe_mean(nli_times),
        "mean_gate_ms": _safe_mean(gate_times),
        "mean_write_gate_ms": _safe_mean(write_gate_times),
        "mean_reader_ms": _safe_mean(reader_times),
        "mean_mcp_call_ms": _safe_mean(mcp_times),
        "write_turn_ms_mean": w_turn_mean,
        "write_turn_ms_p50": w_turn_p50,
        "write_turn_ms_p95": w_turn_p95,
        "write_task_ms_mean": w_task_mean,
        "write_task_ms_p50": w_task_p50,
        "write_task_ms_p95": w_task_p95,
        "full_stream_write_total_ms": round(full_stream_ingest_ms, 2) if eval_scope == "full_stream" else None,
        "retrieval_ms_mean": ret_mean,
        "retrieval_ms_p50": ret_p50,
        "retrieval_ms_p95": ret_p95,
        "mean_query_ms": q_mean,
        "p50_query_ms": q_p50,
        "p95_query_ms": q_p95,
        "e2e_query_ms_mean": q_mean,
        "e2e_query_ms_p50": q_p50,
        "e2e_query_ms_p95": q_p95,
        "mean_cycle_ms": cyc_mean,
        "e2e_cycle_ms_mean": cyc_mean,
        "e2e_cycle_ms_p50": cyc_p50,
        "e2e_cycle_ms_p95": cyc_p95,
        "total_wall_s": round(wall_s, 3),
        "gate_weights_json": json.dumps({"alpha": gate_cfg.alpha, "theta_I": gate_cfg.theta_I}),
    }

    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_tasks_csv(run_dir / "tasks.csv", task_rows)
    (run_dir / "summary.json").write_text(json.dumps(summary_row, indent=2), encoding="utf-8")
    append_summary_csv(results_csv, summary_row)
    append_detailed_csv(results_csv.with_name("eval_results_detailed.csv"), summary_row)
    return summary_row
