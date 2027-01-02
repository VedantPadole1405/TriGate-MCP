"""Phase 3 v3 evaluation helpers, copied from the user's phase3 branch.
No Modal, FastMCP mock provider, Postgres or Phase 1 evaluator dependencies needed.
"""
from __future__ import annotations
from typing import Any, Mapping, Sequence
import numpy as np
from rank_bm25 import BM25Okapi
from core.models import Candidate, Field, Memory, Scope, Tool, Policy
from memory.memory_store import MemoryStore
from phase3.stage3_extractor import SCOPED_KEY_SEP, decode_scoped_key, _json_type_for_value, _tokenize
import json

def default_policy() -> Policy:
    return Policy(
        can_write=lambda m, c: c.matches(m.scope) and m.source in {"user", "provider"},
        can_read=lambda m, c: c.owns(m.scope),
        can_delete=lambda ident, c: c.owns(ident[1]),
        trusted=lambda m, f, c: m.source in f.sources,
        revoked=lambda m, c: False,
        can_disclose=lambda m, t, f, c: c.matches(m.scope),
    )

def _rank_hybrid_snippets(
    query: str,
    q_vec: np.ndarray,
    snippets: Sequence[str],
    snippet_matrix: np.ndarray,
    *,
    bm25: BM25Okapi | None = None,
    top_k: int = 6,
    dense_weight: float = 0.65,
) -> list[str]:
    """Rank gate-validated active source snippets with hybrid BGE-M3 + BM25 (<2 ms CPU)."""
    if not snippets:
        return []
    q_norm = float(np.linalg.norm(q_vec))
    qn = q_vec / q_norm if q_norm > 0 else q_vec
    s_norms = np.linalg.norm(snippet_matrix, axis=1, keepdims=True)
    s_norms = np.where(s_norms > 0, s_norms, 1.0)
    dense = 0.5 * (((snippet_matrix / s_norms) @ qn) + 1.0)
    if bm25 is None:
        bm25 = BM25Okapi([_tokenize(s) for s in snippets])
    bm_raw = np.asarray(bm25.get_scores(_tokenize(query)), dtype=np.float32)
    bm_max = float(bm_raw.max()) if bm_raw.size else 0.0
    bm_norm = bm_raw / bm_max if bm_max > 0 else bm_raw
    scores = dense_weight * dense + (1.0 - dense_weight) * bm_norm
    return [snippets[i] for i in np.argsort(-scores)[:top_k].tolist()]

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
