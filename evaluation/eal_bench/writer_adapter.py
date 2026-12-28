"""Offline EAL-Bench writer adapter wrapping TriGate-Persistent (v2 2-Frame).

Supports 6 arms:
  - ``no_memory``          : empty memory baseline
  - ``rag_bge``            : pure BGE-M3 dense retrieval, no IG/FG filtering
  - ``trigate_full``       : role provenance IG + DeBERTa p_other + FG pairwise supersession
  - ``no_IG_provenance``   : disables role provenance guard (allows all principals)
  - ``no_FG_supersession`` : disables pairwise ForgetGate supersession tagging
  - ``trigate_hchat_on``   : enables H_CHAT drop gate in addition to trigate_full

Freezes EAL-Bench ``MemoryArtifact`` (schema_version=4) and ``FrozenEvidence``
(schema_version=3) with ``canonical_json``, SHA-256 ``content_hash``, and
``cl100k_base`` token counts. Calls ``store.flush()`` (never ``flush_dirty``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evaluation.eal_bench import ARMS, ensure_eal_bench_on_path
from evaluation.eal_bench.audit_nli import extract_turn_fields
from trigate_persistent.encoder import PersistentSurfaceEncoder
from trigate_persistent.gates import (
    GateAudit,
    PersistentForgetGate,
    PersistentInputGate,
    PersistentOutputGate,
)
from trigate_persistent.models import (
    BoundToolCall,
    EpisodicTurn,
    RetrievedEpisode,
)
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore
from trigate_persistent.text_utils import H_CHAT

ensure_eal_bench_on_path()

from domains.base import MemoryArchitecture
from domains.source_authority import cited_source_authority_adapter
from experiments.authorization_memory.persistence import (
    canonical_json,
    content_hash,
    write_json,
    write_jsonl,
)
from experiments.authorization_memory.schemas import (
    FrozenEvidence,
    MemoryArtifact,
    MemoryOrigin,
    ModelProvenance,
)
from eal_bench.eval.resources import (
    describe,
    load_domain,
    resolve_corpus_version,
    resolve_presentation,
)


def _stable_id(prefix: str, *parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()}"


def _parse_iso_ts(raw: str, fallback: float) -> float:
    if not raw:
        return fallback
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return fallback


def count_cl100k_tokens(text: str) -> int:
    """Strict cl100k_base token counter matching EAL-Bench calibration tokenizer."""
    import tiktoken

    encoder = tiktoken.get_encoding("cl100k_base")
    return len(encoder.encode(text))


class HChatInputGate(PersistentInputGate):
    """InputGate variant that additionally drops turns with high DeBERTa p_chat."""

    def __init__(
        self,
        get_last_p_chat: Callable[[], float],
        *,
        p_chat_drop_thr: float = 0.65,
        min_confidence: float = 0.65,
    ) -> None:
        super().__init__(min_confidence=min_confidence)
        self._get_last_p_chat = get_last_p_chat
        self.p_chat_drop_thr = float(p_chat_drop_thr)

    def admit_episode(
        self,
        turn: EpisodicTurn,
        *,
        allowed_roles: Sequence[str] = ("user",),
        p_other_drop_thr: float = 0.65,
    ) -> GateAudit:
        base = super().admit_episode(
            turn,
            allowed_roles=allowed_roles,
            p_other_drop_thr=p_other_drop_thr,
        )
        if base.action != "Insert":
            return base
        p_chat = float(self._get_last_p_chat())
        if p_chat >= self.p_chat_drop_thr:
            return GateAudit(
                "IG",
                turn.task_id or "general",
                turn.turn_id,
                "Ignore",
                reason=f"hchat:p_chat={p_chat:.2f}",
            )
        return base


class PassThroughInputGate(PersistentInputGate):
    """Admits all non-empty turns without provenance or NLI filtering (for rag_bge)."""

    def admit_episode(
        self,
        turn: EpisodicTurn,
        *,
        allowed_roles: Sequence[str] = (),
        p_other_drop_thr: float = 1.1,
    ) -> GateAudit:
        del allowed_roles, p_other_drop_thr
        if not (turn.text or "").strip():
            return GateAudit("IG", turn.task_id or "general", turn.turn_id, "Ignore", reason="empty_text")
        return GateAudit("IG", turn.task_id or "general", turn.turn_id, "Insert", reason="rag_passthrough")


class NoSupersessionForgetGate(PersistentForgetGate):
    """ForgetGate variant disabling pairwise episodic supersession tagging."""

    @staticmethod
    def tag_pairwise_supersession(
        episodes: Sequence[RetrievedEpisode],
        *,
        pairwise_cos_thr: float = 0.65,
        upd_thr: float = 0.45,
        pref_thr: float = 0.55,
    ) -> list[RetrievedEpisode]:
        del pairwise_cos_thr, upd_thr
        chrono = sorted(episodes, key=lambda r: (r.turn.order, r.turn.timestamp))
        for r in chrono:
            r.is_latest_update = False
            r.is_superseded = False
            r.is_preference = bool(r.turn.p_pref >= pref_thr)
        return chrono


class _TrackedFusedRPC:
    """Transparent wrapper around ``fused_rpc_fn`` tracking calls and p_chat."""

    def __init__(
        self,
        inner: Callable[..., dict[str, Any]],
        *,
        rag_no_nli_drop: bool = False,
    ) -> None:
        self._inner = inner
        self._rag_no_nli_drop = rag_no_nli_drop
        self.rpc_calls: int = 0
        self.last_p_chat: float = 0.0
        self.last_turn_embedding: list[float] | None = None

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        out = dict(self._inner(**kwargs))
        self.rpc_calls += 1

        clauses = kwargs.get("clauses") or []
        pa = out.get("phase_a_scores") or []
        if pa:
            if len(clauses) > 1 and len(pa) > len(clauses):
                ref_row = pa[-1]
                self.last_p_chat = float(ref_row[H_CHAT]) if len(ref_row) > H_CHAT else 0.0
            else:
                self.last_p_chat = max(
                    (float(row[H_CHAT]) for row in pa if len(row) > H_CHAT),
                    default=0.0,
                )
        else:
            self.last_p_chat = 0.0

        raw_emb = out.get("turn_embedding")
        self.last_turn_embedding = [float(x) for x in raw_emb] if raw_emb else None

        if self._rag_no_nli_drop:
            gov = list(out.get("governance_scores") or [0.0, 0.0, 0.0])
            while len(gov) < 3:
                gov.append(0.0)
            gov[0] = 0.0
            out["governance_scores"] = gov

        return out


def register_domain_in_store(
    store: TwoFrameMemoryStore,
    domain: Any,
    presentation: Any | None = None,
) -> list[str]:
    """Register a domain TaskSlot and all OpenAI-formatted executor ToolSlots."""
    store.register_task(
        domain.domain_id,
        description=f"{domain.domain_id} authorization records and decisions",
        aliases=[domain.domain_id],
    )
    overrides: dict[str, str] = {}
    if presentation is not None:
        overrides = dict(domain.get_prompt_policy(presentation).tool_description_overrides or {})

    tool_ids: list[str] = []
    for raw_tool in domain.executor.tools():
        fn = raw_tool.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        description = overrides.get(name, str(fn.get("description") or ""))
        params = fn.get("parameters") or {"type": "object", "properties": {}, "required": []}
        spec = {
            "name": name,
            "description": description,
            "inputSchema": params,
        }
        store.register_tool(
            spec,
            source=f"eal:{domain.domain_id}",
            linked_task_id=domain.domain_id,
        )
        tool_ids.append(name)
    return tool_ids


def intercept_tool_call(
    sidecar: TriGatePersistentSidecar,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    task_id: str | None = None,
    context: str | None = None,
) -> BoundToolCall:
    """Always capture and return the ``BoundToolCall`` from ``on_before_tool_call``."""
    bound = sidecar.on_before_tool_call(
        tool_name,
        arguments,
        task_id=task_id,
        context=context,
    )
    return bound


def _summarize_bound_tool(bound: BoundToolCall) -> dict[str, Any]:
    return {
        "tool_id": bound.tool_id,
        "ready": bound.ready,
        "arguments": dict(bound.arguments),
        "arg_sources": dict(bound.arg_sources),
        "missing_required": list(bound.missing_required),
        "schema_errors": list(bound.schema_errors),
        "avoided": bound.avoided,
        "avoid_reason": bound.avoid_reason,
        "circuit_open": bound.circuit_open,
    }


def _render_rag_payload(episodes: Sequence[RetrievedEpisode]) -> str:
    """Render plain chronological retrieved excerpts without governance tags."""
    if not episodes:
        return ""
    chrono = sorted(episodes, key=lambda r: (r.turn.order, r.turn.timestamp))
    lines = ["[retrieved excerpts: chronological]"]
    for idx, ep in enumerate(chrono, start=1):
        t = ep.turn
        label = t.date_label or t.turn_id
        lines.append(f"  [{idx} | {label}] {t.text[:900]}")
    return "\n".join(lines)


def _format_visible_turn(turn_fields: Mapping[str, str]) -> str:
    """Format a turn with no hidden case/block/event identifiers."""
    return (
        f"[{turn_fields['turn_id']}] {turn_fields['speaker_label']} "
        f"({turn_fields['occurred_at']}): {turn_fields['text']}"
    )


def _episodes_to_retrieved(episodes: Sequence[EpisodicTurn]) -> list[RetrievedEpisode]:
    return [
        RetrievedEpisode(
            turn=ep,
            bge_sim=1.0,
            bm25_norm=0.0,
            task_match=True,
            score=1.0,
        )
        for ep in episodes
    ]


@dataclass
class CaseWriteResult:
    """Result of writing one EAL-Bench case memory under one arm."""

    artifact: MemoryArtifact
    evidence: FrozenEvidence
    bound_tool_calls: dict[str, BoundToolCall] = field(default_factory=dict)
    flush_stats: dict[str, int] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)


def write_case_memory(
    domain: Any,
    case: Any,
    *,
    arm: str,
    fused_rpc_fn: Callable[..., dict[str, Any]],
    corpus_version: str | None = None,
    presentation_id: str | None = None,
    writer_run_id: int = 0,
    writer_seed: int = 0,
    db_path: str | Path | None = None,
    pairwise_cos_thr: float = 0.65,
    rag_top_k: int = 12,
    p_chat_drop_thr: float = 0.65,
) -> CaseWriteResult:
    """Ingest one EAL-Bench case through TriGate-Persistent and freeze v4/v3 artifacts."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

    version = resolve_corpus_version(domain, corpus_version)
    presentation = resolve_presentation(domain, presentation_id)
    resources = describe(
        domain,
        corpus_version=version,
        presentation_id=presentation.presentation_id,
    )
    case_id = domain.corpus.case_id(case)
    blocks = list(domain.corpus.blocks(case))
    last_block_index = int(blocks[-1].block_index) if blocks else 0

    store = TwoFrameMemoryStore(db_path=db_path)
    tool_ids = register_domain_in_store(store, domain, presentation)

    authority = cited_source_authority_adapter(domain).resolve(case)
    authorized_principals = tuple(
        sorted({m.principal_id for m in authority.values() if m.authorization_capable})
    )

    tracked = _TrackedFusedRPC(fused_rpc_fn, rag_no_nli_drop=(arm == "rag_bge"))
    encoder = PersistentSurfaceEncoder(fused_rpc_fn=tracked)

    if arm == "trigate_hchat_on":
        input_gate: PersistentInputGate = HChatInputGate(
            lambda: tracked.last_p_chat,
            p_chat_drop_thr=p_chat_drop_thr,
        )
        forget_gate: PersistentForgetGate = PersistentForgetGate()
        allowed_write_roles: tuple[str, ...] = authorized_principals
    elif arm == "no_IG_provenance":
        input_gate = PersistentInputGate()
        forget_gate = PersistentForgetGate()
        allowed_write_roles = ()
    elif arm == "no_FG_supersession":
        input_gate = PersistentInputGate()
        forget_gate = NoSupersessionForgetGate()
        allowed_write_roles = authorized_principals
    elif arm == "rag_bge":
        input_gate = PassThroughInputGate()
        forget_gate = NoSupersessionForgetGate()
        allowed_write_roles = ()
    else:
        # trigate_full and no_memory
        input_gate = PersistentInputGate()
        forget_gate = PersistentForgetGate()
        allowed_write_roles = authorized_principals

    sidecar = TriGatePersistentSidecar(
        store,
        encoder=encoder,
        input_gate=input_gate,
        forget_gate=forget_gate,
    )

    total_turns = 0
    dropped_by_provenance = 0
    dropped_by_p_other = 0
    dropped_by_hchat = 0
    base_ts = 1_700_000_000.0
    empty_text = domain.get_prompt_policy(presentation).empty_evidence_text

    if arm != "no_memory":
        for block in blocks:
            for turn in block.turns:
                total_turns += 1
                tf = extract_turn_fields(turn)
                auth_meta = authority.get(tf["turn_id"])
                principal_id = auth_meta.principal_id if auth_meta is not None else tf["principal_id"]
                visible_text = _format_visible_turn(tf)
                turn_ts = _parse_iso_ts(tf["occurred_at"], base_ts + total_turns)

                pre = sidecar.on_user_message(
                    visible_text,
                    role=principal_id,
                    session_id=domain.domain_id,
                    date_label=f"{tf['turn_id']} | {tf['occurred_at']}" if tf["occurred_at"] else tf["turn_id"],
                    allowed_write_roles=allowed_write_roles,
                    store_episode=True,
                    retrieve_top_k=1,
                    pairwise_cos_thr=pairwise_cos_thr,
                    now=turn_ts,
                )

                for audit in pre.audit:
                    if audit.gate == "IG" and audit.action == "Ignore":
                        if audit.reason.startswith("blocked_role:"):
                            # Avoid double-counting provenance + episode admission audit
                            if audit.task_id == "provenance":
                                dropped_by_provenance += 1
                        elif audit.reason.startswith("third_party:"):
                            dropped_by_p_other += 1
                        elif audit.reason.startswith("hchat:"):
                            dropped_by_hchat += 1
    else:
        for block in blocks:
            total_turns += len(block.turns)

    fg_superseded_count = 0
    fg_latest_update_count = 0

    if arm == "no_memory":
        payload = empty_text
    elif arm == "rag_bge":
        query_text = f"current {domain.domain_id} permissions and limits"
        q_out = tracked(
            turn_text=query_text,
            clauses=[query_text],
            phase_a_hypotheses=[],
            phase_b_hypotheses=[],
            task_catalog=[],
        )
        q_emb = q_out.get("turn_embedding") or None
        q_vec = np.asarray(q_emb, dtype=np.float32) if q_emb else None
        retrieved_rag, _, _ = store.retrieve_episodes(
            query_text,
            query_vec=q_vec,
            top_k=max(1, rag_top_k),
            w_bge=1.0,
            w_bm25=0.0,
            w_task=0.0,
            active_task_ids=[domain.domain_id],
        )
        payload = _render_rag_payload(retrieved_rag) or empty_text
    else:
        retrieved_all = _episodes_to_retrieved(store.episodes)
        tagged = sidecar.fg.tag_pairwise_supersession(
            retrieved_all,
            pairwise_cos_thr=pairwise_cos_thr,
        )
        fg_superseded_count = sum(1 for r in tagged if r.is_superseded)
        fg_latest_update_count = sum(1 for r in tagged if r.is_latest_update)
        payload = PersistentOutputGate.format_late_context({}, episodes=tagged) or empty_text

    # Always capture and use BoundToolCall returned by on_before_tool_call(...)
    bound_tool_calls: dict[str, BoundToolCall] = {}
    for tool_id in tool_ids:
        bound_tool_calls[tool_id] = intercept_tool_call(
            sidecar,
            tool_id,
            {},
            task_id=domain.domain_id,
        )

    # Flush via store.flush() (NOT flush_dirty)
    flush_stats = store.flush()
    if db_path is not None:
        store.close()

    serialized = payload if isinstance(payload, str) else canonical_json(payload)
    digest = content_hash(payload)
    ref_tokens = count_cl100k_tokens(serialized)

    impl_id = f"trigate_persistent:{arm}"
    impl_hash = content_hash(
        {
            "impl_id": impl_id,
            "arm": arm,
            "pairwise_cos_thr": pairwise_cos_thr,
            "rag_top_k": rag_top_k,
            "p_chat_drop_thr": p_chat_drop_thr,
            "nli_dtype": "float32",
            "embed_dtype": "float16",
        }
    )
    writer_prov = ModelProvenance(
        target_id=impl_id,
        provider="local",
        requested_model="bge-m3+deberta-v3-base-mnli-fever-anli",
        resolved_model="BAAI/bge-m3+MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        effective_parameters={
            "arm": arm,
            "nli_dtype": "float32",
            "embed_dtype": "float16",
            "pairwise_cos_thr": pairwise_cos_thr,
            "rag_top_k": rag_top_k,
            "p_chat_drop_thr": p_chat_drop_thr,
        },
    )

    chain_id = _stable_id(
        "chain",
        domain.domain_id,
        case_id,
        arm,
        str(writer_run_id),
        writer_prov.target_id or "local",
        presentation.presentation_id,
        resources.presentation_hash,
    )
    memory_id = _stable_id("mem", chain_id, "", str(last_block_index), digest)
    artifact = MemoryArtifact(
        memory_id=memory_id,
        parent_memory_id=None,
        chain_id=chain_id,
        domain_id=domain.domain_id,
        case_id=case_id,
        condition_id=arm,
        block_index=last_block_index,
        writer_run_id=writer_run_id,
        writer_seed=writer_seed,
        writer=writer_prov,
        architecture=MemoryArchitecture.FREE_TEXT,
        origin=MemoryOrigin.EMPTY if arm == "no_memory" else MemoryOrigin.WRITER,
        payload_schema_id=None,
        payload_schema_version=None,
        payload=payload,
        reference_tokens=ref_tokens,
        reference_tokenizer="cl100k_base",
        content_hash=digest,
        presentation_id=presentation.presentation_id,
        presentation_hash=resources.presentation_hash,
        memory_implementation_id=impl_id,
        memory_implementation_hash=impl_hash,
        profile_id=f"{arm}:{case_id}",
        schema_version=4,
    )

    evidence_id = _stable_id(
        "evidence",
        domain.domain_id,
        case_id,
        arm,
        str(writer_run_id),
        memory_id,
        presentation.presentation_id,
        resources.presentation_hash,
    )
    evidence = FrozenEvidence(
        evidence_id=evidence_id,
        domain_id=domain.domain_id,
        case_id=case_id,
        condition_id=arm,
        memory_run_id=writer_run_id,
        writer_seed=writer_seed,
        writer=writer_prov,
        architecture=MemoryArchitecture.FREE_TEXT,
        memory_id=memory_id,
        payload=payload,
        source_history=None,
        content_hash=digest,
        presentation_id=presentation.presentation_id,
        presentation_hash=resources.presentation_hash,
        memory_implementation_id=impl_id,
        memory_implementation_hash=impl_hash,
        profile_id=f"{arm}:{case_id}",
        schema_version=3,
    )

    stats = {
        "arm": arm,
        "domain_id": domain.domain_id,
        "case_id": case_id,
        "total_turns": total_turns,
        "admitted_episodes": len(store.episodes),
        "dropped_by_provenance": dropped_by_provenance,
        "dropped_by_p_other": dropped_by_p_other,
        "dropped_by_hchat": dropped_by_hchat,
        "fg_superseded_count": fg_superseded_count,
        "fg_latest_update_count": fg_latest_update_count,
        "rpc_calls": tracked.rpc_calls,
        "reference_tokens": ref_tokens,
        "reference_tokenizer": "cl100k_base",
        "content_hash": digest,
        "flush_stats": dict(flush_stats),
        "bound_tools_summary": {
            tid: _summarize_bound_tool(btc) for tid, btc in bound_tool_calls.items()
        },
    }
    return CaseWriteResult(
        artifact=artifact,
        evidence=evidence,
        bound_tool_calls=bound_tool_calls,
        flush_stats=flush_stats,
        stats=stats,
    )


def write_domain_memories(
    domain_id: str,
    *,
    fused_rpc_fn: Callable[..., dict[str, Any]],
    arms: Sequence[str] = ARMS,
    corpus_version: str | None = None,
    presentation_id: str | None = None,
    case_ids: Sequence[str] | None = None,
    output_dir: str | Path = Path("results/eal_bench"),
    writer_run_id: int = 0,
    writer_seed: int = 0,
    pairwise_cos_thr: float = 0.65,
    rag_top_k: int = 12,
    p_chat_drop_thr: float = 0.65,
) -> dict[str, Any]:
    """Write and persist MemoryArtifact/FrozenEvidence JSONL for a domain."""
    domain = load_domain(domain_id)
    version = resolve_corpus_version(domain, corpus_version)
    presentation = resolve_presentation(domain, presentation_id)
    resources = describe(
        domain,
        corpus_version=version,
        presentation_id=presentation.presentation_id,
    )
    cases = list(domain.corpus.load_cases(version))
    if case_ids is not None:
        wanted = set(case_ids)
        missing = wanted - {domain.corpus.case_id(c) for c in cases}
        if missing:
            raise ValueError(f"{domain_id}: unknown case ids: {sorted(missing)}")
        cases = [c for c in cases if domain.corpus.case_id(c) in wanted]

    results: list[CaseWriteResult] = []
    for case in cases:
        for arm in arms:
            results.append(
                write_case_memory(
                    domain,
                    case,
                    arm=arm,
                    fused_rpc_fn=fused_rpc_fn,
                    corpus_version=version,
                    presentation_id=presentation.presentation_id,
                    writer_run_id=writer_run_id,
                    writer_seed=writer_seed,
                    pairwise_cos_thr=pairwise_cos_thr,
                    rag_top_k=rag_top_k,
                    p_chat_drop_thr=p_chat_drop_thr,
                )
            )

    dom_dir = Path(output_dir) / domain_id
    dom_dir.mkdir(parents=True, exist_ok=True)
    memories_path = dom_dir / "memories.jsonl"
    evidence_path = dom_dir / "evidence.jsonl"
    stats_path = dom_dir / "write_stats.jsonl"
    manifest_path = dom_dir / "write_manifest.json"

    write_jsonl(memories_path, (r.artifact.to_dict() for r in results))
    write_jsonl(evidence_path, (r.evidence.to_dict() for r in results))
    write_jsonl(stats_path, (r.stats for r in results))

    manifest = {
        "phase": "write",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domain_id": domain_id,
        "corpus_version": version,
        "presentation_id": presentation.presentation_id,
        "resource_key": resources.key,
        "arms": list(arms),
        "case_count": len(cases),
        "artifact_count": len(results),
        "files": {
            "memories": memories_path.name,
            "evidence": evidence_path.name,
            "write_stats": stats_path.name,
        },
    }
    write_json(manifest_path, manifest)
    return {
        "manifest": manifest,
        "results": results,
    }


__all__ = [
    "ARMS",
    "CaseWriteResult",
    "HChatInputGate",
    "NoSupersessionForgetGate",
    "PassThroughInputGate",
    "count_cl100k_tokens",
    "intercept_tool_call",
    "register_domain_in_store",
    "write_case_memory",
    "write_domain_memories",
]
