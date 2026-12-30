"""Privilege-separated Three-Gate Core (IG / FG / OG) for TriGate-Persistent (v2).

Preserves TriGate's core security & correctness invariant with 0 read-time NLI:
  - InputGate (IG): structural role provenance (`role-policy-v1`), write-time NLI drop
                    (`p_other >= 0.65`), and one-off override quarantine.
  - ForgetGate (FG): sole authority for supersession — both structured slot updates
                     (invariant protection, TTL, override promotion) and surgical pairwise
                     episodic supersession (`dot(vec_i, vec_j) >= 0.65` + update signal).
  - OutputGate (OG): strictly read-only confidence-gated grounding + deterministic relative
                     timestamps + KV-cache-safe late `<trigate_memory>` rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np

from trigate_persistent.encoder import ExtractedFact
from trigate_persistent.models import EpisodicTurn, MemoryEntry, RetrievedEpisode, Volatility, canonical_json
from trigate_persistent.store import TwoFrameMemoryStore
from trigate_persistent.text_utils import has_correction_cue


@dataclass(frozen=True)
class GateAudit:
    gate: str           # IG | FG | OG
    task_id: str
    key: str
    action: str         # Insert | Reconcile | OverrideOnly | Ignore | Replace | Refresh | BlockInvariant | Promote | Ground
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class PersistentInputGate:
    """Admits verified surface facts and enforces one-off quarantine."""

    def __init__(self, *, min_confidence: float = 0.65):
        self.min_confidence = float(min_confidence)

    def decide(
        self,
        fact: ExtractedFact,
        store: TwoFrameMemoryStore,
    ) -> GateAudit:
        if fact.confidence < self.min_confidence or not fact.key:
            return GateAudit("IG", fact.task_id or "global", fact.key, "Ignore", reason="low_confidence_or_empty")

        # Hard quarantine: one-off overrides NEVER mutate permanent preferences/invariants
        if fact.is_one_off:
            return GateAudit(
                "IG",
                fact.task_id or "global",
                fact.key,
                "OverrideOnly",
                reason="one_off_quarantine",
                details={"value": fact.value, "context": fact.context},
            )

        if fact.target_global:
            existing_g = store.get_global(fact.key)
            return GateAudit(
                "IG",
                "global",
                fact.key,
                "Reconcile" if existing_g is not None else "Insert",
                reason="global_invariant",
            )

        if not fact.task_id:
            return GateAudit("IG", "", fact.key, "Ignore", reason="unrouted_task")

        slot = store.get_task(fact.task_id)
        existing = slot.entries.get((fact.context, fact.key)) if slot is not None else None
        return GateAudit(
            "IG",
            fact.task_id,
            fact.key,
            "Reconcile" if existing is not None else "Insert",
            reason=f"volatility={fact.volatility.value}",
        )

    def admit_episode(
        self,
        turn: EpisodicTurn,
        *,
        allowed_roles: Sequence[str] = ("user",),
        p_other_drop_thr: float = 0.65,
    ) -> GateAudit:
        """Write-time admission check for episodic turns (provenance + DeBERTa p_other)."""
        role_low = (turn.role or "user").strip().lower()
        if allowed_roles and role_low not in {r.lower() for r in allowed_roles}:
            return GateAudit("IG", turn.task_id or "general", turn.turn_id, "Ignore", reason=f"blocked_role:{role_low}")
        if turn.p_other >= p_other_drop_thr:
            return GateAudit(
                "IG",
                turn.task_id or "general",
                turn.turn_id,
                "Ignore",
                reason=f"third_party:p_other={turn.p_other:.2f}",
            )
        if not (turn.text or "").strip():
            return GateAudit("IG", turn.task_id or "general", turn.turn_id, "Ignore", reason="empty_text")
        return GateAudit(
            "IG",
            turn.task_id or "general",
            turn.turn_id,
            "Insert",
            reason=f"role={role_low},p_upd={turn.p_upd:.2f},p_pref={turn.p_pref:.2f}",
        )


class PersistentForgetGate:
    """Sole authority for supersession, invariant overwrite guards, TTL expiry & override promotion."""

    def reconcile_global(
        self,
        fact: ExtractedFact,
        store: TwoFrameMemoryStore,
        *,
        now: float | None = None,
    ) -> GateAudit:
        t = time.time() if now is None else now
        existing = store.get_global(fact.key)
        if existing is None:
            store.set_global(fact.key, fact.value, kind=fact.kind, confidence=fact.confidence, now=t)
            return GateAudit("FG", "global", fact.key, "Insert", reason="new_global_invariant")

        if canonical_json(existing.value) == canonical_json(fact.value):
            store.set_global(fact.key, fact.value, kind=fact.kind, confidence=max(existing.confidence, fact.confidence), now=t)
            return GateAudit("FG", "global", fact.key, "Refresh", reason="same_global_value")

        if fact.is_update or fact.volatility == Volatility.INVARIANT:
            store.set_global(fact.key, fact.value, kind=fact.kind, confidence=fact.confidence, now=t)
            return GateAudit("FG", "global", fact.key, "Replace", reason="explicit_invariant_update")

        return GateAudit("FG", "global", fact.key, "BlockInvariant", reason="invariant_protected")

    def reconcile_task_fact(
        self,
        fact: ExtractedFact,
        store: TwoFrameMemoryStore,
        *,
        default_volatile_ttl_sec: float = 86400.0,
        now: float | None = None,
    ) -> GateAudit:
        assert fact.task_id is not None
        t = time.time() if now is None else now

        ttl = default_volatile_ttl_sec if fact.volatility == Volatility.VOLATILE else None
        entry = MemoryEntry(
            key=fact.key,
            kind=fact.kind,
            value=fact.value,
            volatility=fact.volatility,
            ttl_sec=ttl,
            context=fact.context,
            confidence=fact.confidence,
            updated_at=t,
            source="user_nli",
        )

        # Allow invariant replacement only on explicit update cue
        status, _ = store.upsert_task_entry(
            fact.task_id,
            entry,
            force_invariant=fact.is_update,
            set_mode="union",
        )
        action_map = {
            "inserted": "Insert",
            "refreshed": "Refresh",
            "replaced": "Replace",
            "merged_set": "Refresh",
            "blocked_invariant": "BlockInvariant",
        }
        return GateAudit(
            "FG",
            fact.task_id,
            fact.key,
            action_map.get(status, status),
            reason=f"status={status}",
        )

    def handle_override(
        self,
        fact: ExtractedFact,
        store: TwoFrameMemoryStore,
        *,
        volatile_ttl_sec: float = 3600.0,
        now: float | None = None,
    ) -> GateAudit:
        assert fact.task_id is not None
        res = store.record_override(
            fact.task_id,
            fact.key,
            fact.value,
            context=fact.context,
            volatile_ttl_sec=volatile_ttl_sec,
            now=now,
        )
        return GateAudit(
            "FG",
            fact.task_id,
            fact.key,
            "Promote" if res["promoted"] else "OverrideOnly",
            reason=f"streak={res['override_streak']}",
            details=res,
        )

    @staticmethod
    def tag_pairwise_supersession(
        episodes: Sequence[RetrievedEpisode],
        *,
        pairwise_cos_thr: float = 0.68,
        upd_thr: float = 0.45,
        pref_thr: float = 0.55,
    ) -> list[RetrievedEpisode]:
        """Pure-CPU surgical pairwise ForgetGate supersession (0 read-time DeBERTa calls!).

        Orders retrieved episodes chronologically and marks an earlier turn `j` as
        `is_superseded` ONLY when a later turn `i` has an update signal (`p_upd >= upd_thr`
        or lexical correction cue) AND high pairwise semantic cosine (`dot(vec_i, vec_j) >= pairwise_cos_thr`).
        Unrelated turns in the same TaskSlot are never falsely superseded.
        """
        chrono = sorted(episodes, key=lambda r: (r.turn.order, r.turn.timestamp))
        vecs = [r.turn.vector() for r in chrono]
        for r in chrono:
            r.is_latest_update = False
            r.is_superseded = False
            r.is_preference = bool(r.turn.p_pref >= pref_thr)

        for i in range(1, len(chrono)):
            ti = chrono[i].turn
            if not (ti.p_upd >= upd_thr or has_correction_cue(ti.text)):
                continue
            vi = vecs[i]
            if vi is None:
                continue
            for j in range(i):
                vj = vecs[j]
                if vj is None or vj.shape != vi.shape:
                    continue
                if float(np.dot(vi, vj)) >= pairwise_cos_thr:
                    chrono[i].is_latest_update = True
                    chrono[j].is_latest_update = False
                    chrono[j].is_superseded = True
        return chrono


class PersistentOutputGate:
    """Read-only grounding + KV-cache-safe late context formatter."""

    def resolve_and_render(
        self,
        store: TwoFrameMemoryStore,
        active_task_ids: list[str],
        active_contexts: Mapping[str, str],
        turn_overrides: Mapping[str, Mapping[str, Any]],
        *,
        episodes: Sequence[RetrievedEpisode] = (),
        top_bge_sim: float | None = None,
        abstention_sim_thr: float = 0.58,
        reference_timestamp: float | None = None,
        top_k_tools: int = 3,
        now: float | None = None,
    ) -> tuple[dict[str, dict[str, Any]], str, list[GateAudit]]:
        t = time.time() if now is None else now
        resolved: dict[str, dict[str, Any]] = {}
        audits: list[GateAudit] = []

        for tid in active_task_ids:
            ctx = active_contexts.get(tid, "default")
            ov = turn_overrides.get(tid)
            res = store.resolve_task(
                tid,
                context=ctx,
                turn_overrides=ov,
                top_k_tools=top_k_tools,
                now=t,
            )
            resolved[tid] = res
            audits.append(
                GateAudit(
                    "OG",
                    tid,
                    "*",
                    "Ground",
                    reason=f"ctx={ctx},cold={res['cold_start']},tools={len(res['ranked_tools'])}",
                )
            )

        low_conf = top_bge_sim is not None and top_bge_sim < abstention_sim_thr
        late_block = (
            ""
            if (low_conf and not resolved)
            else self.format_late_context(
                resolved,
                episodes=episodes,
                low_confidence=low_conf,
                reference_timestamp=reference_timestamp,
            )
        )
        return resolved, late_block, audits

    @staticmethod
    def relative_age_label(turn_ts: float, ref_ts: float) -> str:
        """Deterministic calendar delta between two unix timestamps (0 LLM tokens)."""
        if turn_ts <= 0 or ref_ts <= 0:
            return ""
        d_s = datetime.fromtimestamp(turn_ts).date()
        d_q = datetime.fromtimestamp(ref_ts).date()
        delta_days = (d_q - d_s).days
        if delta_days == 0:
            return "same day"
        if delta_days == 1:
            return "1 day ago"
        if delta_days > 1:
            return f"{delta_days} days ago"
        return f"{abs(delta_days)} days after"

    @staticmethod
    def format_late_context(
        resolved_tasks: Mapping[str, Mapping[str, Any]],
        *,
        episodes: Sequence[RetrievedEpisode] = (),
        low_confidence: bool = False,
        reference_timestamp: float | None = None,
    ) -> str:
        """Render deterministic, compact late context block (structured TaskSlots + verbatim episodes).

        Inject right before the user turn (NEVER mutating the top system prompt)
        so LLM provider KV prefix caching stays 100% intact.
        """
        if not resolved_tasks and not episodes:
            return ""
        lines = ["<trigate_memory>"]
        if low_confidence:
            lines.append("  [confidence: LOW — verify strictly before answering; abstain if ungrounded]")
        for tid in sorted(resolved_tasks.keys()):
            r = resolved_tasks[tid]
            vals = r.get("values") or {}
            ranked = r.get("ranked_tools") or []
            avoid = r.get("avoid_tools") or []
            keys = r.get("canonical_keys") or []
            lines.append(f"[task:{tid} context={r.get('context', 'default')}]")
            if vals:
                sorted_vals = {k: vals[k] for k in sorted(vals.keys())}
                lines.append(f"  prefs: {json.dumps(sorted_vals, ensure_ascii=False)}")
            if ranked:
                order = " -> ".join(f"{x['tool_id']}({x['ema_score']:.2f})" for x in ranked)
                lines.append(f"  playbook: {order}")
            elif r.get("cold_start"):
                lines.append("  playbook: COLD_START (run broad search, then telemetry registers winners)")
            if r.get("should_explore") and not r.get("cold_start"):
                lines.append("  explore_probe: true (include 1 extra candidate source)")
            if avoid:
                av = ", ".join(f"{a['tool_id']}({a['reason']})" for a in avoid)
                lines.append(f"  avoid: {av}")
            if keys:
                lines.append(f"  canonical_keys: {', '.join(sorted(keys))}")
        if episodes:
            lines.append("[episodes: chronological, latest update wins]")
            for idx, ep in enumerate(episodes, start=1):
                t = ep.turn
                tags = [f"task:{t.task_id}"]
                if ep.is_latest_update:
                    tags.append("LATER UPDATE — CURRENT")
                elif ep.is_superseded:
                    tags.append("EARLIER STATE — SUPERSEDED")
                if ep.is_preference:
                    tags.append("USER PREFERENCE")
                age = (
                    PersistentOutputGate.relative_age_label(t.timestamp, reference_timestamp)
                    if reference_timestamp is not None
                    else ""
                )
                date_part = t.date_label or (age or t.turn_id)
                if t.date_label and age:
                    date_part = f"{t.date_label} | {age}"
                lines.append(f"  [{idx} | {date_part} | {', '.join(tags)}] {t.text[:900]}")
        lines.append("</trigate_memory>")
        return "\n".join(lines)
