"""4-Hook Live Agent Sidecar Middleware for TriGate-Persistent (v2 Unified Architecture).

Wraps any agent loop (`while tool_calls:`) cleanly with only 2 encoders (BGE-M3 + DeBERTa-v3,
zero GLiNER, zero write-path LLM tokens, zero read-time DeBERTa calls):
  - Hook 1 (`on_user_message`):   Runs ONCE per incoming message.
                                  Write path: role provenance + BGE-M3 + DeBERTa-v3 (3 tags) ->
                                  structured TaskSlot updates + write-governed EpisodicTurn store.
                                  Read path (pure CPU, 0 DeBERTa!): decoupled retrieval + surgical
                                  pairwise ForgetGate (`cos >= 0.65`) + ToolsFrame shortlisting +
                                  confidence-gated KV-cache-safe `<trigate_memory>`.
  - Hook 2 (`on_before_tool_call`): <1 ms pure CPU inside the tool loop (NO DeBERTa, NO LLM).
                                    Auto-binds missing defaults from TaskFrame + ToolsFrame,
                                    handles mid-loop tool pivots, checks circuit breaker & schema.
  - Hook 3 (`on_after_tool_call`):  <1 ms pure CPU inside the tool loop (NO DeBERTa, NO LLM).
                                    Deterministic telemetry capture: updates bandit tool_pointers
                                    (Delta -> AA), negative playbooks, and TTL volatile outputs.
  - Hook 4 (`on_turn_complete`):    Flush dirty L1 frames & episodes to L2 SQLite + TTL sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
import time
from typing import Any, Mapping, Sequence

import numpy as np

from trigate_persistent.encoder import PersistentSurfaceEncoder, TurnAnalysis
from trigate_persistent.gates import (
    GateAudit,
    PersistentForgetGate,
    PersistentInputGate,
    PersistentOutputGate,
)
from trigate_persistent.models import BoundToolCall, EpisodicTurn, RetrievedEpisode, ToolSlot, pack_fp16, unpack_fp16
from trigate_persistent.store import TwoFrameMemoryStore


@dataclass
class PreTurnResult:
    """Output of Hook 1 (`on_user_message`) handed to the Agent LLM loop."""

    analysis: TurnAnalysis
    resolved_tasks: dict[str, dict[str, Any]]
    hydrated_tool_candidates: dict[str, list[BoundToolCall]]
    late_context_block: str
    retrieved_episodes: list[RetrievedEpisode] = field(default_factory=list)
    shortlisted_tools: list[ToolSlot] = field(default_factory=list)
    top_bge_sim: float = 0.0
    low_confidence: bool = False
    episode_admitted: bool = False
    audit: list[GateAudit] = field(default_factory=list)
    hook1_ms: float = 0.0


class TriGatePersistentSidecar:
    """Deterministic 4-hook memory middleware sitting around [User <-> LLM <-> MCP Tools]."""

    def __init__(
        self,
        store: TwoFrameMemoryStore,
        encoder: PersistentSurfaceEncoder | None = None,
        *,
        input_gate: PersistentInputGate | None = None,
        forget_gate: PersistentForgetGate | None = None,
        output_gate: PersistentOutputGate | None = None,
        top_k_tools: int = 3,
    ):
        self.store = store
        self.encoder = encoder or PersistentSurfaceEncoder()
        self.ig = input_gate or PersistentInputGate()
        self.fg = forget_gate or PersistentForgetGate()
        self.og = output_gate or PersistentOutputGate()
        self.top_k_tools = int(top_k_tools)

        # Ephemeral per-turn runtime state shared between Hook 1 and Hooks 2/3
        self._active_turn_tasks: dict[str, dict[str, Any]] = {}
        self._active_turn_contexts: dict[str, str] = {}
        self._active_turn_overrides: dict[str, dict[str, Any]] = {}
        self._turn_seq: int = 0

    def _match_provider_to_tool_id(self, task_id: str, provider_name: str) -> str | None:
        """Deterministically resolve a mentioned provider (e.g. 'Southwest') to a registered ToolSlot."""
        p_low = provider_name.strip().lower().replace(" ", "_")
        p_first = p_low.split("_")[0]
        # Prefer tools linked to this task
        candidates = list(self.store.tools_frame.slots.values())
        candidates.sort(key=lambda ts: (0 if ts.linked_task_id == task_id else 1, ts.tool_id))
        for ts in candidates:
            hay = f"{ts.tool_id} {ts.description}".lower()
            if p_low in hay or (len(p_first) >= 4 and p_first in hay):
                return ts.tool_id
        return None

    # ------------------------------------------------------------------
    # HOOK 1: Pre-Turn (Write-Once Governance + Pure-CPU Read Path, 0 Read-Time NLI)
    # ------------------------------------------------------------------
    def on_user_message(
        self,
        user_message: str,
        *,
        role: str = "user",
        session_id: str = "",
        date_label: str = "",
        turn_embedding: Sequence[float] | np.ndarray | None = None,
        allowed_write_roles: Sequence[str] = ("user",),
        store_episode: bool = True,
        retrieve_top_k: int = 10,
        shortlist_top_k: int = 16,
        pairwise_cos_thr: float = 0.65,
        abstention_sim_thr: float = 0.58,
        now: float | None = None,
    ) -> PreTurnResult:
        t0 = perf_counter()
        t_now = time.time() if now is None else now
        self._turn_seq += 1
        audit: list[GateAudit] = []

        # 1. Surface query breakdown (single 2-encoder T4 RPC or deterministic offline fallback)
        analysis = self.encoder.analyze_turn(user_message, self.store.task_frame.slots)
        emb_fp16 = (
            pack_fp16(list(turn_embedding) if turn_embedding is not None and not isinstance(turn_embedding, np.ndarray) else turn_embedding)
            if turn_embedding is not None
            else analysis.turn_embedding_fp16
        )
        q_vec = unpack_fp16(emb_fp16)

        # 2. Structural role provenance guard (`role-policy-v1`) on ALL writes
        role_low = (role or "user").strip().lower()
        write_authorized = (not allowed_write_roles) or (role_low in {r.lower() for r in allowed_write_roles})

        # 3. Pure-CPU read over PRIOR episodes (before ingesting current turn) -> 0 DeBERTa on read!
        retrieved_raw, routed_tasks, top_bge_sim = self.store.retrieve_episodes(
            user_message,
            query_vec=q_vec,
            top_k=retrieve_top_k,
        )
        retrieved_tagged = self.fg.tag_pairwise_supersession(
            retrieved_raw,
            pairwise_cos_thr=pairwise_cos_thr,
        )
        low_conf = bool(retrieved_raw) and (q_vec is not None) and (top_bge_sim < abstention_sim_thr)

        # 4. Write path (authorized roles ONLY): structured TaskSlot updates + write-governed EpisodicTurn
        episode_admitted = False
        if write_authorized:
            for tid, providers in analysis.negative_providers.items():
                ctx = analysis.active_contexts.get(tid, "default")
                for prov in providers:
                    matched_tool = self._match_provider_to_tool_id(tid, prov)
                    if matched_tool:
                        self.store.mark_tool_avoid(tid, matched_tool, context=ctx, reason="user_negative_rule", now=t_now)
                        audit.append(GateAudit("FG", tid, matched_tool, "AvoidTool", reason=f"provider={prov}"))

            for fact in analysis.facts:
                ig_dec = self.ig.decide(fact, self.store)
                audit.append(ig_dec)
                if ig_dec.action == "Ignore":
                    continue
                if ig_dec.action == "OverrideOnly":
                    if fact.task_id:
                        fg_dec = self.fg.handle_override(fact, self.store, now=t_now)
                        audit.append(fg_dec)
                    continue
                if fact.target_global:
                    audit.append(self.fg.reconcile_global(fact, self.store, now=t_now))
                else:
                    audit.append(self.fg.reconcile_task_fact(fact, self.store, now=t_now))

            if store_episode:
                primary_tid = (
                    analysis.active_task_ids[0]
                    if analysis.active_task_ids
                    else (routed_tasks[0] if routed_tasks else "general")
                )
                ep = EpisodicTurn(
                    turn_id=f"{session_id or 'live'}::t{self._turn_seq}",
                    text=user_message,
                    role=role_low,
                    task_id=primary_tid,
                    session_id=session_id,
                    timestamp=t_now,
                    date_label=date_label,
                    order=self._turn_seq,
                    embedding_fp16=emb_fp16,
                    p_other=analysis.p_other,
                    p_upd=analysis.p_upd,
                    p_pref=analysis.p_pref,
                )
                ep_audit = self.ig.admit_episode(ep, allowed_roles=allowed_write_roles)
                audit.append(ep_audit)
                if ep_audit.action == "Insert":
                    episode_admitted, _ = self.store.add_episode(ep, allowed_roles=allowed_write_roles)
        else:
            audit.append(GateAudit("IG", "provenance", role_low, "Ignore", reason=f"blocked_role:{role_low}"))

        # 5. Unified ToolsFrame soft-partitioned shortlisting (pure CPU)
        active_for_tools = list(analysis.active_task_ids) or list(routed_tasks)
        primary_ctx = (
            analysis.active_contexts.get(active_for_tools[0], "default")
            if active_for_tools
            else "default"
        )
        shortlisted = self.store.shortlist_tools(
            user_message,
            query_vec=q_vec,
            active_task_ids=active_for_tools,
            top_k=shortlist_top_k,
            context=primary_ctx,
            now=t_now,
        )

        # 6. Read-only OutputGate resolution + KV-cache-safe late context block
        resolved, late_block, og_audits = self.og.resolve_and_render(
            self.store,
            analysis.active_task_ids,
            analysis.active_contexts,
            analysis.turn_overrides,
            episodes=retrieved_tagged,
            top_bge_sim=top_bge_sim if (retrieved_raw and q_vec is not None) else None,
            abstention_sim_thr=abstention_sim_thr,
            reference_timestamp=t_now,
            top_k_tools=self.top_k_tools,
            now=t_now,
        )
        audit.extend(og_audits)

        # 7. Pre-hydrate ranked candidate tools for each active task (0 LLM tokens)
        hydrated_candidates: dict[str, list[BoundToolCall]] = {}
        for tid, res in resolved.items():
            bound_list: list[BoundToolCall] = []
            for rt in res.get("ranked_tools", []):
                bound_list.append(self.store.bind_tool_args(rt["tool_id"], res, now=t_now))
            hydrated_candidates[tid] = bound_list

        # Cache ephemeral active-turn state for Hooks 2 & 3
        self._active_turn_tasks = resolved
        self._active_turn_contexts = dict(analysis.active_contexts)
        self._active_turn_overrides = {k: dict(v) for k, v in analysis.turn_overrides.items()}

        return PreTurnResult(
            analysis=analysis,
            resolved_tasks=resolved,
            hydrated_tool_candidates=hydrated_candidates,
            late_context_block=late_block,
            retrieved_episodes=retrieved_tagged,
            shortlisted_tools=shortlisted,
            top_bge_sim=top_bge_sim,
            low_confidence=low_conf,
            episode_admitted=episode_admitted,
            audit=audit,
            hook1_ms=(perf_counter() - t0) * 1000.0,
        )

    # ------------------------------------------------------------------
    # HOOK 2: Pre-Tool Interceptor (<1 ms CPU, NO DeBERTa, NO LLM)
    # ------------------------------------------------------------------
    def on_before_tool_call(
        self,
        tool_id: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        context: str | None = None,
        now: float | None = None,
    ) -> BoundToolCall:
        """Intercept a tool call mid-loop, hydrate missing bound defaults, and validate schema."""
        t_now = time.time() if now is None else now
        tool_slot = self.store.get_tool(tool_id)
        eff_task_id = task_id or (tool_slot.linked_task_id if tool_slot else None)

        resolved_task: dict[str, Any] | None = None
        if eff_task_id:
            if eff_task_id in self._active_turn_tasks and context is None:
                resolved_task = self._active_turn_tasks[eff_task_id]
            else:
                # Mid-loop tool pivot! Auto-resolve from L1 RAM in <0.5 ms without re-running DeBERTa.
                eff_ctx = context or self._active_turn_contexts.get(eff_task_id, "default")
                ov = self._active_turn_overrides.get(eff_task_id)
                resolved_task = self.store.resolve_task(
                    eff_task_id,
                    context=eff_ctx,
                    turn_overrides=ov,
                    top_k_tools=self.top_k_tools,
                    now=t_now,
                )
                self._active_turn_tasks[eff_task_id] = resolved_task

        return self.store.bind_tool_args(
            tool_id,
            resolved_task=resolved_task,
            explicit_args=arguments,
            now=t_now,
        )

    # ------------------------------------------------------------------
    # HOOK 3: Post-Tool Observer (<1 ms CPU, NO DeBERTa, NO LLM)
    # ------------------------------------------------------------------
    def on_after_tool_call(
        self,
        tool_id: str,
        arguments: Mapping[str, Any],
        *,
        success: bool = True,
        result_non_empty: bool = True,
        latency_ms: float = 0.0,
        task_id: str | None = None,
        context: str | None = None,
        user_selected: bool = False,
        learn_defaults_for: Sequence[str] = (),
        volatile_outputs: Mapping[str, tuple[Any, float]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record structured tool execution telemetry & update ranked playbooks deterministically."""
        tool_slot = self.store.get_tool(tool_id)
        eff_task_id = task_id or (tool_slot.linked_task_id if tool_slot else None)
        eff_ctx = context or (self._active_turn_contexts.get(eff_task_id, "default") if eff_task_id else "default")

        return self.store.observe_tool_call(
            tool_id,
            arguments,
            success=success,
            result_non_empty=result_non_empty,
            latency_ms=latency_ms,
            task_id=eff_task_id,
            context=eff_ctx,
            user_selected=user_selected,
            learn_defaults_for=learn_defaults_for,
            volatile_outputs=volatile_outputs,
            now=now,
        )

    # ------------------------------------------------------------------
    # HOOK 4: Post-Turn Flush (Async / non-blocking; ignores LLM prose)
    # ------------------------------------------------------------------
    def on_turn_complete(self, *, now: float | None = None) -> dict[str, Any]:
        """Flush dirty L1 slots to L2 SQLite, sweep expired TTLs, and clear ephemeral turn state."""
        evicted = self.store.evict_expired(now=now)
        flushed = self.store.flush()
        self._active_turn_tasks.clear()
        self._active_turn_contexts.clear()
        self._active_turn_overrides.clear()
        return {
            "evicted_expired": evicted,
            "flushed": flushed,
            "cache": self.store.cache.snapshot_summary(),
        }

    # ------------------------------------------------------------------
    # Optional FastMCP Guarded Execution Helper (plugs into phase3/fastmcp_server.py)
    # ------------------------------------------------------------------
    async def execute_mcp_tool(
        self,
        mcp_client: Any,
        tool_id: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        context: str | None = None,
        user_selected: bool = False,
        learn_defaults_for: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Run Hook 2 (bind/validate) -> FastMCP call -> Hook 3 (observe/rank) in one helper."""
        bound = self.on_before_tool_call(tool_id, arguments, task_id=task_id, context=context)
        if not bound.ready:
            return {
                "executed": False,
                "tool_id": tool_id,
                "bound": bound,
                "error": "tool_not_ready",
            }
        t0 = perf_counter()
        result = await mcp_client.call_tool(tool_id, bound.arguments)
        lat_ms = (perf_counter() - t0) * 1000.0
        is_err = bool(result.get("isError", False)) if isinstance(result, Mapping) else False
        non_empty = bool(result) and not is_err
        obs = self.on_after_tool_call(
            tool_id,
            bound.arguments,
            success=not is_err,
            result_non_empty=non_empty,
            latency_ms=lat_ms,
            task_id=task_id,
            context=context,
            user_selected=user_selected,
            learn_defaults_for=learn_defaults_for,
        )
        return {
            "executed": True,
            "tool_id": tool_id,
            "arguments": bound.arguments,
            "result": result,
            "latency_ms": lat_ms,
            "telemetry": obs,
        }
