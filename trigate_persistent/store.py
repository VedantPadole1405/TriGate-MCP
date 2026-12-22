"""TwoFrameMemoryStore: Unified v2 Deterministic 2-Frame (Task + Tools) Store + L1 Cache + L2 SQLite.

Implements all deterministic operations on the two 0th-level frames:
  - TaskFrame (slots: 1 slot per task):
      register_task, get_task, upsert_task_entry, record_override, resolve_task,
      score_tool_pointer, mark_tool_avoid, evict_expired,
      add_episode, retrieve_episodes (pure-CPU decoupled retrieval, 0 read-time NLI!)
  - ToolsFrame (slots: 1 slot per MCP/internal tool):
      register_tool, get_tool, shortlist_tools (Stage-0 soft-partitioned),
      bind_tool_args (Draft 2020-12), observe_tool_call (telemetry + circuit breaker)
  - Global invariants (@global.<key>):
      set_global, get_global, resolve_ref
  - L1/L2 lifecycle:
      flush() writes dirty L1 slots & episodic turns to L2 SQLite cleanly in Hook 4.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator, FormatChecker
import numpy as np
from rank_bm25 import BM25Okapi

from trigate_persistent.schema_utils import coerce_to_schema, normalize_mem2act_tool_spec
from trigate_persistent.cache import L1MemoryCache
from trigate_persistent.models import (
    BoundToolCall,
    EpisodicTurn,
    MemoryEntry,
    RetrievedEpisode,
    SlotKind,
    TaskFrame,
    TaskSlot,
    ToolPointer,
    ToolsFrame,
    ToolSlot,
    Volatility,
    canonical_json,
    pack_fp16,
    unpack_fp16,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _norm_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.strip().lower()).strip("_")


def context_fallback_chain(context: str) -> list[str]:
    """Build hierarchical specificity chain: 'route:PHX->IDH' -> ['route:PHX->IDH', 'route', 'default']."""
    ctx = (context or "default").strip()
    if not ctx or ctx == "default":
        return ["default"]
    chain = [ctx]
    if ":" in ctx:
        prefix = ctx.split(":", 1)[0].strip()
        if prefix and prefix not in chain:
            chain.append(prefix)
    if "default" not in chain:
        chain.append("default")
    return chain


class TwoFrameMemoryStore:
    """Deterministic 2-Frame Memory Store backed by L1 RAM cache + optional L2 SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        task_cache_capacity: int = 32,
        tool_cache_capacity: int = 64,
        override_promote_threshold: int = 3,
        explore_every_n_runs: int = 10,
        circuit_error_threshold: int = 3,
        circuit_cooldown_sec: float = 300.0,
    ):
        self.db_path = Path(db_path) if db_path is not None else None
        self.override_promote_threshold = max(2, int(override_promote_threshold))
        self.explore_every_n_runs = max(2, int(explore_every_n_runs))
        self.circuit_error_threshold = max(1, int(circuit_error_threshold))
        self.circuit_cooldown_sec = float(circuit_cooldown_sec)

        # Two 0th-level frames + pinned globals + L1 hot cache + write-governed episodes
        self.task_frame = TaskFrame()
        self.tools_frame = ToolsFrame()
        self.cache = L1MemoryCache(
            task_capacity=task_cache_capacity,
            tool_capacity=tool_cache_capacity,
        )
        self.episodes: list[EpisodicTurn] = []
        self._episode_by_id: dict[str, int] = {}
        self._dirty_episodes: set[str] = set()
        self._ep_bm25: BM25Okapi | None = None
        self._ep_bm25_dirty: bool = True
        self._tool_bm25: BM25Okapi | None = None
        self._tool_bm25_ids: list[str] = []
        self._tool_bm25_dirty: bool = True

        self._conn: sqlite3.Connection | None = None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._init_schema()
            self._load_all_from_l2()

    # ------------------------------------------------------------------
    # L2 SQLite persistence
    # ------------------------------------------------------------------
    def _init_schema(self) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS global_invariants (
                    key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_slots (
                    task_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_slots (
                    tool_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_turns (
                    turn_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    turn_order INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def _load_all_from_l2(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        for (_, payload_json) in cur.execute("SELECT key, payload_json FROM global_invariants"):
            entry = MemoryEntry.from_dict(json.loads(payload_json))
            self.cache.put_global(entry, dirty=False)
        for (_, payload_json) in cur.execute("SELECT task_id, payload_json FROM task_slots"):
            slot = TaskSlot.from_dict(json.loads(payload_json))
            self.task_frame.put(slot)
        for (_, payload_json) in cur.execute("SELECT tool_id, payload_json FROM tool_slots"):
            slot = ToolSlot.from_dict(json.loads(payload_json))
            self.tools_frame.put(slot)
        for (_, payload_json) in cur.execute(
            "SELECT turn_id, payload_json FROM episodic_turns ORDER BY turn_order ASC, updated_at ASC"
        ):
            ep = EpisodicTurn.from_dict(json.loads(payload_json))
            self._episode_by_id[ep.turn_id] = len(self.episodes)
            self.episodes.append(ep)
        self._ep_bm25_dirty = True
        self._tool_bm25_dirty = True

    def flush(self) -> dict[str, int]:
        """Persist dirty L1 entries and episodic turns to L2 SQLite (Hook 4)."""
        dg, dt, dtool = self.cache.clear_dirty()
        dep = set(self._dirty_episodes)
        self._dirty_episodes.clear()
        if self._conn is None:
            return {"globals": len(dg), "tasks": len(dt), "tools": len(dtool), "episodes": len(dep)}
        with self._conn:
            for k in dg:
                entry = self.cache.get_global(k)
                if entry is not None:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO global_invariants (key, payload_json, updated_at) VALUES (?, ?, ?)",
                        (k, json.dumps(entry.to_dict(), ensure_ascii=False), entry.updated_at),
                    )
            for tid in dt:
                slot = self.task_frame.get(tid)
                if slot is not None:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO task_slots (task_id, payload_json, updated_at) VALUES (?, ?, ?)",
                        (tid, json.dumps(slot.to_dict(), ensure_ascii=False), slot.updated_at),
                    )
            for tool_id in dtool:
                slot = self.tools_frame.get(tool_id)
                if slot is not None:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO tool_slots (tool_id, payload_json, updated_at) VALUES (?, ?, ?)",
                        (tool_id, json.dumps(slot.to_dict(), ensure_ascii=False), slot.updated_at),
                    )
            for ep_id in dep:
                idx = self._episode_by_id.get(ep_id)
                if idx is not None:
                    ep = self.episodes[idx]
                    self._conn.execute(
                        "INSERT OR REPLACE INTO episodic_turns (turn_id, payload_json, turn_order, updated_at) VALUES (?, ?, ?, ?)",
                        (ep.turn_id, json.dumps(ep.to_dict(), ensure_ascii=False), ep.order, ep.timestamp),
                    )
        return {"globals": len(dg), "tasks": len(dt), "tools": len(dtool), "episodes": len(dep)}

    def close(self) -> None:
        self.flush()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Global Pinned Invariants (@global.<key>)
    # ------------------------------------------------------------------
    def set_global(
        self,
        key: str,
        value: Any,
        *,
        kind: SlotKind = SlotKind.SCALAR,
        source: str = "explicit_user",
        confidence: float = 0.98,
        now: float | None = None,
    ) -> MemoryEntry:
        t = time.time() if now is None else now
        entry = MemoryEntry(
            key=_norm_slug(key),
            kind=kind,
            value=value,
            volatility=Volatility.INVARIANT,
            ttl_sec=None,
            context="global",
            confidence=confidence,
            updated_at=t,
            source=source,
        )
        self.cache.put_global(entry, dirty=True)
        return entry

    def get_global(self, key: str) -> MemoryEntry | None:
        clean = key[len("@global.") :] if key.startswith("@global.") else key
        return self.cache.get_global(_norm_slug(clean))

    def resolve_ref(self, ref_value: Any) -> tuple[Any, bool]:
        """Dereference '@global.<key>' or '@task.<task_id>.<key>' deterministically."""
        if not isinstance(ref_value, str) or not ref_value.startswith("@"):
            return ref_value, False
        if ref_value.startswith("@global."):
            g = self.get_global(ref_value)
            return (deepcopy(g.value), True) if g is not None else (None, False)
        if ref_value.startswith("@task."):
            parts = ref_value[len("@task.") :].split(".", 1)
            if len(parts) == 2:
                tslot = self.get_task(parts[0])
                if tslot is not None:
                    entry = tslot.entries.get(("default", parts[1]))
                    if entry is not None and not entry.is_expired():
                        return deepcopy(entry.value), True
        return None, False

    # ------------------------------------------------------------------
    # Frame 0A: TaskFrame Operations (1 slot = 1 task)
    # ------------------------------------------------------------------
    def register_task(
        self,
        task_id: str,
        *,
        description: str = "",
        aliases: Sequence[str] = (),
        slot_schema_hints: Sequence[str] = (),
        centroid: list[float] | None = None,
    ) -> TaskSlot:
        tid = _norm_slug(task_id)
        existing = self.task_frame.get(tid)
        if existing is not None:
            if description:
                existing.description = description
            for a in aliases:
                if a not in existing.aliases:
                    existing.aliases.append(a)
            for h in slot_schema_hints:
                nh = _norm_slug(h)
                if nh not in existing.slot_schema_hints:
                    existing.slot_schema_hints.append(nh)
            if centroid is not None:
                existing.centroid_fp16 = pack_fp16(centroid)
            existing.updated_at = time.time()
            self.cache.put_task(existing, dirty=True)
            return existing

        slot = TaskSlot(
            task_id=tid,
            description=description,
            aliases=list(dict.fromkeys(aliases)),
            slot_schema_hints=[_norm_slug(h) for h in dict.fromkeys(slot_schema_hints)],
            centroid_fp16=pack_fp16(centroid),
        )
        self.task_frame.put(slot)
        self.cache.put_task(slot, dirty=True)
        return slot

    def get_task(self, task_id: str) -> TaskSlot | None:
        tid = _norm_slug(task_id)
        hot = self.cache.get_task(tid)
        if hot is not None:
            return hot
        cold = self.task_frame.get(tid)
        if cold is not None:
            self.cache.put_task(cold, dirty=False)
        return cold

    def upsert_task_entry(
        self,
        task_id: str,
        entry: MemoryEntry,
        *,
        force_invariant: bool = False,
        set_mode: str = "union",  # union | replace | remove
    ) -> tuple[str, MemoryEntry]:
        """Deterministic write into a TaskSlot with volatility guards & kind-aware merge."""
        slot = self.get_task(task_id)
        if slot is None:
            slot = self.register_task(task_id)

        entry.key = _norm_slug(entry.key)
        slot_key = (entry.context, entry.key)
        existing = slot.entries.get(slot_key)

        # Hard volatility guard: never silently overwrite an INVARIANT unless explicitly forced
        if (
            existing is not None
            and existing.volatility == Volatility.INVARIANT
            and not force_invariant
            and canonical_json(existing.value) != canonical_json(entry.value)
        ):
            return "blocked_invariant", existing

        if existing is None:
            slot.entries[slot_key] = entry
            if entry.key not in slot.slot_schema_hints:
                slot.slot_schema_hints.append(entry.key)
            slot.updated_at = entry.updated_at
            self.cache.put_task(slot, dirty=True)
            return "inserted", entry

        # Kind-aware deterministic merge
        if existing.kind == SlotKind.SET and entry.kind == SlotKind.SET:
            cur = list(existing.value)
            incoming = list(entry.value)
            if set_mode == "union":
                seen = {canonical_json(x) for x in cur}
                for item in incoming:
                    sig = canonical_json(item)
                    if sig not in seen:
                        cur.append(item)
                        seen.add(sig)
                existing.value = cur
            elif set_mode == "remove":
                rem = {canonical_json(x) for x in incoming}
                existing.value = [x for x in cur if canonical_json(x) not in rem]
            else:
                existing.value = incoming
            existing.hits += 1
            existing.updated_at = entry.updated_at
            existing.confidence = max(existing.confidence, entry.confidence)
            slot.updated_at = entry.updated_at
            self.cache.put_task(slot, dirty=True)
            return "merged_set", existing

        # Scalar / Rule / Ref / RankedList replacement
        if canonical_json(existing.value) == canonical_json(entry.value):
            existing.hits += 1
            existing.override_streak = 0
            existing.last_override_value = None
            existing.updated_at = entry.updated_at
            existing.expires_at = entry.expires_at
            existing.confidence = min(0.99, max(existing.confidence, entry.confidence) + 0.01)
            slot.updated_at = entry.updated_at
            self.cache.put_task(slot, dirty=True)
            return "refreshed", existing

        entry.hits = 1
        entry.override_streak = 0
        slot.entries[slot_key] = entry
        slot.updated_at = entry.updated_at
        self.cache.put_task(slot, dirty=True)
        return "replaced", entry

    def record_override(
        self,
        task_id: str,
        key: str,
        value: Any,
        *,
        context: str = "default",
        volatile_ttl_sec: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Handle a one-off override WITHOUT corrupting the permanent rule.

        Tracks `override_streak`: if the user overrides the same key to the exact same
        value `override_promote_threshold` times in a row, deterministically promotes
        it to the new permanent preference (zero LLM needed).
        """
        t = time.time() if now is None else now
        slot = self.get_task(task_id)
        if slot is None:
            slot = self.register_task(task_id)
        norm_key = _norm_slug(key)
        existing = slot.entries.get((context, norm_key)) or slot.entries.get(("default", norm_key))

        promoted = False
        streak = 1
        if existing is not None and existing.volatility == Volatility.PREFERENCE:
            if canonical_json(existing.value) != canonical_json(value):
                if existing.last_override_value is not None and canonical_json(existing.last_override_value) == canonical_json(value):
                    existing.override_streak += 1
                else:
                    existing.override_streak = 1
                    existing.last_override_value = deepcopy(value)
                streak = existing.override_streak
                if existing.override_streak >= self.override_promote_threshold:
                    existing.value = deepcopy(value)
                    existing.override_streak = 0
                    existing.last_override_value = None
                    existing.source = "promoted"
                    existing.updated_at = t
                    promoted = True
                slot.updated_at = t
                self.cache.put_task(slot, dirty=True)

        # Optionally also store as a short-lived volatile override for the active context
        if volatile_ttl_sec is not None and not promoted:
            vol_ctx = f"volatile:{context}"
            vol_entry = MemoryEntry(
                key=norm_key,
                kind=SlotKind.SCALAR,
                value=value,
                volatility=Volatility.VOLATILE,
                ttl_sec=volatile_ttl_sec,
                context=vol_ctx,
                confidence=0.90,
                updated_at=t,
                source="turn_override",
            )
            slot.entries[(vol_ctx, norm_key)] = vol_entry
            slot.updated_at = t
            self.cache.put_task(slot, dirty=True)

        return {
            "task_id": slot.task_id,
            "key": norm_key,
            "value": value,
            "promoted": promoted,
            "override_streak": streak,
        }

    def score_tool_pointer(
        self,
        task_id: str,
        tool_id: str,
        *,
        context: str = "default",
        success: bool = True,
        result_non_empty: bool = True,
        latency_ms: float = 0.0,
        user_selected: bool = False,
        explicit_avoid: bool = False,
        avoid_reason: str = "",
        now: float | None = None,
    ) -> ToolPointer:
        """Deterministically update ranked tool_pointer inside a TaskSlot (0 LLM calls)."""
        t = time.time() if now is None else now
        slot = self.get_task(task_id)
        if slot is None:
            slot = self.register_task(task_id)

        ctx_map = slot.tool_pointers.setdefault(context or "default", {})
        ptr = ctx_map.get(tool_id)
        if ptr is None:
            ptr = ToolPointer(tool_id=tool_id, context=context or "default", last_used_at=t)
            ctx_map[tool_id] = ptr

        ptr.trials += 1
        ptr.last_used_at = t
        if latency_ms > 0.0:
            ptr.ema_latency_ms = latency_ms if ptr.ema_latency_ms <= 0 else (0.3 * latency_ms + 0.7 * ptr.ema_latency_ms)

        if explicit_avoid:
            ptr.avoid = True
            ptr.avoid_reason = avoid_reason or "user_rejected"
            ptr.failures += 1
            ptr.score = max(0.0, ptr.score * 0.2)
        else:
            # Compute bounded reward in [0.0, 1.0]
            if not success:
                reward = 0.0
                ptr.failures += 1
            elif not result_non_empty:
                reward = 0.15
                ptr.failures += 1
                # Auto-avoid if repeatedly returning empty (e.g. Southwest has no route PHX->IDH)
                if ptr.failures >= 2 and ptr.wins == 0:
                    ptr.avoid = True
                    ptr.avoid_reason = avoid_reason or "repeated_empty_result"
            else:
                reward = 1.0 if user_selected else 0.80
                ptr.wins += 1.0
                ptr.avoid = False
                ptr.avoid_reason = ""
            # Decayed EMA update
            alpha = 0.35 if ptr.trials > 1 else 0.65
            ptr.score = (1.0 - alpha) * ptr.score + alpha * reward

        slot.updated_at = t
        self.cache.put_task(slot, dirty=True)
        return ptr

    def mark_tool_avoid(
        self,
        task_id: str,
        tool_id: str,
        *,
        context: str = "default",
        reason: str = "user_negative_rule",
        now: float | None = None,
    ) -> ToolPointer:
        return self.score_tool_pointer(
            task_id,
            tool_id,
            context=context,
            success=False,
            explicit_avoid=True,
            avoid_reason=reason,
            now=now,
        )

    def resolve_task(
        self,
        task_id: str,
        *,
        context: str = "default",
        turn_overrides: Mapping[str, Any] | None = None,
        top_k_tools: int = 3,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Deterministically resolve a TaskSlot with strict precedence:
        Turn Override > Volatile Live State > Context-Specific Rule > Default Preference > @global Ref.
        """
        t = time.time() if now is None else now
        slot = self.get_task(task_id)
        if slot is None:
            return {
                "task_id": _norm_slug(task_id),
                "found": False,
                "values": {},
                "sources": {},
                "rules": [],
                "ranked_tools": [],
                "avoid_tools": [],
                "cold_start": True,
                "should_explore": True,
                "canonical_keys": [],
            }

        slot.run_count += 1
        chain = context_fallback_chain(context)

        # Collect active entries layered from lowest to highest precedence
        values: dict[str, Any] = {}
        sources: dict[str, str] = {}
        rules: list[dict[str, Any]] = []

        # Layer 1 & 2: default -> specific context (invariant/preference)
        for ctx_name in reversed(chain):
            for (e_ctx, key), entry in slot.entries.items():
                if e_ctx != ctx_name or entry.is_expired(t):
                    continue
                if entry.kind == SlotKind.REF:
                    resolved_val, ok = self.resolve_ref(entry.value)
                    if ok:
                        values[key] = resolved_val
                        sources[key] = f"global_ref:{entry.value}"
                elif entry.kind == SlotKind.RULE:
                    rules.append({"key": key, "context": e_ctx, "rule": deepcopy(entry.value)})
                    values[key] = deepcopy(entry.value)
                    sources[key] = f"task_rule:{e_ctx}"
                else:
                    values[key] = deepcopy(entry.value)
                    sources[key] = f"task_{entry.volatility.value}:{e_ctx}"

        # Layer 3: volatile live state for this context (if not expired)
        for ctx_name in reversed(chain):
            vol_ctx = f"volatile:{ctx_name}"
            for (e_ctx, key), entry in slot.entries.items():
                if e_ctx != vol_ctx or entry.is_expired(t):
                    continue
                values[key] = deepcopy(entry.value)
                sources[key] = f"task_volatile:{ctx_name}"

        # Layer 4: explicit current-turn overrides (highest precedence)
        if turn_overrides:
            for raw_k, raw_v in turn_overrides.items():
                nk = _norm_slug(raw_k)
                values[nk] = deepcopy(raw_v)
                sources[nk] = "turn_override"

        # Hierarchical lookup for ranked tool_pointers (e.g. route:PHX->IDH -> route -> default)
        matched_ptr_ctx: str | None = None
        ptrs_dict: dict[str, ToolPointer] = {}
        for ctx_name in chain:
            candidate_map = slot.tool_pointers.get(ctx_name)
            if candidate_map:
                matched_ptr_ctx = ctx_name
                ptrs_dict = candidate_map
                break

        total_trials = sum(p.trials for p in ptrs_dict.values())
        avoid_tools: list[dict[str, str]] = []
        ranked: list[tuple[float, ToolPointer]] = []
        for ptr in ptrs_dict.values():
            if ptr.avoid:
                avoid_tools.append({"tool_id": ptr.tool_id, "reason": ptr.avoid_reason})
                continue
            # Also check ToolSlot circuit breaker in ToolsFrame
            tool_slot = self.get_tool(ptr.tool_id)
            if tool_slot is not None and tool_slot.telemetry.is_circuit_open(t):
                continue
            ranked.append((ptr.ucb_rank_score(total_trials, now=t), ptr))

        ranked.sort(key=lambda pair: (-pair[0], pair[1].tool_id))
        ranked_tools = [
            {
                "tool_id": ptr.tool_id,
                "rank_score": round(rscore, 4),
                "ema_score": round(ptr.score, 4),
                "trials": ptr.trials,
                "ema_latency_ms": round(ptr.ema_latency_ms, 1),
                "pointer_context": matched_ptr_ctx or "default",
            }
            for rscore, ptr in ranked[:top_k_tools]
        ]

        cold_start = len(ranked_tools) == 0
        should_explore = cold_start or (slot.run_count % self.explore_every_n_runs == 0)

        self.cache.put_task(slot, dirty=True)
        return {
            "task_id": slot.task_id,
            "found": True,
            "context": context,
            "values": values,
            "sources": sources,
            "rules": rules,
            "ranked_tools": ranked_tools,
            "avoid_tools": avoid_tools,
            "cold_start": cold_start,
            "should_explore": should_explore,
            "canonical_keys": slot.canonical_keys(),
        }

    def evict_expired(self, now: float | None = None) -> int:
        """Pure deterministic TTL sweep across all TaskSlots and ToolSlots."""
        t = time.time() if now is None else now
        removed = 0
        for slot in self.task_frame.slots.values():
            expired_keys = [k for k, e in slot.entries.items() if e.is_expired(t)]
            if expired_keys:
                for k in expired_keys:
                    del slot.entries[k]
                removed += len(expired_keys)
                slot.updated_at = t
                self.cache.put_task(slot, dirty=True)
        for tslot in self.tools_frame.slots.values():
            expired_args = [k for k, e in tslot.arg_defaults.items() if e.is_expired(t)]
            if expired_args:
                for k in expired_args:
                    del tslot.arg_defaults[k]
                removed += len(expired_args)
                tslot.updated_at = t
                self.cache.put_tool(tslot, dirty=True)
        return removed

    # ------------------------------------------------------------------
    # Frame 0B: ToolsFrame Operations (1 slot = 1 MCP / internal tool)
    # ------------------------------------------------------------------
    def register_tool(
        self,
        spec: Mapping[str, Any],
        *,
        source: str = "mcp",
        arg_bindings: Mapping[str, str] | None = None,
        linked_task_id: str | None = None,
        read_only: bool = False,
        initial_defaults: Mapping[str, Any] | None = None,
        embedding: Sequence[float] | np.ndarray | None = None,
    ) -> ToolSlot:
        """Register an MCP or internal tool, auto-importing its JSON Schema upfront."""
        if "inputSchema" in spec:
            tool_id = str(spec["name"]).strip()
            description = str(spec.get("description") or "").strip()
            schema = deepcopy(dict(spec["inputSchema"]))
        else:
            norm = normalize_mem2act_tool_spec(spec)
            tool_id = norm["name"]
            description = norm["description"]
            schema = norm["inputSchema"]

        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        schema.setdefault("required", [])
        Draft202012Validator.check_schema(schema)

        # Auto-derive identity arg_bindings from MCP inputSchema properties, then overlay explicit bindings
        bindings: dict[str, str] = {
            prop_name: _norm_slug(prop_name) for prop_name in schema.get("properties", {})
        }
        if arg_bindings:
            for param_name, target_key in arg_bindings.items():
                bindings[str(param_name)] = (
                    target_key if target_key.startswith("@") else _norm_slug(target_key)
                )

        emb_fp16 = pack_fp16(list(embedding) if embedding is not None and not isinstance(embedding, np.ndarray) else embedding)
        existing = self.tools_frame.get(tool_id)
        if existing is not None:
            existing.description = description or existing.description
            existing.input_schema = schema
            existing.arg_bindings.update(bindings)
            if linked_task_id is not None:
                existing.linked_task_id = _norm_slug(linked_task_id)
            if emb_fp16 is not None:
                existing.description_fp16 = emb_fp16
            existing.read_only = read_only or existing.read_only
            slot = existing
        else:
            slot = ToolSlot(
                tool_id=tool_id,
                source=source,
                description=description,
                input_schema=schema,
                arg_bindings=bindings,
                linked_task_id=_norm_slug(linked_task_id) if linked_task_id else None,
                read_only=read_only,
                description_fp16=emb_fp16,
            )
            self.tools_frame.put(slot)

        if initial_defaults:
            now_ts = time.time()
            for param_name, val in initial_defaults.items():
                slot.arg_defaults[param_name] = MemoryEntry(
                    key=_norm_slug(param_name),
                    kind=SlotKind.SCALAR,
                    value=val,
                    volatility=Volatility.PREFERENCE,
                    context="tool_default",
                    confidence=0.90,
                    updated_at=now_ts,
                    source="explicit_op",
                )

        # Seed linked TaskSlot canonical parameter hints from this tool's parameter bindings
        if slot.linked_task_id:
            tslot = self.get_task(slot.linked_task_id) or self.register_task(slot.linked_task_id)
            for canonical_key in slot.arg_bindings.values():
                if not canonical_key.startswith("@") and canonical_key not in tslot.slot_schema_hints:
                    tslot.slot_schema_hints.append(canonical_key)
            self.cache.put_task(tslot, dirty=True)

        slot.updated_at = time.time()
        self.cache.put_tool(slot, dirty=True)
        self._tool_bm25_dirty = True
        return slot

    def get_tool(self, tool_id: str) -> ToolSlot | None:
        hot = self.cache.get_tool(tool_id)
        if hot is not None:
            return hot
        cold = self.tools_frame.get(tool_id)
        if cold is not None:
            self.cache.put_tool(cold, dirty=False)
        return cold

    def bind_tool_args(
        self,
        tool_id: str,
        resolved_task: Mapping[str, Any] | None = None,
        explicit_args: Mapping[str, Any] | None = None,
        *,
        now: float | None = None,
    ) -> BoundToolCall:
        """Deterministically hydrate tool arguments from explicit > Task > Tool defaults > schema defaults.

        Validates against MCP JSON Schema Draft 2020-12 and returns exact `missing_required`.
        """
        t = time.time() if now is None else now
        slot = self.get_tool(tool_id)
        if slot is None:
            return BoundToolCall(
                tool_id=tool_id,
                arguments=dict(explicit_args or {}),
                arg_sources={k: "explicit" for k in (explicit_args or {})},
                missing_required=[],
                schema_errors=[f"unknown_tool:{tool_id}"],
            )

        # If caller didn't pass resolved_task (e.g. mid-loop tool pivot!), auto-resolve linked task from L1!
        if resolved_task is None and slot.linked_task_id:
            resolved_task = self.resolve_task(slot.linked_task_id, now=t)

        task_values = (resolved_task or {}).get("values") or {}
        task_sources = (resolved_task or {}).get("sources") or {}
        avoided_list = (resolved_task or {}).get("avoid_tools") or []
        avoid_hit = next((a for a in avoided_list if a.get("tool_id") == tool_id), None)

        explicit = dict(explicit_args or {})
        hydrated: dict[str, Any] = {}
        arg_sources: dict[str, str] = {}

        for param_name, prop_schema in slot.properties.items():
            if param_name in explicit and explicit[param_name] is not None:
                hydrated[param_name] = coerce_to_schema(explicit[param_name], prop_schema)
                arg_sources[param_name] = "explicit"
                continue

            bound_key = slot.arg_bindings.get(param_name, _norm_slug(param_name))
            if bound_key.startswith("@"):
                val, ok = self.resolve_ref(bound_key)
                if ok and val is not None:
                    hydrated[param_name] = coerce_to_schema(val, prop_schema)
                    arg_sources[param_name] = f"global_ref:{bound_key}"
                    continue
            elif bound_key in task_values and task_values[bound_key] is not None:
                hydrated[param_name] = coerce_to_schema(task_values[bound_key], prop_schema)
                arg_sources[param_name] = str(task_sources.get(bound_key, "task_pref"))
                continue

            # Fallback to learned/static tool default
            tdef = slot.arg_defaults.get(param_name)
            if tdef is not None and not tdef.is_expired(t) and tdef.value is not None:
                hydrated[param_name] = coerce_to_schema(tdef.value, prop_schema)
                arg_sources[param_name] = "tool_default"
                continue

            # Fallback to JSON Schema default
            if isinstance(prop_schema, Mapping) and "default" in prop_schema:
                hydrated[param_name] = deepcopy(prop_schema["default"])
                arg_sources[param_name] = "schema_default"

        # Preserve any extra explicit args if additionalProperties allowed
        for k, v in explicit.items():
            if k not in hydrated and v is not None:
                hydrated[k] = v
                arg_sources[k] = "explicit"

        missing_required = [r for r in slot.required_args if r not in hydrated or hydrated[r] is None]
        validator = Draft202012Validator(slot.input_schema, format_checker=FormatChecker())
        schema_errors = [
            f"{'.'.join(map(str, e.path)) or 'arguments'}: {e.message}"
            for e in validator.iter_errors(hydrated)
            if e.validator != "required"
        ]

        return BoundToolCall(
            tool_id=tool_id,
            arguments=hydrated,
            arg_sources=arg_sources,
            missing_required=missing_required,
            schema_errors=schema_errors,
            circuit_open=slot.telemetry.is_circuit_open(t),
            avoided=avoid_hit is not None,
            avoid_reason=str(avoid_hit.get("reason", "")) if avoid_hit else "",
        )

    def observe_tool_call(
        self,
        tool_id: str,
        arguments: Mapping[str, Any],
        *,
        success: bool = True,
        result_non_empty: bool = True,
        latency_ms: float = 0.0,
        task_id: str | None = None,
        context: str = "default",
        user_selected: bool = False,
        learn_defaults_for: Sequence[str] = (),
        volatile_outputs: Mapping[str, tuple[Any, float]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Hook 3 deterministic post-tool telemetry capture (0 LLM tokens).

        Updates ToolSlot health/circuit-breaker, optional tool arg defaults,
        linked TaskSlot ranked tool_pointers, and optional TTL-bound volatile state.
        """
        t = time.time() if now is None else now
        slot = self.get_tool(tool_id)
        if slot is None:
            slot = ToolSlot(tool_id=tool_id)
            self.tools_frame.put(slot)

        tel = slot.telemetry
        tel.calls += 1
        tel.last_called_at = t
        if latency_ms > 0.0:
            tel.ema_latency_ms = latency_ms if tel.ema_latency_ms <= 0 else (0.3 * latency_ms + 0.7 * tel.ema_latency_ms)

        if success:
            tel.successes += 1
            tel.consecutive_errors = 0
            if not result_non_empty:
                tel.empty_results += 1
            # Capture working tool defaults for explicitly requested stable params
            for pname in learn_defaults_for:
                if pname in arguments and arguments[pname] is not None:
                    slot.arg_defaults[pname] = MemoryEntry(
                        key=_norm_slug(pname),
                        kind=SlotKind.SCALAR,
                        value=deepcopy(arguments[pname]),
                        volatility=Volatility.PREFERENCE,
                        context="tool_default",
                        confidence=0.85,
                        updated_at=t,
                        source="tool_telemetry",
                    )
        else:
            tel.errors += 1
            tel.consecutive_errors += 1
            if tel.consecutive_errors >= self.circuit_error_threshold:
                tel.circuit_open_until = t + self.circuit_cooldown_sec

        slot.updated_at = t
        self.cache.put_tool(slot, dirty=True)

        # Update TaskSlot tool_pointer bandit score + optional volatile live outputs
        effective_task = task_id or slot.linked_task_id
        pointer_snapshot: dict[str, Any] | None = None
        if effective_task:
            ptr = self.score_tool_pointer(
                effective_task,
                tool_id,
                context=context,
                success=success,
                result_non_empty=result_non_empty,
                latency_ms=latency_ms,
                user_selected=user_selected,
                now=t,
            )
            pointer_snapshot = ptr.to_dict()
            if volatile_outputs and success:
                tslot = self.get_task(effective_task)
                if tslot is not None:
                    vol_ctx = f"volatile:{context}"
                    for vk, (vval, vttl) in volatile_outputs.items():
                        tslot.entries[(vol_ctx, _norm_slug(vk))] = MemoryEntry(
                            key=_norm_slug(vk),
                            kind=SlotKind.SCALAR,
                            value=deepcopy(vval),
                            volatility=Volatility.VOLATILE,
                            ttl_sec=float(vttl),
                            context=vol_ctx,
                            confidence=0.95,
                            updated_at=t,
                            source="tool_telemetry",
                        )
                    tslot.updated_at = t
                    self.cache.put_task(tslot, dirty=True)

        return {
            "tool_id": tool_id,
            "circuit_open": tel.is_circuit_open(t),
            "telemetry": tel.to_dict(),
            "pointer": pointer_snapshot,
        }

    # ------------------------------------------------------------------
    # Unified v2 Episodic Memory & Open-Registry Tool Shortlisting (0 Read-Time NLI)
    # ------------------------------------------------------------------
    def route_tasks_for_vector(
        self,
        query: str,
        *,
        query_vec: Sequence[float] | np.ndarray | None = None,
        top_k: int = 2,
    ) -> list[str]:
        """Deterministically route a text/embedding to top-K TaskSlots (pure CPU)."""
        if not self.task_frame.slots:
            return []
        q_arr: np.ndarray | None = None
        if query_vec is not None:
            q_arr = np.asarray(query_vec, dtype=np.float32)
            nrm = float(np.linalg.norm(q_arr))
            if nrm > 0.0:
                q_arr = q_arr / nrm

        scored: list[tuple[float, str]] = []
        q_tokens = set(_tok(query))
        for tid, slot in self.task_frame.slots.items():
            sim = 0.0
            if q_arr is not None and slot.centroid_fp16 is not None:
                cvec = unpack_fp16(slot.centroid_fp16)
                if cvec is not None and cvec.shape == q_arr.shape:
                    sim = float(np.dot(q_arr, cvec))
            else:
                hay = set(_tok(f"{tid} {slot.description} {' '.join(slot.aliases)}"))
                overlap = len(q_tokens & hay)
                sim = float(overlap) / max(1.0, float(len(q_tokens) or 1))
            scored.append((sim, tid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [tid for _, tid in scored[: max(1, top_k)]]

    def add_episode(
        self,
        turn: EpisodicTurn,
        *,
        allowed_roles: Sequence[str] = ("user",),
        p_other_drop_thr: float = 0.65,
    ) -> tuple[bool, str]:
        """Write-time episodic ingestion with structural role provenance & NLI drop (v2).

        DeBERTa-v3 governance scores (`p_other`, `p_upd`, `p_pref`) are attached ONCE on write.
        Unauthorized roles or strong third-party turns (`p_other >= 0.65`) are rejected immediately.
        """
        role_low = (turn.role or "user").strip().lower()
        if allowed_roles and role_low not in {r.lower() for r in allowed_roles}:
            return False, f"blocked_role:{role_low}"
        if turn.p_other >= p_other_drop_thr:
            return False, f"dropped_third_party:p_other={turn.p_other:.2f}"
        if not (turn.text or "").strip():
            return False, "empty_text"

        if (not turn.task_id or turn.task_id == "general") and self.task_frame.slots:
            routed = self.route_tasks_for_vector(turn.text, query_vec=turn.vector(), top_k=1)
            if routed:
                turn.task_id = routed[0]

        if turn.order == 0 and self.episodes:
            turn.order = max(ep.order for ep in self.episodes) + 1

        if turn.turn_id in self._episode_by_id:
            idx = self._episode_by_id[turn.turn_id]
            self.episodes[idx] = turn
        else:
            self._episode_by_id[turn.turn_id] = len(self.episodes)
            self.episodes.append(turn)
        self._dirty_episodes.add(turn.turn_id)
        self._ep_bm25_dirty = True
        return True, "admitted"

    def _ensure_ep_bm25(self) -> BM25Okapi | None:
        if not self.episodes:
            return None
        if self._ep_bm25_dirty or self._ep_bm25 is None:
            corpus = [_tok(ep.text) for ep in self.episodes]
            self._ep_bm25 = BM25Okapi(corpus) if any(corpus) else None
            self._ep_bm25_dirty = False
        return self._ep_bm25

    def retrieve_episodes(
        self,
        query: str,
        *,
        query_vec: Sequence[float] | np.ndarray | None = None,
        top_k: int = 10,
        w_bge: float = 0.85,
        w_bm25: float = 0.13,
        w_task: float = 0.02,
        top_k_tasks: int = 2,
        active_task_ids: Sequence[str] | None = None,
    ) -> tuple[list[RetrievedEpisode], list[str], float]:
        """Pure-CPU decoupled high-recall episodic retrieval (0 DeBERTa calls on read!)."""
        q_tasks = (
            list(active_task_ids)
            if active_task_ids is not None
            else self.route_tasks_for_vector(query, query_vec=query_vec, top_k=top_k_tasks)
        )
        if not self.episodes:
            return [], q_tasks, 0.0

        n = len(self.episodes)
        q_arr: np.ndarray | None = None
        if query_vec is not None:
            q_arr = np.asarray(query_vec, dtype=np.float32)
            nrm = float(np.linalg.norm(q_arr))
            if nrm > 0.0:
                q_arr = q_arr / nrm

        bge_sims = np.zeros(n, dtype=np.float32)
        has_dense = False
        if q_arr is not None:
            for i, ep in enumerate(self.episodes):
                ev = ep.vector()
                if ev is not None and ev.shape == q_arr.shape:
                    bge_sims[i] = float(np.dot(ev, q_arr))
                    has_dense = True

        bm25 = self._ensure_ep_bm25()
        q_tokens = _tok(query)
        if bm25 is not None and q_tokens:
            bm_raw = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
            bmax = float(bm_raw.max()) if bm_raw.size else 0.0
            bm_norm = (bm_raw / bmax) if bmax > 1e-6 else np.zeros(n, dtype=np.float32)
        else:
            bm_norm = np.zeros(n, dtype=np.float32)

        q_task_set = set(q_tasks)
        task_boost = np.asarray(
            [1.0 if ep.task_id in q_task_set else 0.0 for ep in self.episodes],
            dtype=np.float32,
        )

        if has_dense:
            scores = w_bge * bge_sims + w_bm25 * bm_norm + w_task * task_boost
        else:
            # Offline fallback when no dense query vector is provided
            scores = 0.90 * bm_norm + 0.10 * task_boost

        k = min(max(1, int(top_k)), n)
        top_idx = np.argsort(-scores)[:k]
        results = [
            RetrievedEpisode(
                turn=self.episodes[int(i)],
                bge_sim=float(bge_sims[int(i)]),
                bm25_norm=float(bm_norm[int(i)]),
                task_match=bool(task_boost[int(i)] > 0.5),
                score=float(scores[int(i)]),
            )
            for i in top_idx
        ]
        top_bge = float(max((r.bge_sim for r in results), default=0.0)) if has_dense else float(max((r.bm25_norm for r in results), default=0.0))
        return results, q_tasks, top_bge

    def shortlist_tools(
        self,
        query: str,
        *,
        query_vec: Sequence[float] | np.ndarray | None = None,
        active_task_ids: Sequence[str] = (),
        top_k: int = 16,
        in_domain_ratio: float = 0.75,
        w_bge: float = 0.72,
        w_bm25: float = 0.28,
        context: str = "default",
        now: float | None = None,
    ) -> list[ToolSlot]:
        """Unified Stage-0 soft-partitioned ToolsFrame shortlister (pure CPU).

        Combines dense/BM25 tool descriptor match with TaskSlot AVOID filtering,
        circuit-breaker health checks, and mild UCB1 ToolPointer playbook boosts.
        """
        if not self.tools_frame.slots:
            return []
        t_now = time.time() if now is None else now
        tool_ids = sorted(self.tools_frame.slots.keys())
        slots = [self.tools_frame.slots[tid] for tid in tool_ids]
        n = len(slots)

        if self._tool_bm25_dirty or self._tool_bm25 is None or self._tool_bm25_ids != tool_ids:
            corpus = [_tok(s.descriptor_text()) for s in slots]
            self._tool_bm25 = BM25Okapi(corpus) if any(corpus) else None
            self._tool_bm25_ids = list(tool_ids)
            self._tool_bm25_dirty = False

        q_arr: np.ndarray | None = None
        if query_vec is not None:
            q_arr = np.asarray(query_vec, dtype=np.float32)
            nrm = float(np.linalg.norm(q_arr))
            if nrm > 0.0:
                q_arr = q_arr / nrm

        dense = np.zeros(n, dtype=np.float32)
        has_dense = False
        if q_arr is not None:
            for i, s in enumerate(slots):
                sv = unpack_fp16(s.description_fp16)
                if sv is not None and sv.shape == q_arr.shape:
                    dense[i] = float(np.dot(sv, q_arr))
                    has_dense = True

        q_tokens = _tok(query)
        if self._tool_bm25 is not None and q_tokens:
            bm_raw = np.asarray(self._tool_bm25.get_scores(q_tokens), dtype=np.float32)
            bmax = float(bm_raw.max()) if bm_raw.size else 0.0
            bm_norm = (bm_raw / bmax) if bmax > 1e-6 else np.zeros(n, dtype=np.float32)
        else:
            bm_norm = np.zeros(n, dtype=np.float32)

        base_scores = (w_bge * dense + w_bm25 * bm_norm) if has_dense else bm_norm.copy()

        # Gather AVOID rules and UCB1 playbook bonuses from active TaskSlots
        avoided_ids: set[str] = set()
        playbook_bonus: dict[str, float] = {}
        active_set = set(active_task_ids)
        for tid in active_task_ids:
            tslot = self.get_task(tid)
            if tslot is None:
                continue
            for ctx in context_fallback_chain(context):
                ptrs = tslot.tool_pointers.get(ctx) or {}
                total_trials = sum(p.trials for p in ptrs.values())
                for tool_id, ptr in ptrs.items():
                    if ptr.avoid:
                        avoided_ids.add(tool_id)
                    elif ptr.trials > 0:
                        ucb = ptr.ucb_rank_score(total_trials, now=t_now)
                        playbook_bonus[tool_id] = max(playbook_bonus.get(tool_id, 0.0), 0.06 * max(0.0, ucb - 0.5))

        adj_scores = np.array(base_scores, dtype=np.float32)
        eligible: list[int] = []
        for i, s in enumerate(slots):
            if s.tool_id in avoided_ids or s.telemetry.is_circuit_open(t_now):
                adj_scores[i] = -1e6
                continue
            adj_scores[i] += float(playbook_bonus.get(s.tool_id, 0.0))
            eligible.append(i)

        if not eligible:
            eligible = list(range(n))

        k = min(max(1, int(top_k)), len(eligible))
        in_dom_quota = max(1, int(round(k * in_domain_ratio))) if active_set else 0
        in_dom = [i for i in eligible if slots[i].linked_task_id in active_set]
        in_dom.sort(key=lambda i: -float(adj_scores[i]))

        chosen: list[int] = in_dom[:in_dom_quota]
        chosen_set = set(chosen)
        for gi in sorted(eligible, key=lambda i: -float(adj_scores[i])):
            if gi not in chosen_set:
                chosen.append(gi)
                chosen_set.add(gi)
            if len(chosen) >= k:
                break
        return [slots[i] for i in chosen]
