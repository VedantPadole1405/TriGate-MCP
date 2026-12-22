"""Core data models for TriGate-Persistent (v2) Unified 2-Frame (Task + Tools) architecture.

Memory has exactly two 0th-level frames:
  1. TaskFrame  -- contains TaskSlots (1 slot = 1 task, e.g. 'flight_booking', 'stocks')
                   holding structured MemoryEntry slots, UCB1 ToolPointers, and
                   write-time-governed EpisodicTurns (fp16 vectors + DeBERTa tags).
  2. ToolsFrame -- contains ToolSlots (1 slot = 1 MCP or internal tool, e.g. 'mcp.delta_flights')
                   holding Draft 2020-12 schemas, fp16 descriptors, bindings, and ToolTelemetry.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import json
import math
import time
from typing import Any, Mapping

import numpy as np


class SlotKind(str, Enum):
    """Five Redis-style universal value primitives covering arbitrary tasks deterministically."""

    SCALAR = "scalar"           # Single value: seat="window", origin="PHX"
    SET = "set"                 # Unordered unique collection: watchlist=["NVDA", "AAPL"]
    RANKED_LIST = "ranked_list" # Ordered / scored items: [{"id": "delta", "score": 0.91}]
    RULE = "rule"               # Structured predicate: {"field": "row", "op": "in", "value": "mid_econ"}
    REF = "ref"                 # Cross-frame pointer: "@global.home_airport"


class Volatility(str, Enum):
    """Explicit persistence lifecycle tier enforced by IG / FG."""

    INVARIANT = "invariant"     # Permanent identity/home default (TTL=inf, explicit overwrite only)
    PREFERENCE = "preference"   # Standing user preference / rule (long-lived, override-protected)
    VOLATILE = "volatile"       # Ephemeral live state (TTL-bound, e.g. active_trip, live quote)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def pack_fp16(vec: list[float] | np.ndarray | None) -> bytes | None:
    """Serialize an L2-normalized embedding to float16 bytes (2 B/dim, matching TriGate v3)."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float16).tobytes()


def unpack_fp16(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


@dataclass
class MemoryEntry:
    """Universal fixed metadata envelope for any key inside a TaskSlot or ToolSlot."""

    key: str
    kind: SlotKind
    value: Any
    volatility: Volatility = Volatility.PREFERENCE
    ttl_sec: float | None = None
    context: str = "default"
    confidence: float = 0.90
    hits: int = 1
    override_streak: int = 0
    last_override_value: Any = None
    updated_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    source: str = "user_nli"  # user_nli | tool_telemetry | explicit_op | promoted | global

    def __post_init__(self) -> None:
        if isinstance(self.kind, str):
            self.kind = SlotKind(self.kind)
        if isinstance(self.volatility, str):
            self.volatility = Volatility(self.volatility)
        if not self.key:
            raise ValueError("MemoryEntry.key must be non-empty")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(f"Invalid confidence: {self.confidence}")
        # Validate JSON compatibility up front
        canonical_json(self.value)
        if self.volatility == Volatility.INVARIANT:
            self.ttl_sec = None
            self.expires_at = None
        elif self.ttl_sec is not None and self.expires_at is None:
            self.expires_at = self.updated_at + float(self.ttl_sec)
        if self.kind == SlotKind.SET:
            if not isinstance(self.value, list):
                self.value = [self.value]
            # Deduplicate preserving order
            dedup: list[Any] = []
            seen: set[str] = set()
            for item in self.value:
                sig = canonical_json(item)
                if sig not in seen:
                    seen.add(sig)
                    dedup.append(item)
            self.value = dedup

    def is_expired(self, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        t = time.time() if now is None else now
        return t >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "value": deepcopy(self.value),
            "volatility": self.volatility.value,
            "ttl_sec": self.ttl_sec,
            "context": self.context,
            "confidence": self.confidence,
            "hits": self.hits,
            "override_streak": self.override_streak,
            "last_override_value": deepcopy(self.last_override_value),
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryEntry":
        return cls(
            key=str(data["key"]),
            kind=SlotKind(data["kind"]),
            value=deepcopy(data["value"]),
            volatility=Volatility(data.get("volatility", Volatility.PREFERENCE.value)),
            ttl_sec=data.get("ttl_sec"),
            context=str(data.get("context", "default")),
            confidence=float(data.get("confidence", 0.90)),
            hits=int(data.get("hits", 1)),
            override_streak=int(data.get("override_streak", 0)),
            last_override_value=deepcopy(data.get("last_override_value")),
            updated_at=float(data.get("updated_at", time.time())),
            expires_at=data.get("expires_at"),
            source=str(data.get("source", "user_nli")),
        )


@dataclass
class ToolPointer:
    """Bandit-scored link from a TaskSlot to a ToolSlot (procedural playbook entry)."""

    tool_id: str
    context: str = "default"
    score: float = 0.50          # Decayed EMA quality score in [0, 1]
    wins: float = 0.0
    trials: int = 0
    failures: int = 0
    ema_latency_ms: float = 0.0
    last_used_at: float = field(default_factory=time.time)
    avoid: bool = False
    avoid_reason: str = ""

    def ucb_rank_score(
        self,
        total_context_trials: int,
        now: float | None = None,
        *,
        explore_c: float = 0.35,
        half_life_days: float = 30.0,
    ) -> float:
        """Deterministic UCB1 + exponential time decay score (0 LLM tokens)."""
        if self.avoid:
            return -1.0
        t = time.time() if now is None else now
        age_days = max(0.0, (t - self.last_used_at) / 86400.0)
        decay = 0.5 ** (age_days / max(1.0, half_life_days))
        # Decay pulls stale scores gently toward neutral prior 0.5
        effective_mean = 0.5 + (self.score - 0.5) * decay
        if self.trials <= 0:
            return effective_mean + explore_c
        bonus = explore_c * math.sqrt(math.log(max(2, total_context_trials + 1)) / self.trials)
        # Mild latency tie-breaker (prefers sub-second tools when quality is equal)
        lat_penalty = min(0.08, (self.ema_latency_ms / 10000.0)) if self.ema_latency_ms > 0 else 0.0
        return effective_mean + bonus - lat_penalty

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "context": self.context,
            "score": self.score,
            "wins": self.wins,
            "trials": self.trials,
            "failures": self.failures,
            "ema_latency_ms": self.ema_latency_ms,
            "last_used_at": self.last_used_at,
            "avoid": self.avoid,
            "avoid_reason": self.avoid_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolPointer":
        return cls(
            tool_id=str(data["tool_id"]),
            context=str(data.get("context", "default")),
            score=float(data.get("score", 0.50)),
            wins=float(data.get("wins", 0.0)),
            trials=int(data.get("trials", 0)),
            failures=int(data.get("failures", 0)),
            ema_latency_ms=float(data.get("ema_latency_ms", 0.0)),
            last_used_at=float(data.get("last_used_at", time.time())),
            avoid=bool(data.get("avoid", False)),
            avoid_reason=str(data.get("avoid_reason", "")),
        )


@dataclass
class TaskSlot:
    """Single Task inside the 0th-level TaskFrame (e.g. 'flight_booking', 'stocks')."""

    task_id: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    # Keyed by (context, key) -> MemoryEntry (holds invariants, preferences, rules, refs, volatile)
    entries: dict[tuple[str, str], MemoryEntry] = field(default_factory=dict)
    # Keyed by context -> {tool_id -> ToolPointer}
    tool_pointers: dict[str, dict[str, ToolPointer]] = field(default_factory=dict)
    # Canonical slot labels passed dynamically to GLiNER when this task is active
    slot_schema_hints: list[str] = field(default_factory=list)
    centroid_fp16: bytes | None = None
    run_count: int = 0
    updated_at: float = field(default_factory=time.time)

    def canonical_keys(self) -> list[str]:
        keys: list[str] = list(self.slot_schema_hints)
        for (_, k) in self.entries:
            if k not in keys:
                keys.append(k)
        return keys

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "aliases": list(self.aliases),
            "entries": [e.to_dict() for e in self.entries.values()],
            "tool_pointers": {
                ctx: {tid: ptr.to_dict() for tid, ptr in ptrs.items()}
                for ctx, ptrs in self.tool_pointers.items()
            },
            "slot_schema_hints": list(self.slot_schema_hints),
            "centroid_fp16_hex": self.centroid_fp16.hex() if self.centroid_fp16 else None,
            "run_count": self.run_count,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskSlot":
        entries: dict[tuple[str, str], MemoryEntry] = {}
        for raw_e in data.get("entries", []):
            e = MemoryEntry.from_dict(raw_e)
            entries[(e.context, e.key)] = e
        tool_pointers: dict[str, dict[str, ToolPointer]] = {}
        for ctx, ptrs in (data.get("tool_pointers") or {}).items():
            tool_pointers[str(ctx)] = {
                str(tid): ToolPointer.from_dict(p) for tid, p in ptrs.items()
            }
        hex_blob = data.get("centroid_fp16_hex")
        return cls(
            task_id=str(data["task_id"]),
            description=str(data.get("description", "")),
            aliases=list(data.get("aliases", [])),
            entries=entries,
            tool_pointers=tool_pointers,
            slot_schema_hints=list(data.get("slot_schema_hints", [])),
            centroid_fp16=bytes.fromhex(hex_blob) if hex_blob else None,
            run_count=int(data.get("run_count", 0)),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class ToolTelemetry:
    """Deterministic execution health & performance telemetry for a ToolSlot."""

    calls: int = 0
    successes: int = 0
    empty_results: int = 0
    errors: int = 0
    consecutive_errors: int = 0
    ema_latency_ms: float = 0.0
    circuit_open_until: float = 0.0
    last_called_at: float = 0.0

    def is_circuit_open(self, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        return self.circuit_open_until > t

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "successes": self.successes,
            "empty_results": self.empty_results,
            "errors": self.errors,
            "consecutive_errors": self.consecutive_errors,
            "ema_latency_ms": self.ema_latency_ms,
            "circuit_open_until": self.circuit_open_until,
            "last_called_at": self.last_called_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolTelemetry":
        return cls(
            calls=int(data.get("calls", 0)),
            successes=int(data.get("successes", 0)),
            empty_results=int(data.get("empty_results", 0)),
            errors=int(data.get("errors", 0)),
            consecutive_errors=int(data.get("consecutive_errors", 0)),
            ema_latency_ms=float(data.get("ema_latency_ms", 0.0)),
            circuit_open_until=float(data.get("circuit_open_until", 0.0)),
            last_called_at=float(data.get("last_called_at", 0.0)),
        )


@dataclass
class ToolSlot:
    """Single Tool inside the 0th-level ToolsFrame (MCP tool or internal tool)."""

    tool_id: str
    source: str = "mcp"  # e.g. "mcp:travel-server" | "internal"
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}, "required": []})
    # Maps tool parameter name -> canonical Task slot key (or "@global.<key>")
    arg_bindings: dict[str, str] = field(default_factory=dict)
    # Learned or configured default arguments for this specific tool
    arg_defaults: dict[str, MemoryEntry] = field(default_factory=dict)
    # Optional default TaskSlot association for mid-loop tool pivots
    linked_task_id: str | None = None
    read_only: bool = False
    description_fp16: bytes | None = None
    telemetry: ToolTelemetry = field(default_factory=ToolTelemetry)
    updated_at: float = field(default_factory=time.time)

    @property
    def properties(self) -> dict[str, Any]:
        props = self.input_schema.get("properties")
        return props if isinstance(props, dict) else {}

    @property
    def required_args(self) -> list[str]:
        req = self.input_schema.get("required")
        return [str(x) for x in req] if isinstance(req, list) else []

    def descriptor_text(self) -> str:
        """Canonical searchable text combining tool name, description, and schema params."""
        param_parts = " ".join(
            f"{pk} {(pv.get('description') or '') if isinstance(pv, Mapping) else ''}"
            for pk, pv in self.properties.items()
        )
        return f"{self.tool_id.replace('_', ' ')} {self.description} {param_parts}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "source": self.source,
            "description": self.description,
            "input_schema": deepcopy(self.input_schema),
            "arg_bindings": dict(self.arg_bindings),
            "arg_defaults": {k: v.to_dict() for k, v in self.arg_defaults.items()},
            "linked_task_id": self.linked_task_id,
            "read_only": self.read_only,
            "description_fp16_hex": self.description_fp16.hex() if self.description_fp16 else None,
            "telemetry": self.telemetry.to_dict(),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolSlot":
        hex_blob = data.get("description_fp16_hex")
        return cls(
            tool_id=str(data["tool_id"]),
            source=str(data.get("source", "mcp")),
            description=str(data.get("description", "")),
            input_schema=deepcopy(dict(data.get("input_schema") or {"type": "object", "properties": {}, "required": []})),
            arg_bindings=dict(data.get("arg_bindings") or {}),
            arg_defaults={
                str(k): MemoryEntry.from_dict(v)
                for k, v in (data.get("arg_defaults") or {}).items()
            },
            linked_task_id=data.get("linked_task_id"),
            read_only=bool(data.get("read_only", False)),
            description_fp16=bytes.fromhex(hex_blob) if hex_blob else None,
            telemetry=ToolTelemetry.from_dict(data.get("telemetry") or {}),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class TaskFrame:
    """0th-level Task Frame: registry of TaskSlots (1 slot = 1 task)."""

    slots: dict[str, TaskSlot] = field(default_factory=dict)

    def get(self, task_id: str) -> TaskSlot | None:
        return self.slots.get(task_id)

    def put(self, slot: TaskSlot) -> None:
        self.slots[slot.task_id] = slot

    def ids(self) -> list[str]:
        return sorted(self.slots.keys())


@dataclass
class ToolsFrame:
    """0th-level Tools Frame: registry of ToolSlots (1 slot = 1 MCP/internal tool)."""

    slots: dict[str, ToolSlot] = field(default_factory=dict)

    def get(self, tool_id: str) -> ToolSlot | None:
        return self.slots.get(tool_id)

    def put(self, slot: ToolSlot) -> None:
        self.slots[slot.tool_id] = slot

    def ids(self) -> list[str]:
        return sorted(self.slots.keys())


@dataclass
class BoundToolCall:
    """Deterministic output of ToolSlot argument hydration + MCP JSON Schema diff."""

    tool_id: str
    arguments: dict[str, Any]
    arg_sources: dict[str, str]   # param -> "explicit" | "task_override" | "task_volatile" | "task_pref" | "global_ref" | "tool_default" | "schema_default"
    missing_required: list[str]
    schema_errors: list[str]
    circuit_open: bool = False
    avoided: bool = False
    avoid_reason: str = ""

    @property
    def ready(self) -> bool:
        return (
            not self.missing_required
            and not self.schema_errors
            and not self.circuit_open
            and not self.avoided
        )


@dataclass
class EpisodicTurn:
    """Write-time-governed episodic memory turn stored inside TaskFrame (v2 unified store).

    DeBERTa-v3 governance scores (`p_other`, `p_upd`, `p_pref`) and the `fp16` BGE-M3
    embedding are computed ONCE on write so the query/read path executes on pure CPU
    with zero DeBERTa calls.
    """

    turn_id: str
    text: str
    role: str = "user"  # Structural provenance: user | assistant | tool
    task_id: str = "general"
    session_id: str = ""
    timestamp: float = field(default_factory=time.time)
    date_label: str = ""
    order: int = 0
    embedding_fp16: bytes | None = None
    p_other: float = 0.0
    p_upd: float = 0.0
    p_pref: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def vector(self) -> np.ndarray | None:
        return unpack_fp16(self.embedding_fp16)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "text": self.text,
            "role": self.role,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "date_label": self.date_label,
            "order": self.order,
            "embedding_fp16_hex": self.embedding_fp16.hex() if self.embedding_fp16 else None,
            "p_other": self.p_other,
            "p_upd": self.p_upd,
            "p_pref": self.p_pref,
            "metadata": deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodicTurn":
        hex_blob = data.get("embedding_fp16_hex")
        return cls(
            turn_id=str(data["turn_id"]),
            text=str(data["text"]),
            role=str(data.get("role", "user")),
            task_id=str(data.get("task_id", "general")),
            session_id=str(data.get("session_id", "")),
            timestamp=float(data.get("timestamp", 0.0)),
            date_label=str(data.get("date_label", "")),
            order=int(data.get("order", 0)),
            embedding_fp16=bytes.fromhex(hex_blob) if hex_blob else None,
            p_other=float(data.get("p_other", 0.0)),
            p_upd=float(data.get("p_upd", 0.0)),
            p_pref=float(data.get("p_pref", 0.0)),
            metadata=deepcopy(dict(data.get("metadata") or {})),
        )


@dataclass
class RetrievedEpisode:
    """Single retrieved episodic turn annotated by pure-CPU ForgetGate (0 read-time NLI)."""

    turn: EpisodicTurn
    bge_sim: float = 0.0
    bm25_norm: float = 0.0
    task_match: bool = False
    score: float = 0.0
    is_latest_update: bool = False
    is_superseded: bool = False
    is_preference: bool = False
