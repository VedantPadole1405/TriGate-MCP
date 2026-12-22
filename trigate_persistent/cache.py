"""L1 Runtime Hot Cache (Pinned Global Invariants + Frequency-Guarded LRU) for TriGate-Persistent.

Sits in CPU RAM in front of the durable 2-Frame store (TaskFrame + ToolsFrame):
  - Pinned tier: @global.* invariants (e.g. home_airport=PHX) -- never evicted.
  - Hot LRU tier (frequency-guarded W-TinyLFU style): hot TaskSlots and ToolSlots.
  - Dirty tracking: records modified slot IDs so Hook 4 flushes asynchronously to L2.
  - KV-cache safe: never reorders a static LLM system prompt prefix; renders late context
    packets with deterministic sorted keys.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any

from trigate_persistent.models import MemoryEntry, TaskSlot, ToolSlot


@dataclass
class CacheStats:
    task_hits: int = 0
    task_misses: int = 0
    tool_hits: int = 0
    tool_misses: int = 0
    evictions: int = 0

    @property
    def task_hit_rate(self) -> float:
        tot = self.task_hits + self.task_misses
        return self.task_hits / tot if tot else 0.0

    @property
    def tool_hit_rate(self) -> float:
        tot = self.tool_hits + self.tool_misses
        return self.tool_hits / tot if tot else 0.0


class _FreqGuardedLRU:
    """Bounded LRU cache with a lightweight frequency guard (W-TinyLFU inspired).

    Prevents a burst of one-off queries from evicting a frequently-used monthly slot
    (like 'flight_booking') while still honoring recency.
    """

    def __init__(self, capacity: int = 32, decay_every: int = 256):
        self.capacity = max(1, int(capacity))
        self.decay_every = max(32, int(decay_every))
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._freq: Counter[str] = Counter()
        self._ops: int = 0
        self.evictions: int = 0

    def _bump(self, key: str) -> None:
        self._freq[key] += 1
        self._ops += 1
        if self._ops % self.decay_every == 0:
            for k in list(self._freq.keys()):
                self._freq[k] >>= 1
                if self._freq[k] <= 0:
                    del self._freq[k]

    def get(self, key: str) -> Any | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        self._bump(key)
        return self._data[key]

    def put(self, key: str, value: Any) -> None:
        self._bump(key)
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.capacity:
            # Pick the least-frequently-used among the 2 oldest LRU victims
            candidates = list(self._data.keys())[: min(2, len(self._data))]
            victim = min(candidates, key=lambda k: self._freq.get(k, 0))
            del self._data[victim]
            self.evictions += 1
        self._data[key] = value

    def remove(self, key: str) -> None:
        self._data.pop(key, None)

    def keys(self) -> list[str]:
        return list(self._data.keys())

    def values(self) -> list[Any]:
        return list(self._data.values())

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


class L1MemoryCache:
    """In-memory L1 hot cache sitting atop TwoFrameMemoryStore."""

    def __init__(self, *, task_capacity: int = 32, tool_capacity: int = 64):
        self.pinned_globals: dict[str, MemoryEntry] = {}
        self.tasks = _FreqGuardedLRU(capacity=task_capacity)
        self.tools = _FreqGuardedLRU(capacity=tool_capacity)
        self.dirty_globals: set[str] = set()
        self.dirty_tasks: set[str] = set()
        self.dirty_tools: set[str] = set()
        self.stats = CacheStats()

    # -- Pinned @global invariants --
    def get_global(self, key: str) -> MemoryEntry | None:
        return self.pinned_globals.get(key)

    def put_global(self, entry: MemoryEntry, *, dirty: bool = True) -> None:
        self.pinned_globals[entry.key] = entry
        if dirty:
            self.dirty_globals.add(entry.key)

    # -- TaskSlot hot cache --
    def get_task(self, task_id: str) -> TaskSlot | None:
        slot = self.tasks.get(task_id)
        if slot is not None:
            self.stats.task_hits += 1
        else:
            self.stats.task_misses += 1
        return slot

    def put_task(self, slot: TaskSlot, *, dirty: bool = False) -> None:
        prev_ev = self.tasks.evictions
        self.tasks.put(slot.task_id, slot)
        self.stats.evictions += self.tasks.evictions - prev_ev
        if dirty:
            self.dirty_tasks.add(slot.task_id)

    # -- ToolSlot hot cache --
    def get_tool(self, tool_id: str) -> ToolSlot | None:
        slot = self.tools.get(tool_id)
        if slot is not None:
            self.stats.tool_hits += 1
        else:
            self.stats.tool_misses += 1
        return slot

    def put_tool(self, slot: ToolSlot, *, dirty: bool = False) -> None:
        prev_ev = self.tools.evictions
        self.tools.put(slot.tool_id, slot)
        self.stats.evictions += self.tools.evictions - prev_ev
        if dirty:
            self.dirty_tools.add(slot.tool_id)

    def clear_dirty(self) -> tuple[set[str], set[str], set[str]]:
        dg = set(self.dirty_globals)
        dt = set(self.dirty_tasks)
        dtool = set(self.dirty_tools)
        self.dirty_globals.clear()
        self.dirty_tasks.clear()
        self.dirty_tools.clear()
        return dg, dt, dtool

    def snapshot_summary(self) -> dict[str, Any]:
        return {
            "pinned_globals": sorted(self.pinned_globals.keys()),
            "hot_tasks": self.tasks.keys(),
            "hot_tools": self.tools.keys(),
            "task_hit_rate": round(self.stats.task_hit_rate, 3),
            "tool_hit_rate": round(self.stats.tool_hit_rate, 3),
            "evictions": self.stats.evictions,
        }
