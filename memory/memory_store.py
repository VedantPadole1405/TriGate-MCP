"""In-memory store; atomic transactions are managed by the orchestrator."""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from threading import RLock
from core.models import Scope, Context, Memory, Policy


class MemoryStore:
    """In-memory state; engine owns mutations under a lock. Not durable storage."""
    def __init__(self):
        self._records: dict[tuple[str,Scope],Memory] = {}
        self._reuse: dict[tuple[str,Scope],list[float]] = defaultdict(list)
        self._last_reuse: dict[tuple[str,Scope],float] = {}
        self._conflicts: set[tuple[str,Scope]] = set()
        self._lock = RLock()
        self.revision = 0

    def snapshot(self, ctx: Context, policy: Policy):
        with self._lock:
            return tuple(deepcopy(m) for m in self._records.values() if ctx.owns(m.scope) and policy.can_read(m,ctx))

    def _put(self, m: Memory, reset_reuse=False):
        self._records[m.identity] = deepcopy(m)
        self.revision += 1
        if reset_reuse:
            self._reuse.pop(m.identity,None); self._last_reuse.pop(m.identity,None)

    def _delete(self, identity):
        self._records.pop(identity,None); self._reuse.pop(identity,None)
        self._last_reuse.pop(identity,None); self._conflicts.discard(identity)
        self.revision += 1
