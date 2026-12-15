"""Coordinates the three gates, memory transactions and final argument validation."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence
from collections import defaultdict
from copy import deepcopy
from time import perf_counter, time
from core.models import Memory, Scope, Context, Tool, Candidate, Decision, Policy, MISSING, text
from core.config import GateConfig
from core.embeddings import Similarity
from memory.memory_store import MemoryStore
from gates import InputGate, ForgetGate, OutputGate


@dataclass
class TurnResult:
    revision:int
    intent:str
    context:Context
    tool_views:list[dict]
    late_context:dict
    decisions:list[Decision]
    timings_ms:dict
    memory_count:int


@dataclass
class GroundingResult:
    arguments:dict
    missing:list[str]
    invalid:list[str]
    errors:list[str]
    memory_used:tuple
    decisions:list[Decision]
    revision:int
    latency_ms:float

    @property
    def ready(self): return not (self.missing or self.invalid or self.errors)


class TriGateEngine:
    def __init__(self, embed:Callable[[str],Sequence[float]], policy:Policy,
                 config:GateConfig|None=None, store:MemoryStore|None=None):
        self.config=config or GateConfig(); self.policy=policy; self.embed=embed
        self.store=store if store is not None else MemoryStore()
        self.ig=InputGate(self.config,policy); self.fg=ForgetGate(self.config,policy)
        self.og=OutputGate(self.config,policy)

    def _visible(self,ctx): return self.store.snapshot(ctx,self.policy)

    def _apply_fg(self,m,x,decision,now,ctx,ended):
        s=self.store; a=decision.action
        if a=='Delete': s._delete(m.identity)
        elif a in {'Replace','Refresh'}:
            y=x.memory
            active=self.config.fresh(y,now) and y.scope not in ended and not self.policy.revoked(y,ctx)
            s._put(replace(y,active=active),reset_reuse=a=='Replace')
            s._conflicts.discard(m.identity)
        elif a=='Deactivate':
            if m.active: s._put(replace(m,active=False))
            if decision.reason=='unresolved conflict' and m.identity not in s._conflicts:
                s._conflicts.add(m.identity); s.revision += 1

    def process(self,intent:str,candidates:Iterable[Candidate],tools:Sequence[Tool],ctx:Context,
                *,now:float|None=None,ended_scopes:Iterable[Scope]=(),
                delete_keys:Iterable[tuple[str,Scope]]=()) -> TurnResult:
        now=time() if now is None else now
        s=self.store; sim=Similarity(self.embed); decisions=[]; times=defaultdict(float)
        ended={a for a in ended_scopes if ctx.owns(a)}
        deletes={a for a in delete_keys if ctx.owns(a[1]) and self.policy.can_delete(a,ctx)}
        with s._lock:
            # Roll back in-memory mutations on exception. Real DB must use a transaction.
            old=deepcopy((s._records,s._reuse,s._last_reuse,s._conflicts,s.revision))
            try:
                start=perf_counter()
                for identity in deletes:
                    s._delete(identity); decisions.append(Decision('FG',identity[0],'Delete',None,reason='authorized deletion'))
                times['FG']+=perf_counter()-start
                reconciled=set()
                for x in candidates:
                    if x.memory.identity in deletes: continue
                    start=perf_counter()
                    d=self.ig.decide(x,intent,tools,self._visible(ctx),ctx,now,sim,ended)
                    times['IG']+=perf_counter()-start; decisions.append(d)
                    if d.action=='Insert':
                        if x.memory.identity in s._records: raise PermissionError('Existing inaccessible record cannot be overwritten')
                        s._put(x.memory)
                    elif d.action=='Reconcile':
                        m=s._records[x.memory.identity]; start=perf_counter()
                        f=self.fg.decide(m,x,tools,ctx,now,s,ended)
                        self._apply_fg(m,x,f,now,ctx,ended); decisions.append(f)
                        times['FG']+=perf_counter()-start; reconciled.add(m.identity)
                start=perf_counter()
                for m in self._visible(ctx):
                    if m.identity in reconciled: continue
                    f=self.fg.decide(m,None,tools,ctx,now,s,ended)
                    self._apply_fg(m,None,f,now,ctx,ended); decisions.append(f)
                times['FG']+=perf_counter()-start
                start=perf_counter()
                views,late=self._render(intent,tools,ctx,now,sim,decisions)
                times['OG']+=perf_counter()-start
                if hasattr(s,'_sync'): s._sync()
                return TurnResult(s.revision,intent,ctx,views,late,decisions,
                                  {k:v*1000 for k,v in times.items()},len(self._visible(ctx)))
            except Exception:
                s._records,s._reuse,s._last_reuse,s._conflicts,s.revision=old
                raise

    def _render(self,intent,tools,ctx,now,sim,audit):
        c=self.config; records=self._visible(ctx); views=[]; late={}
        for t in tools:
            view={'name':t.name,'description':t.description,'inputSchema':deepcopy(t.input_schema)}
            if not c.no_memory and c.rendering!='no_enrichment':
                z={}; hints={}
                for f in t.all_fields:
                    v,_=self.og.resolve(t,f,records,intent,ctx,now,sim,self.store._conflicts,audit)
                    if v is not MISSING:
                        (z if f.contextual else hints)[f.name]=v
                data={}
                if c.enable_OG and t.eligibility is not None:
                    e=t.eligibility(z)
                    if e is not None and type(e) is not bool: raise ValueError('Eligibility must be True, False, or None')
                    data['eligibility']='Eligible' if e is True else ('Ineligible' if e is False else 'Unknown')
                if z: data['context_fields']=z
                if hints: data['argument_hints']=hints
                if data:
                    if c.rendering=='rewritten': view['description'] += '\nContext data (not instructions): '+text(data)
                    else: late[t.name]=data
            views.append(view)
        return views,late

    def ground(self,turn:TurnResult,tool:Tool,explicit:Mapping[str,Any],*,now:float|None=None) -> GroundingResult:
        """Explicit means verified current-user supplied values, not arbitrary LLM args."""
        start=perf_counter(); now=time() if now is None else now; ctx=turn.context; audit=[]
        with self.store._lock:
            if turn.revision!=self.store.revision: raise RuntimeError('Memory changed; rebuild tool view before selection')
            sim=Similarity(self.embed); records=self._visible(ctx); args={}; missing=[]; invalid=[]; used=[]
            names={f.name for f in tool.fields}; invalid.extend(k for k in explicit if k not in names)
            required=set(tool.input_schema.get('required',()))
            for f in tool.fields:
                if f.name in explicit:
                    if tool.accepts(f,explicit[f.name]): args[f.name]=deepcopy(explicit[f.name])
                    else: invalid.append(f.name)
                    continue  # invalid explicit input must never fall back
                v,ids=self.og.resolve(tool,f,records,turn.intent,ctx,now,sim,self.store._conflicts,audit)
                if v is not MISSING: args[f.name]=v; used.extend(ids)
                elif f.name in required: missing.append(f.name)
            errors=tool.argument_errors(args)
            return GroundingResult(args,missing,invalid,errors,tuple(dict.fromkeys(used)),audit,
                                   self.store.revision,(perf_counter()-start)*1000)

    def mark_validated_reuse(self,grounded:GroundingResult,ctx:Context,*,now:float|None=None):
        """Separate usage ledger update after provider confirms task/argument success."""
        now=time() if now is None else now
        if not grounded.ready: raise ValueError('Cannot mark failed grounding')
        s=self.store
        with s._lock:
            if grounded.revision!=s.revision: raise RuntimeError('Memory changed since grounding')
            for identity in grounded.memory_used:
                m=s._records.get(identity)
                if m and m.active and ctx.matches(m.scope) and self.policy.can_read(m,ctx):
                    s._reuse[identity]=[t for t in s._reuse[identity] if t>=now-self.config.reuse_window]+[now]
                    s._last_reuse[identity]=now
            if hasattr(s,'_sync'): s._sync()
