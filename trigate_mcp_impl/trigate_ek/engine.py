"""Entity-key TriGate reference implementation (controlled development).

Reuses core.models from TriGate. No network calls by default. Entity linkage,
correction evidence, scope and provenance MUST come from a trusted host; do not
pass unvalidated LLM output directly. Not a replacement for production policy.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace, asdict
from collections import defaultdict
from copy import deepcopy
from math import exp, log, isfinite
from threading import RLock
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence
import json
import re

from core.models import Memory, Scope, Context, Tool, Field, Policy, LEVEL, DAY


def canonical(value: Any) -> str:
    """Typed equality by canonical JSON (True != 1; '1' != 1; dict order ignored)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def words(s: str) -> set[str]:
    return set(re.findall(r'\w+', s.casefold()))


def lexical(a: str, b: str) -> float:
    """Cheap deterministic similarity for offline tests; not neural embeddings."""
    x,y=words(a),words(b)
    return len(x & y)/len(x | y) if x or y else 0.0


def phrase_match(query: str, label: str) -> bool:
    q=' '.join(re.findall(r'\w+',query.casefold()))
    v=' '.join(re.findall(r'\w+',label.casefold()))
    return bool(v and (' '+v+' ') in (' '+q+' '))


def sigmoid(x: float) -> float:
    return 1/(1+exp(-x)) if x>=0 else exp(x)/(1+exp(x))


def weighted(weights, features, bias):
    return sigmoid(sum(w*v for w,v in zip(weights,features.values(),strict=True))+bias)


@dataclass(frozen=True)
class EKConfig:
    alpha: tuple[float,...]=(1.2,2.,.8,.8,1.)
    beta: tuple[float,...]=(2.,1.5,2.,1.)
    gamma: tuple[float,...]=(1.,1.,2.,2.,1.,1.,1.)
    bias_I: float=-3.
    bias_F: float=-2.5
    bias_O: float=-4.
    theta_I: float=.60
    theta_F: float=.70
    theta_O: float=.70
    min_entity_link: float=.80
    theta_E: float=.65
    entity_margin: float=.15
    max_entity_candidates: int=3
    default_half_life: float=30*DAY
    half_life_seconds: Mapping[str,float]=field(default_factory=dict)
    max_age_seconds: Mapping[str,float]=field(default_factory=dict)
    reuse_window: float=30*DAY
    kappa: float=5.
    kappa_r: float=7*DAY
    eta: float=.5
    soft_forgetting: bool=False
    allow_asserted_updates: bool=False  # opt-in, scoped user assertions only
    asserted_update_confidence: float=.90
    enable_IG: bool=True  # hard validation always enforced
    enable_FG: bool=True  # latest-value comparator when False
    enable_OG: bool=True  # score-free retrieval when False; no unsafe scope bypass

    def __post_init__(self):
        if tuple(map(len,(self.alpha,self.beta,self.gamma)))!=(5,4,7):
            raise ValueError('Expected 5/4/7 weights')
        if not all(isfinite(x) and x>=0 for x in (*self.alpha,*self.beta,*self.gamma)):
            raise ValueError('Weights must be finite and nonnegative')
        if not all(isfinite(x) for x in (self.bias_I,self.bias_F,self.bias_O)):
            raise ValueError('Bias must be finite')
        if not all(0<=x<=1 for x in (self.theta_I,self.theta_F,self.theta_O,
                    self.min_entity_link,self.theta_E,self.entity_margin,self.eta,self.asserted_update_confidence)):
            raise ValueError('Expected thresholds in [0,1]')
        if self.max_entity_candidates<1 or min(self.default_half_life,self.reuse_window,self.kappa,self.kappa_r)<=0:
            raise ValueError('Positive scales required')
        if any(x<=0 or not isfinite(x) for x in (*self.half_life_seconds.values(),*self.max_age_seconds.values())):
            raise ValueError('Per-key scales must be finite and positive')

    def fresh(self,m,now):
        return m.timestamp<=now<m.expires_at and now-m.timestamp<=self.max_age_seconds.get(m.key,float('inf'))

    def freshness(self,m,now):
        return exp(-log(2)*max(0.,now-m.timestamp)/self.half_life_seconds.get(m.key,self.default_half_life))


@dataclass(frozen=True)
class EntityMemory(Memory):
    entity_id: str=''
    entity_label: str=''
    evidence_ref: str=''
    entity_confidence: float=1.

    def __post_init__(self):
        super().__post_init__()
        if not self.entity_id.strip() or not self.entity_label.strip() or not self.evidence_ref.strip():
            raise ValueError('Resolved entity ID, label and provenance reference required')
        if not 0<=self.entity_confidence<=1:
            raise ValueError('Entity confidence must be in [0,1]')

    @property
    def identity(self):
        return self.scope,self.entity_id,self.key

    @property
    def semantic_text(self):
        return f'{self.entity_label}; {self.key.replace("_"," ")}: {canonical(self.value)}'


@dataclass(frozen=True)
class EntityCandidate:
    memory: EntityMemory
    evidence: str='new'  # host-verified relation: new/correction/verified/ambiguous
    durable_intent: bool=False
    direct_assertion: bool=False  # host-checked direct assertion, NOT verified truth

    def __post_init__(self):
        if self.evidence not in {'new','correction','verified','ambiguous'}:
            raise ValueError('Invalid evidence category')


@dataclass
class Slot:
    alternatives: list[EntityMemory]
    unresolved: bool=False


@dataclass(frozen=True)
class EKDecision:
    gate: str
    key: str
    entity_id: str
    action: str
    score: float|None=None
    features: dict[str,float]=field(default_factory=dict)
    reason: str=''


def decision(gate,m,action,score=None,features=None,reason=''):
    return EKDecision(gate,m.key,m.entity_id,action,score,features or {},reason)


class TriGateEK:
    def __init__(self, policy: Policy, config: EKConfig|None=None,
                 similarity: Callable[[str,str],float]=lexical):
        self.policy=policy; self.config=config or EKConfig(); self.similarity=similarity
        self.slots: dict[tuple[Scope,str,str],Slot]={}
        self.reuse: dict[tuple[Scope,str,str],list[float]]=defaultdict(list)
        self.ended: set[Scope]=set(); self._lock=RLock(); self.revision=0
        self._sim_cache: dict[tuple[str,str],float]={}
        self.sim_requests=0; self.sim_computations=0

    def sim(self,a,b):
        self.sim_requests+=1
        k=(a,b)
        if k not in self._sim_cache:
            v=float(self.similarity(a,b))
            if not isfinite(v) or not 0<=v<=1: raise ValueError('Similarity must lie in [0,1]')
            # bounded cache; per-engine, no cross-user global cache
            if len(self._sim_cache)>=4096: self._sim_cache.clear()
            self._sim_cache[k]=v; self.sim_computations+=1
        return self._sim_cache[k]

    def eq(self,a,b):
        return canonical(self.policy.normalize(a.key,a.value))==canonical(self.policy.normalize(b.key,b.value))

    def fields(self,m,catalog,ctx):
        p=self.policy
        return [(t,f) for t in catalog for f in t.all_fields
                if f.key==m.key and m.source in f.sources and p.trusted(m,f,ctx) and t.accepts(f,m.value)]

    def valid_write(self,x,catalog,ctx,now):
        m=x.memory; p=self.policy; c=self.config
        return (ctx.matches(m.scope) and m.scope not in self.ended and m.active and c.fresh(m,now)
                and m.entity_confidence>=c.min_entity_link and p.can_write(m,ctx) and p.can_read(m,ctx)
                and not p.revoked(m,ctx) and (m.scope.level!='persistent' or x.durable_intent)
                and bool(self.fields(m,catalog,ctx)))

    def input_gate(self,x,intent,catalog,ctx,now):
        m=x.memory; c=self.config
        if not self.valid_write(x,catalog,ctx,now):
            return decision('IG',m,'Reject',reason='hard scope/policy/schema/entity/freshness validation')
        slot=self.slots.get(m.identity)
        if slot and any(not self.policy.can_read(z,ctx) for z in slot.alternatives):
            return decision('IG',m,'Reject',reason='existing identity not readable')
        # Exact duplicates short-circuit all semantic calculations. Explicit refresh/correction
        # still goes to FG; matching one alternative is not proof that the conflict is resolved.
        if slot and x.evidence not in {'correction','verified'} and any(self.eq(m,z) for z in slot.alternatives):
            return decision('IG',m,'Ignore',reason='duplicate typed value')
        if slot:
            n=1-max((self.sim(canonical(m.value),canonical(z.value)) for z in slot.alternatives),default=0.)
        else: n=1.
        vals={'R_I':self.sim(intent,m.semantic_text),'R_P':1.,'N_EK':n,'rho':m.confidence,'R_E':m.entity_confidence}
        score=weighted(c.alpha,vals,c.bias_I)
        if slot: return decision('IG',m,'Reconcile',score,vals,'existing entity-key identity')
        if not c.enable_IG or score>=c.theta_I:
            return decision('IG',m,'Insert',score,vals)
        return decision('IG',m,'Reject',score,vals,'admission threshold')

    def utility(self,m,now):
        c=self.config
        ts=[t for t in self.reuse.get(m.identity,[]) if now-c.reuse_window<=t<=now]
        return c.eta*(1-exp(-len(ts)/c.kappa)) + (1-c.eta)*(exp(-(now-max(ts))/c.kappa_r) if ts else 0.)

    def forget_features(self,m,catalog,ctx,now,confirmed=False):
        associated=[(t,f) for t in catalog for f in t.all_fields if f.key==m.key]
        incompatible=float(bool(associated) and not any(t.accepts(f,m.value) for t,f in associated))
        vals={'D_C':float(confirmed),'D_T':1-self.config.freshness(m,now),
              'D_S':incompatible,'1-U_F':1-self.utility(m,now)}
        return weighted(self.config.beta,vals,self.config.bias_F),vals

    def forget_gate(self,x,catalog,ctx,now):
        """Reconcile one authorized identity; never scan/deactivate other entities."""
        m=x.memory; slot=self.slots[m.identity]; c=self.config
        old=max(slot.alternatives,key=lambda z:z.timestamp)
        newer=m.timestamp>old.timestamp
        same=any(self.eq(m,z) for z in slot.alternatives)
        verified=x.evidence in {'correction','verified'} and newer
        score,vals=self.forget_features(old,catalog,ctx,now,confirmed=verified and not same)
        if not c.enable_FG:  # explicit entity-aware latest-value ablation
            if m.timestamp<old.timestamp:
                return decision('FG',m,'Retain',score,vals,'out of order')
            self.slots[m.identity]=Slot([deepcopy(m)],False); self.revision+=1
            self.reuse.pop(m.identity,None)
            return decision('FG',m,'Refresh' if same else 'Replace',score,vals,'latest-value ablation')
        if verified:
            self.slots[m.identity]=Slot([deepcopy(m)],False); self.revision+=1
            if not same or slot.unresolved: self.reuse.pop(m.identity,None)
            return decision('FG',m,'Refresh' if same else 'Replace',score,vals,'newer host-confirmed evidence')
        if same:
            return decision('FG',m,'Retain',score,vals,'duplicate or non-newer verification; no refresh')
        if m.timestamp<old.timestamp:
            return decision('FG',m,'Retain',score,vals,'out of order')
        # Optional recency policy: a new direct user assertion with an explicit
        # existing entity link can supersede a resolved task-scoped user fact.
        # The host supplies direct_assertion after source checks. This heuristic
        # is deliberately weaker than verified correction, and never resolves
        # an already quarantined slot, ambiguous evidence or a tie.
        if (c.allow_asserted_updates and x.direct_assertion and x.evidence=='new'
                and newer and not slot.unresolved and len(slot.alternatives)==1
                and m.scope.level=='task' and m.source==old.source=='user'
                and m.confidence>=c.asserted_update_confidence
                and m.entity_confidence>=c.asserted_update_confidence):
            self.slots[m.identity]=Slot([deepcopy(m)],False); self.revision+=1
            self.reuse.pop(m.identity,None)
            return decision('FG',m,'Replace',score,vals,'newer explicit user assertion (permissive heuristic)')
        # No proof that another value is a correction. Keep alternatives but block
        # automatic use of this *slot*, not all values sharing the key or entity.
        slot.alternatives.append(deepcopy(m)); slot.unresolved=True; self.revision+=1
        return decision('FG',m,'Quarantine',score,vals,'unresolved same-entity conflict')

    def ingest(self,intent: str,candidates: Iterable[EntityCandidate],catalog: Sequence[Tool],ctx: Context,*,now: float):
        """Write-only path; no output gate calls. Atomic within this in-memory engine."""
        if not isfinite(now): raise ValueError('Invalid time')
        with self._lock:
            old=deepcopy((self.slots,self.reuse,self.revision))
            out=[]
            try:
                for x in candidates:
                    m=x.memory; d=self.input_gate(x,intent,catalog,ctx,now); out.append(d)
                    if d.action=='Insert':
                        self.slots[m.identity]=Slot([deepcopy(m)], x.evidence=='ambiguous')
                        self.revision+=1
                    elif d.action=='Reconcile': out.append(self.forget_gate(x,catalog,ctx,now))
                return out
            except Exception:
                self.slots,self.reuse,self.revision=old
                raise

    def sweep(self,catalog,ctx,*,now,allow_soft=False):
        """Explicit maintenance over visible scope; no deletion on shortlist misses.
        Soft deactivation requires both config opt-in and caller opt-in.
        Keep unresolved conflicts until verified resolution or authorized deletion.
        """
        out=[]
        with self._lock:
            for ident,slot in self.slots.items():
                for i,m in enumerate(slot.alternatives):
                    if not ctx.matches(m.scope) or not self.policy.can_read(m,ctx) or not m.active: continue
                    score,vals=self.forget_features(m,catalog,ctx,now)
                    hard=(m.scope in self.ended or not self.config.fresh(m,now) or self.policy.revoked(m,ctx))
                    soft=(self.config.enable_FG and self.config.soft_forgetting and allow_soft and not slot.unresolved and score>=self.config.theta_F)
                    if hard or soft:
                        slot.alternatives[i]=replace(m,active=False); self.revision+=1
                        out.append(decision('FG',m,'Deactivate',score,vals,'mandatory lifecycle' if hard else 'soft forgetting'))
                    else: out.append(decision('FG',m,'Retain',score,vals))
        return out

    def end_scope(self,scope,ctx):
        if not ctx.owns(scope): raise PermissionError('Scope not owned')
        with self._lock: self.ended.add(scope); self.revision+=1

    def delete(self,identity,ctx,*,authorize_entity:Callable[[tuple,Context],bool]):
        """Require both legacy key-scope authorization and explicit entity authorization."""
        s,e,k=identity
        if not (ctx.owns(s) and self.policy.can_delete((k,s),ctx) and authorize_entity(identity,ctx)):
            raise PermissionError('Unauthorized delete')
        with self._lock:
            self.slots.pop(identity,None); self.reuse.pop(identity,None); self.revision+=1

    def valid_read(self,m,t,f,ctx,now,*,bound_key=None):
        # bound_key is a host-approved read-only semantic association; policy
        # still sees the actual target tool/field and the original memory.
        p=self.policy
        return (m.active and ctx.matches(m.scope) and m.scope not in self.ended and self.config.fresh(m,now)
                and p.can_read(m,ctx) and not p.revoked(m,ctx) and (f.key if bound_key is None else bound_key)==m.key and m.source in f.sources
                and p.trusted(m,f,ctx) and p.can_disclose(m,t,f,ctx) and t.accepts(f,m.value))

    def _field_index(self,t,ctx,field_bindings=None):
        """One scan of visible scope slots per tool query, rather than repeated full scans.
        Most-specific applicable scope wins. Never fall back past a more-specific
        unresolved, stale or undisclosed slot.
        """
        bindings=field_bindings or {}
        keys={bindings.get(f.name,f.key) for f in t.all_fields}; index={}
        for ident,slot in self.slots.items():
            scope,e,key=ident
            if key not in keys or not ctx.matches(scope) or scope in self.ended:continue
            group=(e,key); rank=LEVEL[scope.level]
            if group not in index or rank>index[group][0]:index[group]=(rank,[(ident,slot)])
            elif rank==index[group][0]:index[group][1].append((ident,slot))
        return {k:v[1] for k,v in index.items()}

    def _eligible_entities(self,t,ctx,now,index,field_bindings=None):
        # Only use labels from records that are disclosable to this tool/field.
        profiles=defaultdict(set); fields=defaultdict(list)
        bindings=field_bindings or {}
        for f in t.all_fields:fields[bindings.get(f.name,f.key)].append(f)
        for (e,key),slots in index.items():
            for f in fields[key]:
                for _,slot in slots:
                    for m in slot.alternatives:
                        if self.valid_read(m,t,f,ctx,now,bound_key=key):profiles[e].add(m.entity_label)
        return profiles

    def output_gate(self,query: str,tool: Tool,ctx: Context,*,now: float,entity_id: str|None=None,field_bindings: Mapping[str,str]|None=None):
        """Two-stage read-only retrieval, per-entity argument bundles, no gold.
        entity_id is optional trusted reference resolution, not a benchmark label.
        A missing/ambiguous reference never silently combines multiple entities.
        field_bindings are host-approved, ephemeral field-name -> stored-key
        associations, never model-supplied instructions. Original scope, entity,
        target-schema/policy checks and OG score are unchanged.
        """
        if not isfinite(now): raise ValueError('Invalid time')
        with self._lock:
            c=self.config; bindings=dict(field_bindings or {})
            actual={f.name:f.key for f in tool.all_fields}
            visible={k for s,e,k in self.slots if ctx.matches(s) and s not in self.ended}
            if any(name not in actual or actual[name] in visible or key not in visible or key in actual.values()
                   for name,key in bindings.items()) or len(set(bindings.values()))!=len(bindings):
                raise ValueError('Invalid read-only field binding or exact key already present')
            index=self._field_index(tool,ctx,bindings); profiles=self._eligible_entities(tool,ctx,now,index,bindings)
            required=set(tool.input_schema.get('required',[]))
            scores={e:max((1. if phrase_match(query,label) else self.sim(query,label) for label in labels),default=0.)
                    for e,labels in profiles.items()}
            if entity_id is not None:
                ranked=[entity_id] if entity_id in profiles else []
                if ranked:scores[entity_id]=1.
            else: ranked=sorted(scores,key=lambda e:(-scores[e],e))
            selected=None
            if ranked:
                if entity_id is not None: selected=ranked[0]
                elif scores[ranked[0]]>=c.theta_E and (len(ranked)==1 or scores[ranked[0]]-scores[ranked[1]]>=c.entity_margin):
                    selected=ranked[0]
            audit=[]; bundles=[]
            # No unqualified fallback to one low-score entity. Explicit link supplied by host or evidence required.
            use=[selected] if selected is not None else ranked[:c.max_entity_candidates]
            rd=self.sim(query,tool.semantic_text)
            for e in use:
                args={}; ctx_fields={}; provenance={}; conflicts=[]; omitted=[]
                for f in tool.all_fields:
                    bound=bindings.get(f.name,f.key)
                    slots=index.get((e,bound),[])
                    if any(slot.unresolved for _,slot in slots):
                        # Do not disclose existence of a protected value through diagnostics.
                        if any(self.valid_read(m,tool,f,ctx,now,bound_key=bound) for _,slot in slots for m in slot.alternatives):
                            conflicts.append(f.name)
                        continue
                    candidates=[]
                    for _,slot in slots:
                        for m in slot.alternatives:
                            if not self.valid_read(m,tool,f,ctx,now,bound_key=bound):continue
                            vals={'R_I':self.sim(query,m.semantic_text),'R_D':rd,'R_P':1.,'R_E':scores[e],
                                  'R_S':(LEVEL[m.scope.level]+1)/3.,'R_T':c.freshness(m,now),'rho':m.confidence}
                            score=weighted(c.gamma,vals,c.bias_O)
                            passed=not c.enable_OG or score>=c.theta_O
                            audit.append(decision('OG',m,'Admit' if passed else 'Reject',score,vals))
                            if passed:candidates.append(m)
                    if not candidates:
                        if any(self.valid_read(m,tool,f,ctx,now,bound_key=bound) for _,slot in slots for m in slot.alternatives): omitted.append(f.name)
                        continue
                    if len({canonical(self.policy.normalize(m.key,m.value)) for m in candidates})!=1:
                        conflicts.append(f.name);continue
                    m=max(candidates,key=lambda z:z.timestamp)
                    (ctx_fields if f.contextual else args)[f.name]=deepcopy(m.value)
                    provenance[f.name]=m.evidence_ref
                bundle={'entity_id':e,'entity_label':sorted(profiles[e])[0], 'entity_score':scores[e],
                        'argument_hints':args,'context_fields':ctx_fields,'missing_required':sorted(required-set(args)),
                        'ambiguous_fields':sorted(set(conflicts)), 'withheld_fields':sorted(set(omitted)), 'evidence_refs':provenance}
                if tool.eligibility is not None:
                    el=tool.eligibility(ctx_fields)
                    if el is not None and type(el) is not bool: raise ValueError('Invalid eligibility')
                    bundle['eligibility']='eligible' if el is True else 'ineligible' if el is False else 'unknown'
                bundles.append(bundle)
            result={'tool':tool.name,'revision':self.revision,'entity_status':'resolved' if selected else 'ambiguous' if ranked else 'unknown',
                    'selected_entity':selected,'argument_hints':{},'missing_required':sorted(required), 'ambiguous_fields':[],
                    'entity_bundles':bundles,'candidate_count':len(ranked),'omitted_entity_count':max(0,len(ranked)-len(use))}
            if selected is not None:
                b=bundles[0]
                for k in ('argument_hints','missing_required','ambiguous_fields'):result[k]=deepcopy(b[k])
            return result,audit

    @staticmethod
    def render_reader_context(view):
        """Compact, structured late context; do not duplicate internal diagnostics.
        Only send policy-checked candidate bundles; keep raw memory/audit local.
        """
        def render_bundle(b):
            d={'entity':b['entity_label'],'argument_hints':deepcopy(b['argument_hints'])}
            for k in ('missing_required','ambiguous_fields','withheld_fields','context_fields','evidence_refs'):
                if b[k]:d[k]=deepcopy(b[k])
            if 'eligibility' in b:d['eligibility']=b['eligibility']
            return d
        d={'tool':view['tool'],'entity_status':view['entity_status']}
        if view['selected_entity'] is not None:
            d.update(render_bundle(next(b for b in view['entity_bundles'] if b['entity_id']==view['selected_entity'])))
        else:
            d['argument_hints']={};d['missing_required']=list(view['missing_required'])
            d['requires_disambiguation']=view['entity_status']=='ambiguous'
            if view['entity_bundles']:d['candidate_bundles']=[render_bundle(b) for b in view['entity_bundles']]
            if view['omitted_entity_count']:d['omitted_entity_count']=view['omitted_entity_count']
        return d

    def ground(self,view,tool,explicit: Mapping[str,Any]):
        """Offline grounding of an immediately retrieved, trusted in-process view.
        Host-verified explicit current values take precedence; no cross-entity
        merging. Live providers must reauthorize and revalidate at call time.
        """
        with self._lock:
            if view['revision']!=self.revision:raise RuntimeError('Memory changed; retrieve again')
            if view['tool']!=tool.name:raise ValueError('Tool mismatch')
            args=deepcopy(view['argument_hints']); fields={f.name:f for f in tool.fields}; invalid=[]
            for k,v in explicit.items():
                if k in fields and tool.accepts(fields[k],v):args[k]=deepcopy(v)
                else:invalid.append(k);args.pop(k,None)
            missing=sorted(set(tool.input_schema.get('required',[]))-set(args))
            unresolved=sorted(set(view['ambiguous_fields'])-set(explicit))
            errors=tool.argument_errors(args)
            eligible=not any(b.get('eligibility') in {'ineligible','unknown'} for b in view['entity_bundles'] if b['entity_id']==view['selected_entity'])
            ready=not (missing or invalid or errors or unresolved) and eligible
            # Without a resolved entity, only complete *explicit* current values can ground a call;
            # if tool has a separate eligibility callback, require a resolved eligible bundle.
            if view['selected_entity'] is None and tool.eligibility is not None:ready=False
            return {'ready':ready,'arguments':args,'missing':missing,'invalid':invalid,'ambiguous':unresolved,'errors':errors}

    def mark_validated_reuse(self,identities,ctx,*,now,provider_verified: bool):
        if not provider_verified:raise ValueError('Provider verification required')
        with self._lock:
            for identity in identities:
                slot=self.slots.get(identity)
                if slot and not slot.unresolved and all(ctx.matches(m.scope) and m.active and self.config.fresh(m,now)
                    and self.policy.can_read(m,ctx) and not self.policy.revoked(m,ctx) and m.scope not in self.ended for m in slot.alternatives):
                    self.reuse[identity]=[t for t in self.reuse[identity] if now-self.config.reuse_window<=t<=now]+[now]

    def snapshot(self,ctx):
        with self._lock:
            result=[]
            for slot in self.slots.values():
                if not all(ctx.owns(m.scope) and self.policy.can_read(m,ctx) for m in slot.alternatives):continue
                for m in slot.alternatives:
                    d=asdict(m); d['unresolved']=slot.unresolved
                    if not isfinite(d['expires_at']):d['expires_at']=None
                    result.append(d)
            return deepcopy(result)

    def metrics(self,ctx):
        data=self.snapshot(ctx)
        return {'stored_records':len(data),'active_resolved_records':sum(x['active'] and not x['unresolved'] for x in data),
                'serialized_records_bytes':len(canonical(data).encode()),'similarity_requests':self.sim_requests,
                'similarity_computations':self.sim_computations}
