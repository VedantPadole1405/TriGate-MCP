"""Scoped memory using the installed original TriGate IG, FG and OG.
No replacement gate equations. Case-local in-memory store; not production auth.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from copy import deepcopy
from collections import defaultdict
from hashlib import sha256
from uuid import uuid4
from pathlib import Path
import json
import math
from core.models import Candidate, Context, Field, Memory, Policy, Scope, Tool, MISSING, text
from core.config import GateConfig
from core.orchestrator import TriGateEngine
from memory.memory_store import MemoryStore
from .slm_schema_binding import scoped, parts, DEFAULT_ENTITY
from .slm_extractor_v7 import UPDATE_CUE


def jsonable(o):
    if isinstance(o,float) and not math.isfinite(o):return None
    if isinstance(o,dict):return {str(k):jsonable(v) for k,v in o.items()}
    if isinstance(o,(tuple,list,set)):return [jsonable(v) for v in o]
    return o

class ScopedMemory:
    def __init__(self,binder,enc,ig_threshold):
        self.binder=binder;self.enc=enc; self.store=MemoryStore()
        uid=uuid4().hex;self.ctx=Context(uid,uid,uid,uid);self.scope=Scope(uid,uid,'persistent')
        self.policy=Policy(can_write=lambda m,c:c.matches(m.scope) and m.source=='user',
            can_read=lambda m,c:c.owns(m.scope),can_delete=lambda identity,c:c.owns(identity[1]),
            trusted=lambda m,f,c:m.source in f.sources,revoked=lambda m,c:False,
            can_disclose=lambda m,t,f,c:c.matches(m.scope) and m.source in f.sources)
        cfg={'rules_only':True,'theta_I':ig_threshold,'enable_IG':True,'enable_FG':True,'enable_OG':True,'rendering':'late_context'}
        if 'novelty_mode' in GateConfig.__dataclass_fields__:cfg['novelty_mode']='key_scope'
        self.config=GateConfig(**cfg)
        self.engine=TriGateEngine(enc.vector,self.policy,self.config,self.store)
        self.provenance={}; self.views={}; self.entity_by_domain={}; self.sources={}
        self.turn=0

    def visible(self):return self.store.snapshot(self.ctx,self.policy)
    def full_views(self):
        # Schema lifecycle consults authoritative stored projections plus full current catalog.
        # Never treat transient shortlist disappearance as a schema change.
        return tuple(self.binder.catalog)+tuple(self.views.values())
    def _apply(self,candidate,intent,view,now,audit):
        m=candidate.memory
        self.enc.prewarm([intent,m.semantic_text,view.semantic_text,*[f.semantic_text for f in view.all_fields]])
        d=self.engine.ig.decide(candidate,intent,(view,),self.visible(),self.ctx,now,self.enc.similarity,set())
        audit.append(asdict(d))
        if d.action=='Insert':
            if m.identity in self.store._records:raise RuntimeError('Attempt to overwrite an existing memory without FG')
            self.store._put(m)
            return True
        if d.action=='Reconcile':
            old=self.store._records[m.identity]
            fd=self.engine.fg.decide(old,candidate,self.full_views(),self.ctx,now,self.store,set())
            self.engine._apply_fg(old,candidate,fd,now,self.ctx,set());audit.append(asdict(fd))
            return fd.action in ('Replace','Refresh')
        return False

    def _delete_authorized(self,m,now,audit,reason):
        if not self.policy.can_delete(m.identity,self.ctx):return
        d=self.engine.fg.decide(m,None,self.full_views(),self.ctx,now,self.store,set(),delete=True)
        self.engine._apply_fg(m,None,d,now,self.ctx,set())
        if d.action=='Delete':
            self.provenance.pop(m.key,None);self.views.pop(m.key,None)
        audit.append({**asdict(d),'source_reason':reason})

    def _note(self,clause,domain,entity,now,audit,source_status):
        # Preserve only clean user-attributed clauses that lack a structured span.
        # Synthetic context field never enters executable tool schemas.
        key=scoped(domain,entity,'user_note_'+sha256(clause.encode()).hexdigest()[:16])
        f=Field('user_note',key,'User supplied contextual evidence; ownership and tool arguments may be unverified',{'type':'string'},frozenset({'user'}),True)
        t=Tool('user_note',f'{domain} user supplied contextual evidence',{'type':'object','properties':{}},(),(f,))
        self.views[key]=t
        m=Memory(key,clause,self.scope,now,.60 if source_status=='ownership_uncertain' else .80,'user')
        accepted=self._apply(Candidate(m,'new',True),clause,t,now,audit)
        if accepted:self.provenance[key]={'quote':clause,'snippet':clause,'turn':self.turn,'timestamp':now,'domain':domain,'entity':entity,'kind':'note','key':key,'source_status':source_status}
        else:
            if m.identity not in self.store._records:self.views.pop(key,None)
        return accepted

    def ingest(self,batches,now):
        audit=[];self.turn+=1
        with self.store._lock:
            old=deepcopy((self.store._records,self.store._reuse,self.store._last_reuse,self.store._conflicts,self.store.revision,self.provenance,self.views,self.entity_by_domain,self.sources))
            try:
                for clause_index,(clause,domain,entity,bindings,note_ok,correction,negated,rejected) in enumerate(batches):
                    ent=entity or self.entity_by_domain.get(domain,DEFAULT_ENTITY)
                    # Raw clauses can mention several slots and cannot be safely
                    # partially rewritten. Conservatively retire source-only evidence
                    # across the case on any accepted correction/negation. Original
                    # structured FG and its reconciliation policy remain unchanged.
                    if correction or negated:
                        self.sources.clear()
                        for m in self.visible():
                            if parts(m.key)[2].startswith('user_note_') and self.policy.can_delete(m.identity,self.ctx):
                                self._delete_authorized(m,now,audit,'conservative source-only invalidation on correction')
                    accepted_links=[]
                    for b in bindings:
                        if negated and not correction:
                            old_record=self.store._records.get((b.key,self.scope))
                            if old_record is not None and old_record.active and text(old_record.value)==text(b.value):
                                self._delete_authorized(old_record,now,audit,'explicit literal negation')
                            continue
                        view,_=self.binder.project(b.tool,b.field,b.key)
                        prior_view=self.views.get(b.key);self.views[b.key]=view
                        m=Memory(b.key,b.value,self.scope,now,b.score,'user')
                        accepted=self._apply(Candidate(m,b.evidence,True),clause,view,now,audit)
                        if accepted:
                            # Store only the exact supported span for structured records.
                            # Old values and unrelated text cannot leak through snippets.
                            self.provenance[b.key]={'quote':b.quote,'snippet':f'{b.field.name}: {b.quote}', 'turn':self.turn,'timestamp':now,'domain':b.domain,'entity':b.entity,'kind':'fact','key':b.key}
                            accepted_links.append({'key':b.key,'value':deepcopy(b.value),'timestamp':now})
                            if entity:self.entity_by_domain[b.domain]=entity
                        elif m.identity not in self.store._records:
                            if prior_view is None:self.views.pop(b.key,None)
                            else:self.views[b.key]=prior_view
                    if note_ok:self._note(clause,domain,ent,now,audit,note_ok)
                    # Never preserve a rejected structured proposal via the raw lane.
                    # Require all proposed links to have been admitted or reconciled.
                    # A source-only note (above) is separately IG-governed evidence.
                    if (bindings and len(accepted_links)==len(bindings)
                        and all(r.get('reason') in ('no schema-compatible binding','ambiguous field binding') for r in rejected)
                        and not correction and not negated and not UPDATE_CUE.search(clause) and len(clause)<=1600):
                        source_id=f'{self.turn}:{clause_index}'
                        self.sources[source_id]={'text':clause,'links':accepted_links,'turn':self.turn,
                                                 'timestamp':now,'domain':domain,'entity':ent,
                                                 'source_status':'partial_binding' if rejected else 'linked_binding'}
                        audit.append({'gate':'source','action':'Retain','source_id':source_id,
                                      'linked_keys':[link['key'] for link in accepted_links],
                                      'source_status':'partial_binding' if rejected else 'linked_binding'})
                for m in self.visible():
                    d=self.engine.fg.decide(m,None,self.full_views(),self.ctx,now,self.store,set())
                    self.engine._apply_fg(m,None,d,now,self.ctx,set());audit.append(asdict(d))
                # An unresolved structured conflict is evidence of possible stale
                # source-only text. Suppress raw evidence until independently rebuilt.
                if self.store._conflicts:
                    self.sources.clear()
                    for m in self.visible():
                        if parts(m.key)[2].startswith('user_note_'):
                            self._delete_authorized(m,now,audit,'source-only invalidation on unresolved conflict')
                # Inactive/removed records may remain as lifecycle metadata, but never
                # leave old raw source snippets reachable by the reader.
                current={m.key:m for m in self.visible() if m.active and self.config.fresh(m,now) and m.identity not in self.store._conflicts}
                self.provenance={k:p for k,p in self.provenance.items() if k in current and current[k].timestamp==p['timestamp']}
                self.sources={sid:s for sid,s in self.sources.items()
                    if all(link['key'] in current and current[link['key']].timestamp==link['timestamp']
                           and text(current[link['key']].value)==text(link['value']) for link in s['links'])}
                return audit
            except Exception:
                (self.store._records,self.store._reuse,self.store._last_reuse,self.store._conflicts,self.store.revision,self.provenance,self.views,self.entity_by_domain,self.sources)=old
                self.turn-=1;raise

    def snapshot(self):
        records=self.visible()
        payload={'records':[asdict(m) for m in records], 'conflicts':sorted(k for k,_ in self.store._conflicts),'provenance':self.provenance,'entity_by_domain':self.entity_by_domain,
                 'schema_projection_keys':sorted(self.views),'source_evidence':self.sources}
        return {'stored_records':len(records),'serialized_records_bytes':len(json.dumps(jsonable(payload),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')),
                'active_records':sum(m.active for m in records),'linked_source_records':len(self.sources),
                'source_only_records':sum(parts(m.key)[2].startswith('user_note_') for m in records),**self.enc.metrics()}

    def clear(self):
        self.store._records.clear();self.store._conflicts.clear();self.store._reuse.clear();self.store._last_reuse.clear();self.views.clear();self.provenance.clear();self.entity_by_domain.clear();self.sources.clear();self.enc.clear()
