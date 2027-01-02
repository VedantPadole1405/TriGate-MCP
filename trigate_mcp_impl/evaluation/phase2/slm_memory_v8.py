"""Open-fact memory: use existing IG/FG with synthetic contextual fact schemas.
Actual MCP schemas are never used to admit or reconcile facts.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from copy import deepcopy
import json
from core.models import Candidate, Field, Memory, Tool, text, MISSING
from .slm_memory_v7 import ScopedMemory, jsonable
from .slm_schema_binding import DEFAULT_ENTITY, parts
from .slm_open_facts_v8 import clauses, OpenFact, CORRECTION_FAMILIES


def type_schema(v):
    typ={bool:'boolean',int:'integer',float:'number',str:'string'}.get(type(v))
    if typ is None:raise TypeError('Open-fact v8 supports literal scalar values only')
    return {'type':typ}


class OpenMemory(ScopedMemory):
    def __init__(self,catalog,enc,ig_threshold):
        from types import SimpleNamespace
        # Inherited IG/FG helper accepts a catalog holder; empty by design.
        super().__init__(SimpleNamespace(catalog=()),enc,ig_threshold)
        self.blocked=set()  # conservative read quarantine, not an FG decision

    def _fact_view(self,f):
        field=Field('fact',f.key,f.attribute,type_schema(f.value),frozenset({'user'}),True)
        return Tool('open_fact',f'User fact about {f.attribute}',{'type':'object','properties':{}},(),(field,))

    def usable(self,m,now):
        return m.active and self.config.fresh(m,now) and m.identity not in self.store._conflicts and m.key not in self.blocked

    def _retire_notes(self,now,audit,reason,entity=None):
        for m in self.visible():
            if (entity is None or parts(m.key)[1]==entity) and self.provenance.get(m.key,{}).get('kind')=='note':self._delete_authorized(m,now,audit,reason)

    def _retire_weak(self,entity,now,audit):
        for m in self._scope_facts(entity):
            if self.provenance.get(m.key,{}).get('strength')!='explicit':
                self._delete_authorized(m,now,audit,'weak mention retired on correction/retraction; no stable role')
                self.blocked.discard(m.key)

    def _entity_blocked(self,entity):
        return any(parts(k)[1]==entity for k in self.blocked) or any(parts(k)[1]==entity for k,_ in self.store._conflicts)

    def _scope_facts(self,entity):
        return [m for m in self.visible() if parts(m.key)[1]==entity and self.provenance.get(m.key,{}).get('kind')=='open_fact']

    def _resolve_correction(self,f,prior,preferred):
        # Exact explicit role wins. For an anaphor, use one uniquely compatible
        # recent slot; never assume the target from a future tool schema.
        matches=[m for m in prior if m.key==f.key]
        if matches:return f
        if f.identity_strength=='explicit':
            synonyms=set().union(*(g for g in CORRECTION_FAMILIES if f.attribute in g))
            aliases=[m for m in prior if self.provenance.get(m.key,{}).get('attribute') in synonyms and self.provenance.get(m.key,{}).get('strength')=='explicit']
            if len(aliases)>1:return None
            if aliases:return replace(f,attribute=self.provenance[aliases[0].key]['attribute'])
            return f
        pool=[m for m in prior if (m.active or m.identity in self.store._conflicts or m.key in self.blocked)
              and self.provenance.get(m.key,{}).get('strength')=='explicit'
              and (type(m.value)==type(f.value) or type(m.value) in (int,float) and type(f.value) in (int,float))]
        if preferred:pool=[m for m in pool if m.key in preferred]
        else:
            latest=max((m.timestamp for m in pool),default=None);pool=[m for m in pool if m.timestamp==latest]
        if len(pool)!=1:return None
        return replace(f,attribute=self.provenance[pool[0].key]['attribute'],entity=parts(pool[0].key)[1],identity_strength='explicit')

    def _write_fact(self,f,clause,now,audit):
        prior=self.views.get(f.key);view=self._fact_view(f);self.views[f.key]=view
        m=Memory(f.key,f.value,self.scope,now,f.confidence,'user')
        admitted=self._apply(Candidate(m,f.evidence,True),clause,view,now,audit)
        if admitted:
            self.provenance[f.key]={'kind':'open_fact','key':f.key,'domain':'open','entity':f.entity,
                'attribute':f.attribute,'strength':f.identity_strength,'quote':f.quote,'span_start':f.start,'span_end':f.end,
                'turn':self.turn,'timestamp':now,'source_status':'attributed_fact'}
            if f.evidence=='correction':self.blocked.discard(f.key)
        elif m.identity not in self.store._records:
            if prior is None:self.views.pop(f.key,None)
            else:self.views[f.key]=prior
        elif prior is not None:self.views[f.key]=prior
        if not admitted and m.identity in self.store._records and text(self.store._records[m.identity].value)!=text(m.value):
            self.blocked.add(f.key)
            audit.append({'gate':'lifecycle_guard','action':'Quarantine','keys':[f.key],'reason':'contrary proposal not admitted'})
        return admitted

    def ingest_message(self,message,now):
        audit=[];attributes=[];self.turn+=1;preferred=()
        with self.store._lock:
            old=deepcopy((self.store._records,self.store._reuse,self.store._last_reuse,self.store._conflicts,self.store.revision,self.provenance,self.views,self.blocked))
            try:
                for clause,contrast,entity,a,status,facts,p in clauses(message,self.enc):
                    row={'clause':clause,'nli':p,'attribution_policy':a,'correction':a['correction'],'negated':a['negated'],
                         'proposals':[],'rejected':[],'source_status':status}
                    if not a['accepted']:
                        if status and not self._entity_blocked(entity):
                            ok=self._note(clause,'open',entity,now,audit,status)
                            row.update(decision='source_only',note=ok)
                        else:row['decision']='reject_attribution'
                        attributes.append(row);preferred=();continue
                    prior=self._scope_facts(entity)
                    if a['correction'] or a['negated']:
                        self._retire_notes(now,audit,'open-fact correction/negation invalidates source text',entity)
                        self._retire_weak(entity,now,audit)
                        prior=self._scope_facts(entity)
                    if a['negated']:
                        # Quarantine exact matches immediately. Keep record for
                        # possible following "but ..." correction; OG never sees it.
                        hits=[m.key for m in prior if any(text(m.value)==text(f.value) and
                            (f.identity_strength!='explicit' or f.key==m.key) for f in facts)]
                        if not hits:hits=[m.key for m in prior]  # unresolved negation: fail closed
                        self.blocked.update(hits);preferred=tuple(hits)
                        row.update(decision='reject_negated',quarantined_keys=hits)
                        audit.append({'gate':'lifecycle_guard','action':'Quarantine','keys':hits,'reason':'negated or unresolved retraction'})
                        attributes.append(row);continue
                    groups={}
                    for f in facts:
                        if a['correction']:
                            f=self._resolve_correction(f,prior,preferred if contrast else ())
                            if f is None:row['rejected'].append({'reason':'unresolved correction target'});continue
                        groups.setdefault(f.key,[]).append(f)
                    good=[]
                    for k,fs in groups.items():
                        if len({text(f.value) for f in fs})>1:
                            self.blocked.add(k);row['rejected'].append({'key':k,'reason':'multiple distinct values in open slot'});continue
                        good.append(max(fs,key=lambda f:f.confidence))
                    for f in good:
                        row['proposals'].append({'key':f.key,**asdict(f)})
                        ok=self._write_fact(f,clause,now,audit)
                        if not ok and a['correction']:self.blocked.add(f.key)
                    # Explicit correction that fails to resolve cannot leave old
                    # same-entity values available as if nothing happened.
                    if a['correction'] and (not good or row['rejected']):
                        self.blocked.update(m.key for m in prior if m.key not in {f.key for f in good})
                    # Raw admitted evidence is independently IG-governed. Never
                    # retain correction/retraction clauses containing stale values.
                    if status and not a['correction'] and not row['rejected'] and not self._entity_blocked(entity):
                        row['note']=self._note(clause,'open',entity,now,audit,status)
                    row['decision']='propose';attributes.append(row);preferred=()
                for m in self.visible():
                    d=self.engine.fg.decide(m,None,self.full_views(),self.ctx,now,self.store,set())
                    self.engine._apply_fg(m,None,d,now,self.ctx,set());audit.append(asdict(d))
                affected={parts(k)[1] for k in self.blocked}|{parts(k)[1] for k,_ in self.store._conflicts}
                for ent in affected:
                    self._retire_notes(now,audit,'source text suppressed on unresolved fact conflict',ent)
                    self._retire_weak(ent,now,audit)
                # Remove stale provenance text for unavailable facts, keeping role
                # identity for future explicit corrections (no stale raw content).
                for m in self.visible():
                    if not self.usable(m,now):
                        p=self.provenance.get(m.key)
                        if p and p.get('kind')=='open_fact':
                            p.pop('clause',None);p.pop('quote',None)
                return attributes,audit
            except BaseException:
                (self.store._records,self.store._reuse,self.store._last_reuse,self.store._conflicts,self.store.revision,self.provenance,self.views,self.blocked)=old
                self.turn-=1;raise

    def snapshot(self):
        snap=super().snapshot()
        extra={'quarantined_keys':sorted(self.blocked)}
        snap['serialized_records_bytes']+=len(json.dumps(extra,separators=(',',':')).encode())
        snap['quarantined_records']=sum(m.key in self.blocked for m in self.visible())
        snap['active_records']=sum(m.active and m.key not in self.blocked and m.identity not in self.store._conflicts for m in self.visible())
        return snap

    def clear(self):
        super().clear();self.blocked.clear()
