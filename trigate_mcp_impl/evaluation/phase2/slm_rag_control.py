"""Controlled RAG-first source memory. Original IG/FG/OG on explicit projections.
The five nested arms differ only by enabled governance stages. No target/gold
access, no generative memory calls, and no structured argument claims.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from collections import defaultdict
import inspect, json, re, math
from core.models import Memory, Candidate, Context, Scope, Policy, Field, Tool, MISSING
from core.config import GateConfig
from core.orchestrator import TriGateEngine
from gates.input_gate import InputGate
from gates.output_gate import OutputGate
from memory.memory_store import MemoryStore
from .slm_encoders import EncoderSession, HYPOTHESES, progress
from .slm_extractor_v7 import classify_attribution
from .slm_retrieval import bm25
from .slm_rag_models import rag_models

ZERO = {'internal_input_tokens':0,'internal_output_tokens':0,'internal_model_calls':0}
ARMS = ('RAG-BGE','RAG-BGE+NLI','RAG-BGE+NLI+IG','RAG-BGE+NLI+IG+FG','TriGate-RAG')
CHUNK_CHARS = 1200
CONTEXT_CHARS = 8000
DENSE_WEIGHT = .65

@dataclass(frozen=True)
class Stages:
    nli: bool; ig: bool; fg: bool; og: bool

STAGES = {name:Stages(i>=1,i>=2,i>=3,i>=4) for i,name in enumerate(ARMS)}

def chunks(text):
    """Preserve every non-whitespace character in original order. Same for all arms.
    No sentence filtering, paraphrasing, tool-specific labels or query-aware writes.
    """
    if not isinstance(text,str): raise TypeError('Expected user text')
    pos=0
    while pos<len(text):
        end=min(len(text),pos+CHUNK_CHARS)
        if end<len(text):
            space=max(text.rfind(' ',pos,end),text.rfind('\n',pos,end),text.rfind('\t',pos,end))
            if space>pos: end=space+1
        chunk=text[pos:end].strip()
        if chunk:yield chunk
        pos=end

@dataclass(frozen=True)
class Slot:
    role:str; entity:str; value:str; negative:bool
    @property
    def key(self):
        return 'slot::'+sha256((self.entity+'\0'+self.role).encode()).hexdigest()[:24]

# Deliberately narrow, schema-independent literal slot recognition. If there is
# no stable identity, leave the chunk as text. Never invent a slot or value.
ENTITY = re.compile(r'^for\s+(?P<kind>project|account|trip|event|device|order|customer|workspace)\s+(?P<name>[\w-]+),\s*',re.I)
PREFIX = re.compile(r'^(?:(?:actually|correction)\s*[:,]?\s*)',re.I)
ROLE = r'(?P<role>[a-z][a-z0-9_ -]{0,47}?)'
ASSERT = re.compile(r'^(?:my|our)\s+'+ROLE+r'\s+(?:is|are|=)\s+(?P<value>.+)$',re.I)
BARE = re.compile(r'^'+ROLE+r'\s+(?:is|are|=)\s+(?P<value>.+)$',re.I)
CHANGE = re.compile(r'^(?:please\s+)?(?:change|update|set)\s+(?:my\s+|our\s+|the\s+)?'+ROLE+r'\s+to\s+(?P<value>.+)$',re.I)
AMBIG = re.compile(r'[,;\n!?]|\b(?:and|or|but|however|because|rather than|instead of|from|maybe|might|if|unless)\b',re.I)

def explicit_slot(chunk, attribution):
    if not attribution or not attribution.get('accepted'):return None
    s=chunk.strip().rstrip('.').strip(); entity='@case_default'
    e=ENTITY.match(s)
    if e:
        entity=e.group('kind').casefold()+':'+e.group('name')  # exact named entity, preserve identifier case
        s=s[e.end():]
    prefix=PREFIX.match(s)
    if prefix:s=s[prefix.end():]
    m=ASSERT.fullmatch(s) or CHANGE.fullmatch(s)
    if m is None and (prefix or e):m=BARE.fullmatch(s)
    if m is None:return None
    role=' '.join(m.group('role').casefold().replace('_',' ').split())
    value=m.group('value').strip(); negative=bool(re.match(r'^not\s+',value,re.I))
    if negative:value=re.sub(r'^not\s+','',value,flags=re.I)
    if not value or len(value)>160 or len(role.split())>5 or AMBIG.search(value) or AMBIG.search(role) or re.search(r'\.\s+\w',value):return None
    if role in {'it','this','that','one','thing'} or re.search(r'\b(?:not|never|no longer)\b',value,re.I):return None
    if value.casefold() in {'it','this','that','them','something','anything'}:return None
    return Slot(role,entity,value,negative)

def _jsonable(o):
    if isinstance(o,float) and not math.isfinite(o):return None
    if isinstance(o,dict):return {str(k):_jsonable(v) for k,v in o.items()}
    if isinstance(o,(list,tuple,set)):return [_jsonable(x) for x in o]
    return o

def source_view(key, description='User-supplied conversation evidence for a task'):
    field=Field('source_text',key,'Literal user conversation evidence',{'type':'string','minLength':1},frozenset({'user'}),True)
    return Tool('source_evidence',description,{'type':'object','properties':{}},(),(field,)),field

class RagControlBackend:
    def __init__(self,*,full_catalog,path,top_k,ig_threshold,arm='RAG-BGE',models=None):
        if arm not in STAGES or top_k<1:raise ValueError('Unknown arm or top_k')
        self.arm=arm;self.stages=STAGES[arm];self.top_k=top_k
        self.catalog={t.name:t for t in full_catalog}; self.tools=()
        if len(self.catalog)!=len(full_catalog):raise ValueError('Duplicate tool names')
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        model=models if models is not None else rag_models()
        if self.stages.nli and hasattr(model,'ensure_nli'):model.ensure_nli()
        self.enc=EncoderSession(model)
        self.sources=MemoryStore();self.slots=MemoryStore();self.meta={};self.links=defaultdict(list)
        uid=uuid4().hex; self.ctx=Context(uid,uid,uid,uid);self.scope=Scope(uid,uid,'persistent')
        self.policy=Policy(can_write=lambda m,c:c.matches(m.scope) and m.source=='user',
            can_read=lambda m,c:c.owns(m.scope),can_delete=lambda k,c:c.owns(k[1]),
            trusted=lambda m,f,c:m.source in f.sources,revoked=lambda m,c:False,
            can_disclose=lambda m,t,f,c:c.matches(m.scope) and m.source in f.sources)
        cfg={'rules_only':True,'theta_I':ig_threshold,'enable_IG':True,'enable_FG':True,'enable_OG':True,'rendering':'late_context'}
        if 'novelty_mode' in GateConfig.__dataclass_fields__:cfg['novelty_mode']='key_scope'
        self.config=GateConfig(**cfg)
        # Actual existing rule-only IG and FG. OG alone uses the original weighted
        # contextual score in the final arm; this is an explicitly declared variant.
        self.engine=TriGateEngine(self.enc.vector,self.policy,self.config,self.slots)
        self.ig=self.engine.ig
        self.og_config=replace(self.config,rules_only=False)
        self.og=OutputGate(self.og_config,self.policy)
        self.turn=0;self.closed=False;self.last_audit={}
        self.metadata={'arm':arm,'stages':asdict(self.stages),'top_k':top_k,'chunk_chars':CHUNK_CHARS,'context_chars':CONTEXT_CHARS,
            'rank_weights':{'bge':DENSE_WEIGHT,'bm25':1-DENSE_WEIGHT},'gate_config':_jsonable(asdict(self.config)),
            'weighted_og_config':_jsonable(asdict(self.og_config)),'models':model.metadata() if hasattr(model,'metadata') else {'mock':True},
            'nli_hypotheses':HYPOTHESES,'slot_policy':'narrow explicit single-slot clauses; no inferred entity linkage; unresolved conflicts blocked; unrecognized text remains raw',
            'context_policy':'same chronological list of literal chunks for all arms; no argument hints; no generation',
            'source_hashes':{name:sha256(Path(inspect.getfile(type(obj))).read_bytes()).hexdigest() for name,obj in [('ig',self.ig),('fg',self.engine.fg),('og',self.og),('engine',self.engine)]}}
        (self.path/'rag_control_metadata.json').write_text(json.dumps(self.metadata,indent=2),encoding='utf-8')
    def _open(self):
        if self.closed:raise RuntimeError('Closed backend')
    def set_tools(self,tools):
        self._open();names=[t.name for t in tools]
        if len(set(names))!=len(names) or not set(names)<=self.catalog.keys():raise ValueError('Unknown or duplicate tool')
        self.tools=tuple(self.catalog[n] for n in names)
    def _deactivate(self, ids):
        for sid in ids:
            old=self.sources._records.get((sid,self.scope))
            if old is not None and old.active:self.sources._put(replace(old,active=False))
    def _reconcile(self,slot,source,attr,now,audit):
        if slot is None:return
        key=slot.key;identity=(key,self.scope);old=self.slots._records.get(identity)
        view,_=source_view(key,'Literal attribute '+slot.role)
        if slot.negative:
            # Only exact matching literal retraction, no blanket deletion.
            if old is not None and old.value==slot.value and self.policy.can_delete(identity,self.ctx):
                decision=self.engine.fg.decide(old,None,(view,),self.ctx,now,self.slots,set(),delete=True)
                audit.append(asdict(decision));self.engine._apply_fg(old,None,decision,now,self.ctx,set())
                if decision.action=='Delete':self._deactivate(self.links.pop(key,[])+[source.key])
            return
        candidate=Candidate(Memory(key,slot.value,self.scope,now,source.confidence,'user'),
                            'correction' if attr.get('correction') else 'new',True)
        if old is None:
            self.slots._put(candidate.memory);self.links[key].append(source.key);return
        decision=self.engine.fg.decide(old,candidate,(view,),self.ctx,now,self.slots,set())
        audit.append(asdict(decision));self.engine._apply_fg(old,candidate,decision,now,self.ctx,set())
        if decision.action in ('Replace','Refresh'):
            if decision.action=='Replace':self._deactivate(self.links[key]);self.links[key]=[]
            self.links[key].append(source.key)
        elif decision.action=='Deactivate':
            self.links[key].append(source.key);self._deactivate(self.links[key])
        elif decision.action=='Retain' and old.active and identity not in self.slots._conflicts and old.value==slot.value:
            self.links[key].append(source.key)
        else:
            # Conservative: never let a contradictory linked source bypass FG.
            self._deactivate([source.key]);self.links[key].append(source.key)
    def add(self,msg,now):
        self._open();self.turn+=1;start=perf_counter();entries=[];gates=[]
        for i,chunk in enumerate(chunks(msg)):
            key=f'source::{self.turn:08d}:{i:04d}'
            e={'clause':chunk,'source_id':key,'turn':self.turn,'nli':None,'decision':'raw','ig_admitted':False}
            attr={};confidence=1.
            if self.stages.nli:
                probs=self.enc.nli(chunk);attr=classify_attribution(chunk,probs)
                e.update(nli=probs,attribution=attr,decision='accepted_nli' if attr['accepted'] else 'reject_attribution')
                if not attr['accepted']:entries.append(e);continue
                confidence=float(probs['self'])
            source=Memory(key,chunk,self.scope,now,confidence,'user')
            if self.stages.ig:
                view,_=source_view(key)
                d=self.ig.decide(Candidate(source,'new',True),chunk,(view,),self.sources.snapshot(self.ctx,self.policy),self.ctx,now,self.enc.similarity,set())
                gates.append(asdict(d))
                if d.action!='Insert':e['decision']='reject_ig';entries.append(e);continue
            # Both arms use the same immutable text and append-only source ID;
            # FG operates only on the separately recognized stable slot identity.
            self.sources._put(source); e['ig_admitted']=True
            self.meta[key]={'turn':self.turn,'chunk':i}
            slot=explicit_slot(chunk,attr) if self.stages.fg else None
            if slot:
                e['slot']={'key':slot.key,'role':slot.role,'entity':slot.entity,'negative':slot.negative}
                self._reconcile(slot,source,attr,now,gates)
            entries.append(e)
            # Embeddings for retained chunks are paid at ingestion in all arms.
            self.enc.prewarm([chunk])
        self.last_audit={'rag_chunks':entries,'gate_audit':gates,'encoder_metrics':self.enc.metrics(),
                         'memory_path_wall_ms':(perf_counter()-start)*1000}
        progress(f'{self.arm} write {self.turn}: {(perf_counter()-start)*1000:.0f} ms')
        return dict(ZERO)
    def retrieve(self,query,now):
        self._open();start=perf_counter();audit=[]
        active=[m for m in self.sources.snapshot(self.ctx,self.policy) if m.active and self.config.fresh(m,now)]
        docs=[m.value for m in active]; self.enc.prewarm([query,*docs])
        lex=bm25(query,docs)
        ranked=sorted(zip(active,lex),key=lambda x:(-(DENSE_WEIGHT*self.enc.similarity(query,x[0].value)+(1-DENSE_WEIGHT)*x[1]),-x[0].timestamp,x[0].key))
        chosen=[];used=0;eligible=[]
        desc='Evidence relevant to routed tools: '+'; '.join(f'{t.name} {t.description[:160]}' for t in self.tools) if self.tools else 'User conversation evidence for the current query'
        for m,_ in ranked:
            if self.stages.og:
                view,field=source_view(m.key,desc)
                v,_=self.og.resolve(view,field,[m],query,self.ctx,now,self.enc.similarity,self.sources._conflicts,local:=[])
                audit.extend(asdict(a) for a in local)
                if v is MISSING:continue
            eligible.append(m.key)
            if len(chosen)>=self.top_k or used+len(m.value)>CONTEXT_CHARS:continue
            chosen.append(m);used+=len(m.value)
            # No need to score remaining chunks after filling the fixed budget.
            if len(chosen)>=self.top_k:break
        chosen.sort(key=lambda m:(m.timestamp,m.key));context=[m.value for m in chosen]
        self.last_audit={'gate_audit':audit,'active_sources':[m.value for m in active],
            'ranked_source_ids':[m.key for m,_ in ranked],'eligible_source_ids_examined':eligible,
            'retrieved_source_ids':[m.key for m in chosen],'retrieved_context':context,
            'encoder_metrics':self.enc.metrics(),'memory_path_wall_ms':(perf_counter()-start)*1000}
        return context,dict(ZERO)
    def snapshot(self):
        self._open(); sources=self.sources.snapshot(self.ctx,self.policy);slots=self.slots.snapshot(self.ctx,self.policy)
        payload={'sources':[asdict(m) for m in sources],'source_metadata':self.meta,'slots':[asdict(m) for m in slots],
                 'links':dict(self.links),'conflicts':[(k,asdict(s)) for k,s in self.slots._conflicts]}
        return {'stored_records':len(sources)+len(slots),'active_records':sum(m.active for m in sources)+sum(m.active for m in slots),
                'serialized_records_bytes':len(json.dumps(_jsonable(payload),ensure_ascii=False,separators=(',',':')).encode()),
                'source_records':len(sources),'slot_records':len(slots),**self.enc.metrics()}
    def close(self):
        if not self.closed:
            (self.path/'rag_control_metrics.json').write_text(json.dumps(self.snapshot(),indent=2),encoding='utf-8')
            self.enc.clear();self.sources._records.clear();self.slots._records.clear();self.slots._conflicts.clear();self.links.clear();self.meta.clear();self.closed=True
