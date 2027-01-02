"""Read-only query-time schema binding of admitted open facts.

No gold, target-tool identity or future events. All shortlisted tools are treated
independently. Only the common reader selects a tool. Source excerpts are not
validated arguments; nested values are left to the reader.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
from core.models import MISSING, text
from .slm_schema_binding import label, entity_anchor, DEFAULT_ENTITY, parts
from .slm_open_facts_v8 import canonical_role, WEAK
from .slm_retrieval_v7 import bm25

# Generic role families, independent of the benchmark registry and labels.
FAMILIES=(
    {'traveler','passenger','group size','party size','people','guest'},
    {'destination','arrival city','destination city','arrival location'},
    {'origin','departure city','origin city','departure location'},
    {'budget','spending limit','maximum price','price limit'},
    {'language','target language','output language'},
    {'timezone','time zone'},
    {'title','event title','event name'},
    {'date','calendar date'}, {'time','clock time'},
    {'email','email address'}, {'phone','phone number','telephone'},
    {'url','web address','website'}, {'color','colour'},
    {'identifier','id'}, {'location','city','place'},
)
FAMILIES=tuple(frozenset(canonical_role(x) for x in g) for g in FAMILIES)
OPPOSITES=(('origin','destination'),('departure','arrival'),('source','target'),
           ('start','end'),('minimum','maximum'),('min','max'),('sender','recipient'),
           ('from','to'),('buy','sell'),('pickup','dropoff'),('before','after'))
ROLE_MARGIN=.065
FACT_CAP=36
NOTE_CAP=12
NOTE_CHARS=4800
FACT_TEXT_CAP=12


def role_relation(attr,field):
    names={canonical_role(field.name),canonical_role(field.key)}-{''}
    if not attr or not names:return 'none'
    if attr in names:return 'exact'
    for g in FAMILIES:
        if attr in g and any(n in g for n in names):return 'alias'
    aw=set(attr.split());nw=set().union(*(set(n.split()) for n in names))
    if any((a in aw and b in nw) or (b in aw and a in nw) for a,b in OPPOSITES):return 'opposed'
    if aw&nw:return 'overlap'
    return 'none'


def read_value(m,provenance,t,f,relation):
    """Lossless scalar normalization only, checked against original root schema."""
    v=m.value;quote=provenance.get('quote');schema=f.schema
    if not isinstance(schema,dict):return MISSING
    # Enums must map uniquely to a literal canonical value.
    if 'enum' in schema:
        matches=[]
        for x in schema['enum']:
            if type(x) not in (str,int,float,bool):continue
            if type(x)==type(v) and x==v:matches.append(x)
            elif isinstance(x,str) and isinstance(quote,str) and x.casefold()==quote.casefold():matches.append(x)
        if len(matches)==1 and t.accepts(f,matches[0]):return matches[0]
        return MISSING
    if t.accepts(f,v):return v
    if isinstance(quote,str) and type(v) in (int,float) and relation in ('exact','alias','overlap'):
        # Literal numeric identifier representation only; no arbitrary stringify.
        field_role=canonical_role(f.name+' '+f.key)
        if set(field_role.split())&{'id','identifier','code','zip','postal','phone','number'} and t.accepts(f,quote):return quote
    return MISSING


class DelayedBinding:
    def __init__(self,memory,enc,catalog,top_k):
        self.mem=memory;self.enc=enc;self.top_k=top_k
        self.desc={(t.name,f.name):f'{label(f.name)} {label(f.key)} {f.description or ""}' for t in catalog for f in t.all_fields}
        self.tool_desc={t.name:f'{label(t.name)} {t.description or ""}' for t in catalog}
        enc.register_static([*self.desc.values(),*self.tool_desc.values()])

    def _validated(self,m,query,now):
        view=self.mem.views.get(m.key)
        if view is None or not self.mem.usable(m,now):return False
        f=view.all_fields[0]
        v,_=self.mem.engine.og.resolve(view,f,[m],query,self.mem.ctx,now,self.enc.similarity,self.mem.store._conflicts,[])
        return v is not MISSING

    def _entity(self,query,records):
        explicit=entity_anchor(query)
        if explicit:return explicit
        entities={parts(m.key)[1] for m in records}
        # No cross-entity bundle: when several identities exist, require an
        # explicit named anchor or use only unanchored facts.
        if DEFAULT_ENTITY in entities:return DEFAULT_ENTITY
        return next(iter(entities)) if len(entities)==1 else DEFAULT_ENTITY

    def _doc(self,m,p):
        if p.get('kind')=='note':return str(m.value)
        return f'{p.get("attribute", "value")}: {p.get("quote", m.value)}'

    def _rank(self,query,records):
        docs=[self._doc(m,p) for m,p in records]
        self.enc.prewarm([query,*docs]);lex=bm25(query,docs)
        # Semantic and lexical scores use identical encoders to v7. No gate
        # thresholds are tuned here; these are new retrieval heuristics.
        scored=[(.72*self.enc.similarity(query,d)+.28*l,m,p,d) for (m,p),d,l in zip(records,docs,lex)]
        return sorted(scored,key=lambda z:(-z[0],-z[1].timestamp,z[1].key))

    def _score(self,t,f,m,p,query):
        attr=p.get('attribute','');relation=role_relation(attr,f)
        if relation=='opposed':return None,'opposed role'
        v=read_value(m,p,t,f,relation)
        if v is MISSING:return None,'incompatible value/schema'
        field_text=self.desc[t.name,f.name]
        fact_text=self._doc(m,p)
        sem=self.enc.similarity(attr or 'value',field_text)
        contextual=self.enc.similarity(fact_text,field_text)
        explicit=p.get('strength')=='explicit'
        weak=attr in WEAK or attr in ('','value','text')
        # Do not let an arbitrary number or bare name acquire an unrelated slot.
        if relation=='exact' and (explicit or not weak):score=.97
        elif relation=='alias' and (explicit or not weak):score=.90
        elif relation in ('exact','alias') and attr not in ('','number','value','text','quantity') and sem>=.72:
            # Typed open mentions can be aligned late when the actual field role
            # agrees. Ambiguous roles still compete within each tool.
            score=.84 if relation=='exact' else .82
        elif relation=='overlap' and not weak and sem>=.65:score=.76+.12*sem
        elif isinstance(f.schema,dict) and 'enum' in f.schema and isinstance(v,str) and p.get('quote','').casefold()==v.casefold():
            # Query-time literal enum candidate. Still subject to per-tool
            # field/value competition and the original OG.
            score=.79+.06*contextual
        elif explicit and not weak and sem>=.88 and contextual>=.78:
            score=.68+.10*sem
        else:return None,'insufficient role evidence'
        if not explicit:score-=.025
        return {'fact':m,'value':v,'score':score,'relation':relation,'attribute':attr},None

    def _project(self,t,f,m,value,query,now):
        # The original synthetic fact is independently OG-validated above.
        # This ephemeral read view has the original fact identity and target
        # field schema. It is never inserted into memory or given to the reader
        # as a new tool. The root schema stays intact for local $ref validation.
        sf=replace(f,key=m.key)
        view=replace(t,fields=() if f.contextual else (sf,),context_fields=(sf,) if f.contextual else (),eligibility=None)
        vm=replace(m,value=value)
        v,_=self.mem.engine.og.resolve(view,sf,[vm],query,self.mem.ctx,now,self.enc.similarity,self.mem.store._conflicts,[])
        if v is MISSING or not t.accepts(f,v):return MISSING
        return v

    def _tool(self,t,query,ranked,now,audit):
        fields=[f for f in t.all_fields if 'user' in f.sources]
        # Exact-role facts are retained even if generic query retrieval ranks
        # them poorly. Remaining facts are retrieved with a bounded hybrid pool.
        pool=ranked[:max(FACT_CAP,self.top_k*3)]
        present={m.key for _,m,_,_ in pool}
        for row in ranked[len(pool):]:
            _,m,p,_=row
            if any(role_relation(p['attribute'],f) in ('exact','alias') for f in fields) and m.key not in present:
                pool.append(row);present.add(m.key)
        if not pool or not fields:return {},set()
        self.enc.prewarm([self.desc[t.name,f.name] for f in fields]+[p['attribute'] for _,m,p,d in pool]+[d for _,m,p,d in pool])
        per_fact=defaultdict(list);rejections=defaultdict(int)
        for _,m,p,_ in pool:
            for f in fields:
                cand,reason=self._score(t,f,m,p,query)
                if cand is None:rejections[reason]+=1;continue
                per_fact[m.key].append((cand,f))
        per_field=defaultdict(list)
        for k,options in per_fact.items():
            options.sort(key=lambda cf:(-cf[0]['score'],cf[1].name))
            # One stored value cannot silently supply two different arguments.
            # Competition is WITHIN each tool, never across different tools.
            if len(options)>1 and options[0][0]['score']-options[1][0]['score']<ROLE_MARGIN:
                audit.append({'gate':'late_binding','action':'Reject','tool':t.name,'key':k,'reason':'ambiguous field within tool'});continue
            c,f=options[0];per_field[f.name].append(c)
        args={};ctx={};used=set()
        for f in fields:
            cs=sorted(per_field[f.name],key=lambda c:(-c['score'],-c['fact'].timestamp,c['fact'].key))
            if not cs:continue
            best=cs[0]
            # Don't choose a newer value by recency when a contradictory value
            # has comparable independent role evidence. FG handles stable slots.
            if any((c['score']>=best['score']-ROLE_MARGIN or (best['relation'] in ('exact','alias') and c['relation'] in ('exact','alias'))) and text(c['value'])!=text(best['value']) for c in cs[1:]):
                audit.append({'gate':'late_binding','action':'Reject','tool':t.name,'field':f.name,'reason':'ambiguous compatible facts'});continue
            v=self._project(t,f,best['fact'],best['value'],query,now)
            if v is MISSING:
                audit.append({'gate':'OG','action':'Reject','tool':t.name,'field':f.name,'key':best['fact'].key,'reason':'target schema or original OG rejected'});continue
            (ctx if f.contextual else args)[f.name]=v;used.add(best['fact'].key)
            audit.append({'gate':'OG','action':'Admit','tool':t.name,'field':f.name,'key':best['fact'].key,
                'value':v,'binding_score':best['score'],'role_relation':best['relation'],'attribute':best['attribute']})
        audit.append({'gate':'late_binding','action':'Summary','tool':t.name,'pool_size':len(pool),'rejection_counts':dict(rejections),'admitted_fields':len(args)+len(ctx)})
        return {**({'argument_hints':args} if args else {}),**({'context_fields':ctx} if ctx else {})},used

    def retrieve(self,query,tools,now):
        audit=[]
        if not tools:return {},audit,[],[]
        records=self.mem.visible()
        usable=[m for m in records if self.mem.usable(m,now) and m.key in self.mem.provenance]
        entity=self._entity(query,usable)
        eligible=[(m,self.mem.provenance[m.key]) for m in usable if parts(m.key)[1]==entity and self._validated(m,query,now)]
        facts=[(m,p) for m,p in eligible if p.get('kind')=='open_fact'];notes=[(m,p) for m,p in eligible if p.get('kind')=='note']
        ranked=self._rank(query,facts);note_ranked=self._rank(query,notes)
        result={};used=set()
        for t in tools:
            h,ids=self._tool(t,query,ranked,now,audit)
            if h:result[t.name]=h;used.update(ids)
        # Expose bounded open facts with their literal source quotes. A fact that
        # wasn't uniquely aligned to a tool is evidence, NOT a parameter hint.
        # Do not expose full fact clauses, which can contain other stale values.
        evidence=[];fact_seen=set()
        for score,m,p,d in ranked:
            if len(evidence)>=min(FACT_TEXT_CAP,max(1,self.top_k)):break
            if m.key in used or score<.48 or d in fact_seen:continue
            fact_seen.add(d)
            evidence.append({'attribute':p['attribute'],'value':m.value,'quote':p.get('quote',''),
                'source_turn':p['turn'],'validation':'open_fact_not_bound_to_tool'})
        if evidence:result['__open_fact_evidence__']=evidence
        # Independently admitted, active supporting clauses. No ownership-
        # uncertain note can generate a structured hint. Bound context size.
        remaining=NOTE_CHARS;excerpts=[];seen=set()
        for score,m,p,d in note_ranked:
            if len(excerpts)>=min(NOTE_CAP,max(1,self.top_k)):break
            if score<.43 or d in seen or len(d)>remaining:continue
            seen.add(d);remaining-=len(d)
            excerpts.append({'text':d,'source_turn':p['turn'],'source_status':p.get('source_status','attributed_unbound'),
                'validation':'supporting_text_not_validated_arguments'})
        if excerpts:result['__supporting_source_excerpts__']=excerpts
        audit.append({'gate':'late_retrieval','action':'Summary','entity':entity,'eligible_facts':len(facts),'eligible_notes':len(notes),
                      'bound_facts':len(used),'returned_open_facts':len(evidence),'returned_notes':len(excerpts),'returned_note_characters':NOTE_CHARS-remaining})
        retrieved=[{'key':m.key,'value':m.value,'attribute':p['attribute']} for _,m,p,d in ranked if m.key in used or d in fact_seen]
        bound=[{'key':a['key'],'value':a['value'],'tool':a['tool'],'field':a['field']} for a in audit if a.get('gate')=='OG' and a.get('action')=='Admit']
        return result,audit,retrieved,bound
