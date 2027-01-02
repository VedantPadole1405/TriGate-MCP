"""Hierarchical output resolution with original OG and active-only hybrid snippets."""
from __future__ import annotations
from collections import Counter
from math import log
from core.models import MISSING, text
from .slm_schema_binding import label
from .slm_schema_binding import parts, DEFAULT_ENTITY, SHARED_FIELDS, entity_anchor, words


def bm25(query,docs):
    if not docs:return []
    terms=[Counter(words(d)) for d in docs]; lengths=[sum(t.values()) for t in terms]
    avg=sum(lengths)/len(lengths) or 1.; n=len(docs); q=set(words(query)); scores=[]
    for i,t in enumerate(terms):
        s=0.
        for term in q:
            df=sum(term in a for a in terms); idf=log(1+(n-df+.5)/(df+.5)); tf=t[term]
            s+=idf*(tf*2.2)/(tf+1.2*(.25+.75*lengths[i]/avg)) if tf else 0.
        scores.append(s)
    peak=max(scores,default=0.)
    return [s/peak if peak else 0. for s in scores]

class HierarchicalRetrieval:
    def __init__(self,memory,binder,enc,top_k):self.mem=memory;self.binder=binder;self.enc=enc;self.top_k=top_k

    def tier(self,key,field,domains,entity,explicit):
        d,e,k=parts(key)
        if k!=field.key:return None
        if not d:return 0
        if d in domains and e==entity:return 1
        # An explicitly anchored query must never borrow another entity's values.
        if d in domains and not explicit:return 2
        if k in SHARED_FIELDS and e==DEFAULT_ENTITY and entity==DEFAULT_ENTITY:return 3
        return None

    def resolve_field(self,t,f,records,query,now,audit,entity,explicit):
        tiers={i:[] for i in range(4)};domains=self.binder.tags[t.name]
        for m in records:
            tier=self.tier(m.key,f,domains,entity,explicit)
            if tier is not None:tiers[tier].append(m)
        # P0 -> P1 -> P2 -> P3. Unresolved conflict at a higher priority blocks fallback.
        for tier,ms in tiers.items():
            if not ms:continue
            if any(m.identity in self.mem.store._conflicts for m in ms):
                audit.append({'gate':'OG','tool':t.name,'field':f.name,'tier':tier,'action':'Reject','reason':'unresolved conflict at tier'});return MISSING,()
            values=[];ids=[]
            for m in ms:
                view,sf=self.binder.project(t,f,m.key); local=[]
                v,used=self.mem.engine.og.resolve(view,sf,[m],query,self.mem.ctx,now,self.enc.similarity,self.mem.store._conflicts,local)
                audit.extend({'gate':a.gate,'key':a.key,'action':a.action,'score':a.score,'reason':a.reason,'tier':tier,'tool':t.name,'field':f.name} for a in local)
                if v is not MISSING:values.append(v);ids.extend(used)
            if not values:continue
            if len({text(v) for v in values})!=1:
                audit.append({'gate':'OG','tool':t.name,'field':f.name,'tier':tier,'action':'Reject','reason':'multiple eligible values'});return MISSING,()
            # Distinct entity bundles are not merged on same-domain fallback.
            if tier==2 and len({parts(k)[1] for k,_ in ids})>1:
                audit.append({'gate':'OG','tool':t.name,'field':f.name,'tier':tier,'action':'Reject','reason':'multiple entities'});return MISSING,()
            audit.append({'gate':'OG','tool':t.name,'field':f.name,'tier':tier,'action':'Admit','keys':[k for k,_ in ids]})
            return values[0],tuple(ids)
        return MISSING,()

    def source_evidence(self,query,tools,active,now,selected_entities,audit,existing_docs):
        """Bounded, data-only evidence from active OG-validated records.

        A raw clause is not an argument hint and may contain unbound language.
        Every linked slot must still pass its original projected OG; stale or
        conflicting values must not be resurrected from the original clause.
        """
        if not tools:return []
        explicit=entity_anchor(query)
        domains={d for t in tools for d in self.binder.tags[t.name]}
        wanted={selected_entities[t.name] for t in tools}
        active_entities={parts(k)[1] for k in active if parts(k)[1]!=DEFAULT_ENTITY}
        def entity_ok(entity):
            if explicit:return entity==explicit
            if entity==DEFAULT_ENTITY:return True
            return entity in wanted and len(active_entities)==1
        def valid_link(link):
            k=link['key'];m=active.get(k)
            if m is None or m.timestamp!=link['timestamp'] or text(m.value)!=text(link['value']):return False
            if not entity_ok(parts(k)[1]):return False
            t=self.mem.views.get(k)
            if t is None or len(t.all_fields)!=1:return False
            f=t.all_fields[0]
            v,_=self.mem.engine.og.resolve(t,f,[m],query,self.mem.ctx,now,self.enc.similarity,self.mem.store._conflicts,[])
            return v is not MISSING
        pool=[];seen=set(existing_docs)
        for sid,s in self.mem.sources.items():
            if not entity_ok(s['entity']) or not all(valid_link(x) for x in s['links']):continue
            if s['text'] in seen:continue
            seen.add(s['text']);pool.append(dict(s,source_id=sid,kind='linked_clause'))
        # Source-only notes are independently admitted with a contextual field.
        # Domain is a relevance signal, not a hard veto for unanchored notes.
        for k,p in self.mem.provenance.items():
            if p['kind']!='note' or k not in active or not entity_ok(p['entity']):continue
            m=active[k]
            if not valid_link({'key':k,'value':m.value,'timestamp':p['timestamp']}):continue
            if p['snippet'] in seen:continue
            seen.add(p['snippet']);pool.append({'text':p['snippet'],'source_id':k,'turn':p['turn'],
                 'timestamp':p['timestamp'],'domain':p['domain'],'entity':p['entity'],'kind':'source_only',
                 'source_status':p.get('source_status','attributed_unbound')})
        docs=[s['text'] for s in pool]
        desc=list(dict.fromkeys(f'{label(t.name)} {t.description or ""}' for t in tools))
        self.enc.prewarm([query,*docs,*desc]);lex=bm25(query,docs)
        ranked=[]
        for s,l in zip(pool,lex):
            qsim=self.enc.similarity(query,s['text']);tsim=max((self.enc.similarity(d,s['text']) for d in desc),default=0.)
            domain_match=s['domain'] in domains
            # Rescaled cosine, not a probability. Development thresholds, frozen
            # independently of the target tool or benchmark gold.
            if not (qsim>=.72 or (l>0 and qsim>=.60) or (domain_match and tsim>=.78)):continue
            score=.55*qsim+.25*tsim+.15*l+.05*float(domain_match)
            ranked.append((score,s))
        ranked.sort(key=lambda x:(-x[0],-x[1]['timestamp'],x[1]['source_id']))
        out=[];remaining=3200
        for score,s in ranked:
            if len(out)>=min(8,self.top_k):break
            if len(s['text'])>remaining:continue
            out.append({'text':s['text'],'source_turn':s['turn'],'kind':s['kind'],
                        'source_status':s.get('source_status','linked_binding'),
                        'validation':'supporting_text_not_validated_arguments'})
            remaining-=len(s['text'])
        audit.append({'gate':'source','action':'Retrieve','eligible_sources':len(pool),
                      'relevant_sources':len(ranked),'returned_sources':len(out),'returned_characters':3200-remaining})
        return out

    def retrieve(self,query,tools,now):
        audit=[];hints={}; selected=set();selected_entities={};explicit=entity_anchor(query)
        records=self.mem.visible();active={m.key:m for m in records if m.active and self.mem.config.fresh(m,now) and m.identity not in self.mem.store._conflicts}
        for t in tools:
            domain=self.binder.tags[t.name][0]
            # Only infer the entity from history if the domain has exactly one known
            # active entity; otherwise require an explicit anchor or abstain.
            ents={parts(k)[1] for k in active if parts(k)[0]==domain and parts(k)[1]!=DEFAULT_ENTITY}
            entity=explicit or (next(iter(ents)) if len(ents)==1 else DEFAULT_ENTITY)
            anchored=explicit is not None or len(ents)>1 or entity!=DEFAULT_ENTITY
            selected_entities[t.name]=entity
            args={};ctx={};by_entity={};field_ids={}
            for f in t.all_fields:
                value,ids=self.resolve_field(t,f,records,query,now,audit,entity,anchored)
                if value is MISSING:continue
                (ctx if f.contextual else args)[f.name]=value
                field_ids[f.name]=ids
                # P0 and permitted cross-domain default fields are not entity-specific.
                by_entity[f.name]={parts(k)[1] for k,_ in ids if parts(k)[0] in self.binder.tags[t.name] and parts(k)[1]!=DEFAULT_ENTITY}
            bundle_entities=set().union(*by_entity.values()) if by_entity else set()
            if len(bundle_entities)>1:
                audit.append({'gate':'OG','tool':t.name,'action':'Reject','reason':'cross-entity argument bundle'});continue
            data={}
            if args:data['argument_hints']=args
            if ctx:data['context_fields']=ctx
            if data:hints[t.name]=data
            for ids in field_ids.values():selected.update(k for k,_ in ids)
        # Structured snippets only for facts selected by OG; notes pass OG independently
        # and must belong to the same domain/entity, not an unrelated record.
        eligible=[]
        domain_entities={(d,selected_entities[t.name]) for t in tools for d in self.binder.tags[t.name]}
        for k,p in self.mem.provenance.items():
            if k not in active or active[k].timestamp!=p['timestamp']:continue
            if p['kind']=='fact' and k not in selected:continue
            if p['kind']=='note':
                if (p['domain'],p['entity']) not in domain_entities:continue
                view=self.mem.views[k]; f=view.context_fields[0]
                v,_=self.mem.engine.og.resolve(view,f,[active[k]],query,self.mem.ctx,now,self.enc.similarity,self.mem.store._conflicts,[])
                if v is MISSING:continue
            eligible.append(p)
        docs=[p['snippet'] for p in eligible];lex=bm25(query,docs)
        self.enc.prewarm([query,*docs])
        ranked=sorted(zip(eligible,lex),key=lambda x:(-(.65*self.enc.similarity(query,x[0]['snippet'])+.35*x[1]),-x[0]['timestamp'],x[0]['key']))
        snippets=[{'text':p['snippet'],'key':p['key'],'source_turn':p['turn'],
                   **({'source_status':p.get('source_status','attributed_unbound'),
                       'validation':'supporting_text_not_validated_arguments'} if p['kind']=='note' else {})}
                  for p,_ in ranked[:min(6,self.top_k)]]
        # Keep the existing Phase 2 tool->argument_hints layout and a separate data-only
        # list, so no dynamic instructions or fake tool descriptions are introduced.
        result=dict(hints)
        if snippets:result['__active_source_snippets__']=snippets
        sources=self.source_evidence(query,tools,active,now,selected_entities,audit,[s['text'] for s in snippets])
        if sources:result['__supporting_source_excerpts__']=sources
        return result,audit
