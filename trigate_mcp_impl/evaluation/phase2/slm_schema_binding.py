"""Zero-shot domain tags, scoped keys, schema projections and conservative binding."""
from __future__ import annotations
from dataclasses import dataclass, replace
import re
import hashlib
from .slm_encoders import progress
from core.models import Field, Tool, text

# Reconstructed twelve domain prototypes; freeze these before evaluation.
DOMAINS = {
 'travel':'travel trip flight hotel accommodation transport itinerary booking tourism',
 'finance':'banking payment money currency investment purchase invoice finance account',
 'commerce':'shopping product catalog order shipment retail inventory price',
 'calendar':'calendar event appointment date schedule reminder meeting task planning',
 'communication':'email message contact phone chat communication notification',
 'health':'health fitness medical exercise diet nutrition wellness',
 'work':'work business project document file spreadsheet collaboration employment',
 'technology':'software programming computer code repository infrastructure API technical',
 'education':'education learning course school study research academic',
 'media':'music video movie book entertainment game art news',
 'location':'maps address weather geolocation directions local place geographic data',
 'utility':'general utility calculations measurement conversion translation language miscellaneous',
}
DEFAULT_ENTITY='@default'
SHARED_FIELDS=frozenset({'language','locale','timezone','time_zone','currency','unit_system','measurement_system'})

def words(s): return re.findall(r'[a-z0-9]+',str(s).lower())
def label(s): return ' '.join(words(re.sub(r'([a-z])([A-Z])',r'\1 \2',str(s))))
def safe_part(s):
    s=label(s).replace(' ','_')
    return s[:90] or '@default'
def scoped(domain,entity,key): return f'{domain}::{entity}::{key}'
def parts(k):
    p=k.split('::',2)
    return tuple(p) if len(p)==3 else ('',DEFAULT_ENTITY,k)

def entity_anchor(text_value):
    # Only explicit named subjects, not all named entities (e.g. a destination).
    # Hash the literal span to preserve identity without embedding it in canonical keys.
    m=re.search(r'\b(?:project|account|device|trip|event|order|profile|workspace|vehicle|sensor|customer)\s+(?:named\s+|called\s+)?["\']?([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z][A-Za-z0-9_-]*){0,2}|[A-Za-z]*\d[A-Za-z0-9_-]*)',text_value)
    if not m: return None
    return safe_part(m.group(1))+'_'+hashlib.sha256(m.group(1).casefold().encode()).hexdigest()[:8]

@dataclass(frozen=True)
class Binding:
    tool: object
    field: object
    domain: str
    key: str
    value: object
    quote: str
    score: float
    start: int
    end: int
    evidence: str
    entity: str

class SchemaBinder:
    def __init__(self,catalog,enc):
        self.catalog=tuple(catalog);self.enc=enc
        self.tags={};self.by_name={t.name:t for t in catalog}
        self.descriptors={}
        static=list(DOMAINS.values())
        domain_desc={}
        for t in catalog:
            desc=f'{label(t.name)} {t.description or ""}'
            domain_desc[t.name]=desc
            static.extend([desc,t.semantic_text])
            for f in t.all_fields:
                d=f'{label(f.name)} {label(f.key)} {f.description or ""}'
                self.descriptors[t.name,f.name]=d
                static.extend([d,f.semantic_text])
        # Register the same public schema strings, but embed fields and full
        # tool semantic texts only when the saved route actually needs them.
        enc.register_static(static)
        cache=getattr(enc.models,'static_domain_tags',None)
        cache_key=(tuple(DOMAINS.items()),tuple(domain_desc.items()))
        if cache is not None and cache_key in cache:
            self.tags=dict(cache[cache_key])
            progress(f'Reused domain classification for {len(catalog)} tools')
        else:
            progress(f'Classifying {len(catalog)} tools (first use of registry)')
            enc.prewarm([*DOMAINS.values(),*domain_desc.values()],static=True)
            for t in catalog:
                d=domain_desc[t.name]
                ranked=sorted(DOMAINS,key=lambda tag:(-enc.similarity(d,DOMAINS[tag]),tag))
                first,second=ranked[:2];self.tags[t.name]=(first,second) if enc.similarity(d,DOMAINS[first])-enc.similarity(d,DOMAINS[second])<=.025 else (first,)
            if cache is not None:
                cache[cache_key]=dict(self.tags)
                while len(cache)>16:cache.popitem(last=False)
        progress('Registry ready')

    def domain(self,clause,tools):
        domains=sorted({d for t in tools for d in self.tags[t.name]}) or ['utility']
        return max(domains,key=lambda d:self.enc.similarity(clause,DOMAINS[d]))

    def fields(self,tools):
        return [(t,f) for t in tools for f in t.fields if 'user' in f.sources]

    def labels(self,tools):
        return sorted({label(f.name) for _,f in self.fields(tools)}|{'person','organization','location','date','time','identifier','product','number','money','preference','language'})

    def project(self,t,f,key):
        # Minimal one-field view; retain the complete original root schema for $refs.
        sf=replace(f,key=key)
        view=replace(t,fields=() if f.contextual else (sf,),context_fields=(sf,) if f.contextual else (),eligibility=None)
        # Reuse the unscoped descriptor to avoid a large unique embedding per entity key.
        self.enc.alias[view.semantic_text]=t.semantic_text
        self.enc.alias[sf.semantic_text]=f.semantic_text
        return view,sf

    def bind(self, clause, spans, tools, evidence, entity=None, previous_entities=None):
        entity=entity or DEFAULT_ENTITY; previous_entities=previous_entities or {}
        fields=self.fields(tools); result=[]; rejected=[]
        for span in spans:
            ranked={}
            eligible=[]
            for t,f in fields:
                value=span.value_for(f)
                if value is None or not t.accepts(f,value): continue
                name=label(f.name); key_label=label(f.key); span_label=label(span.label)
                is_exact=span_label in {name,key_label} and span_label not in {'number','preference','identifier'}
                nearby=clause[max(0,span.start-80):min(len(clause),span.end+55)]
                field_tokens=set(words(name))|set(words(key_label))
                lexical=bool(field_tokens & set(words(nearby)))
                # Deterministic enum candidates are tied to that exact field.
                if span.targets and (t.name,f.name) not in span.targets: continue
                if span.kind=='number' and not (is_exact or lexical):
                    # A random number is not enough to infer which scalar field it belongs to.
                    continue
                desc=self.descriptors[t.name,f.name]
                eligible.append((t,f,value,is_exact,lexical,desc,nearby))
            if eligible:
                self.enc.prewarm([f'{span.label}: {span.quote} | {nearby}' for _,_,_,_,_,_,nearby in eligible]+[d for _,_,_,_,_,d,_ in eligible])
            for t,f,value,is_exact,lexical,desc,nearby in eligible:
                semantic=self.enc.similarity(f'{span.label}: {span.quote} | {nearby}',desc)
                score=.60*semantic+.25*float(is_exact)+.15*float(lexical)
                if span.targets: score=max(score,.94)
                if is_exact: score=max(score,.84)
                if not (is_exact or lexical or span.targets) and semantic<.76: continue
                if score<.54: continue
                domain=self.tags[t.name][0]
                ent=entity
                if ent==DEFAULT_ENTITY and domain in previous_entities: ent=previous_entities[domain]
                key=scoped(domain,ent,f.key)
                b=Binding(t,f,domain,key,value,span.quote,min(1.,score),span.start,span.end,evidence,ent)
                old=ranked.get(key)
                if old is None or b.score>old.score: ranked[key]=b
            best=sorted(ranked.values(),key=lambda b:(-b.score,b.key))
            if not best: rejected.append({'quote':span.quote,'reason':'no schema-compatible binding'});continue
            if len(best)>1 and best[0].score-best[1].score<.045:
                # Never arbitrarily bind a span to different semantic identities.
                rejected.append({'quote':span.quote,'reason':'ambiguous field binding'});continue
            result.append(best[0])
        # Same scoped field with two different asserted values is ambiguous.
        grouped={}
        for b in result: grouped.setdefault(b.key,[]).append(b)
        accepted=[]
        for key,bs in grouped.items():
            if len({text(b.value) for b in bs})!=1:
                rejected.append({'key':key,'reason':'multiple values in clause'});continue
            accepted.append(max(bs,key=lambda b:b.score))
        return accepted,rejected
