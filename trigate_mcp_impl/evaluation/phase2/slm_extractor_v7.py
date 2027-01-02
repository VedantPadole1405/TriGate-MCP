"""Clause-level NLI, literal extraction and schema-compatible candidate binding."""
from __future__ import annotations
from dataclasses import dataclass
import re
from .slm_schema_binding import label, entity_anchor, Binding, parts, DEFAULT_ENTITY

# Phase 3 summary supplied these NLI thresholds. Other thresholds are reconstructed.
NEGATION=re.compile(r'\b(?:not|never|no longer|don\x27t|do not|isn\x27t|wasn\x27t|shouldn\x27t|without)\b',re.I)
THIRD_PARTY=re.compile(r'\b(?:my (?:friend|brother|sister|coworker|colleague|mother|father|neighbor|wife|husband|son|daughter)|(?:he|she|they|his|her|their))\b',re.I)
HYPOTHETICAL=re.compile(r'\b(?:hypothetically|suppose|imagine|for example|what if|if I were|if we were)\b',re.I)
PRONOUNS={'i','me','my','mine','we','our','ours','you','your','he','she','they','his','her','their','it','this','that','these','those','the','a','an','there','here','something','anything','none','yes','no'}
NUMBERS={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,'fifteen':15,'sixteen':16,'seventeen':17,'eighteen':18,'nineteen':19,'twenty':20,'thirty':30,'forty':40,'fifty':50,'sixty':60,'seventy':70,'eighty':80,'ninety':90,'hundred':100}
NUM_RE=re.compile(r'(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)|\b(?:'+ '|'.join(NUMBERS) +r')\b',re.I)
# Development policy v4: explicit lexical evidence plus relative NLI support.
# The five independent NLI scores are not mutually exclusive posteriors.
SELF_CUE = re.compile(r"\b(?:i|my|me|mine|we|our|ours|us)\b", re.I)
UPDATE_CUE = re.compile(r"\b(?:actually|instead|correction|change|changed|update|updated|replace|make that|meant|no longer|not anymore)\b", re.I)
NLI_MARGIN = .15
REQUEST_CUE = re.compile(r"^\s*(?:please\s+)?(?:find|search(?: for)?|look up|get|show|list|retrieve|book|schedule|create|calculate|convert|translate|compare|check|recommend|set|send|tell me|give me)\b", re.I)

def classify_attribution(clause, p, contrast=False, previous_negation=False):
    """Conservative ownership decision; never authorize an update/retraction on NLI alone."""
    if set(p)!={'other','hyp','update','self','negated'} or not all(0<=x<=1 for x in p.values()):
        raise ValueError('Invalid NLI probabilities')
    update_cue=bool(UPDATE_CUE.search(clause)) or bool(contrast and previous_negation)
    negative_cue=bool(NEGATION.search(clause))
    self_cue=bool(SELF_CUE.search(clause))
    correction=bool(update_cue and (p['update']>=.25 or (contrast and previous_negation and p['self']>=.50)))
    request_cue=bool(REQUEST_CUE.search(clause))
    result={'policy':'lexical_evidence_relative_nli_v6','self_cue':self_cue,'request_cue':request_cue,
            'update_cue':update_cue,'negative_cue':negative_cue,
            'correction':correction,'negated':negative_cue,'accepted':False}
    if HYPOTHETICAL.search(clause) or THIRD_PARTY.search(clause):
        return dict(result,reason='explicit_third_party_or_hypothetical')
    # Even an explicit first-person or correction marker cannot overrule strongly
    # contrary NLI evidence. A high absolute competing score alone is insufficient.
    if p['self']<.50:
        return dict(result,reason='insufficient_self_support')
    if max(p['other'],p['hyp'])-p['self']>=NLI_MARGIN:
        return dict(result,reason='competing_nli_dominates')
    if not (self_cue or correction or negative_cue or request_cue):
        # Unanchored assertions require clearer separation; abstain on ambiguity.
        if (p['other']>=.35 and p['self']-p['other']<NLI_MARGIN) or (p['hyp']>=.50 and p['self']-p['hyp']<NLI_MARGIN):
            return dict(result,reason='ambiguous_unanchored_attribution')
    # A negative cue permits only the existing literal-value retraction path, not
    # unconditional deletion. A correction still has to pass IG and FG.
    return dict(result,accepted=True,reason='supported_user_clause')

def source_only_status(clause, attribution, p):
    """Evidence-only recovery; never relax structured attribution or correction.

    Source status is NOT verified ownership. These are fixed development
    heuristics, not calibrated NLI probabilities. Explicit negative/third-party/
    hypothetical/update cues and strongly competing ownership evidence block it.
    """
    if not 2<=len(clause.split()) or len(clause)>1600:
        return None
    if (HYPOTHETICAL.search(clause) or THIRD_PARTY.search(clause)
        or attribution['negative_cue'] or attribution['update_cue']
        or attribution['correction'] or attribution['negated']):
        return None
    if max(p['other'],p['hyp'])-p['self']>=NLI_MARGIN:
        return None
    if attribution['accepted']:
        return 'attributed_unbound'
    if attribution['reason']=='ambiguous_unanchored_attribution':
        return 'ownership_uncertain'
    if (attribution['reason']=='insufficient_self_support' and p['self']>=.25
        and (attribution['self_cue'] or attribution['request_cue'])):
        return 'ownership_uncertain'
    return None

# A numeric fragment inside an ISO date or time is not an independent number.
DATE_RE=re.compile(r'\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?\b|\b\d{1,2}:\d{2}(?:\s?[ap]m)?\b',re.I)

def split_clauses(msg):
    # Do not split decimals or embedded dots in identifiers. Attach correction cue
    # to the following clause, retaining literal source spans.
    boundary=re.compile(r';\s*|\n+|(?<!\d)\.(?=\s|$)|\.(?=\s+[A-Z])|,?\s+\b(but|however|instead)\b\s*',re.I)
    out=[]; start=0; cue=False
    for m in boundary.finditer(msg):
        part=msg[start:m.start()].strip(' ,;\n\t')
        if part: out.append((part,cue))
        cue=bool(m.group(1));start=m.end()
    tail=msg[start:].strip(' ,;\n\t')
    if tail: out.append((tail,cue))
    return out


def parse_number(s):
    s=s.lower().strip().replace(',','')
    if s in NUMBERS:return NUMBERS[s]
    try:
        n=float(s)
        if not __import__('math').isfinite(n):return None
        return int(n) if n.is_integer() else n
    except ValueError:return None

@dataclass(frozen=True)
class Span:
    start:int
    end:int
    quote:str
    label:str
    kind:str='text'
    targets:tuple=()
    literal:object=None
    confidence:float=1.
    def value_for(self,f):
        schema=f.schema if isinstance(f.schema,dict) else {}; typ=schema.get('type')
        if self.kind=='enum':
            # Resolve the actual value for each field; exact enum case matters.
            for v in schema.get('enum',[]):
                if isinstance(v,str) and v.casefold()==self.quote.casefold(): return v
                if type(v) in (int,float,bool) and str(v).casefold()==self.quote.casefold(): return v
            return None
        if self.kind=='number':
            if typ in ('integer','number') or isinstance(typ,list) and any(x in typ for x in ('integer','number')):
                return self.literal
            if typ=='string' and any(x in label(f.name) for x in ('id','number','code','zip','postal')) and re.fullmatch(r'\d+',self.quote):return self.quote
            return None
        if typ=='boolean':
            if self.quote.casefold() in {'true','yes'}:return True
            if self.quote.casefold() in {'false','no'}:return False
            return None
        if typ in ('integer','number'):
            return parse_number(self.quote)
        if typ in ('array','object'):return None
        if 'enum' in schema:
            return next((v for v in schema['enum'] if isinstance(v,str) and v.casefold()==self.quote.casefold()),None)
        if self.quote.casefold() in PRONOUNS:return None
        return self.quote


def _valid_span(s,a,b,q):
    return type(a) is int and type(b) is int and 0<=a<b<=len(s) and s[a:b]==q and q.strip()==q and len(q)<=256


def _negated_span(clause,start,end):
    # Local negation near a span; 'not X but Y' is split before extraction.
    left=clause[max(0,start-40):start]
    return bool(re.search(r'\b(?:not|never|no longer|rather than|instead of|without)\s+(?:\w+\s+){0,3}$',left,re.I))

class Extractor:
    def __init__(self,binder,enc): self.binder=binder;self.enc=enc
    def spans(self,clause,tools,allow_negated=False):
        spans=[]; enum={}; fields=self.binder.fields(tools)
        # Literal enum matcher: longest overlapping enum wins.
        for t,f in fields:
            if not isinstance(f.schema,dict):continue
            for v in f.schema.get('enum',[]):
                if type(v) not in (str,int,float,bool): continue
                s=str(v)
                if len(s)<2 or s.casefold() in PRONOUNS:continue
                for m in re.finditer(r'(?<!\w)'+re.escape(s)+r'(?!\w)',clause,re.I):
                    enum.setdefault((m.start(),m.end()),set()).add((t.name,f.name))
        occupied=[]
        for (a,b),targets in sorted(enum.items(),key=lambda kv:(-(kv[0][1]-kv[0][0]),kv[0])):
            if any(a<y and x<b for x,y in occupied):continue
            occupied.append((a,b));spans.append(Span(a,b,clause[a:b],'enum','enum',tuple(sorted(targets))))
        dates=[(m.start(),m.end()) for m in DATE_RE.finditer(clause)]
        for a,b in dates:
            if not any(a<y and x<b for x,y in occupied):spans.append(Span(a,b,clause[a:b],'date'))
        for m in NUM_RE.finditer(clause):
            a,b=m.span()
            if any(a<y and x<b for x,y in occupied+dates):continue
            n=parse_number(m.group())
            if n is not None:spans.append(Span(a,b,m.group(),'number','number',literal=n))
        # Schema-labelled GLiNER output; verify exact source offsets and reject pronouns.
        for e in self.enc.entities(clause,self.binder.labels(tools)):
            a,b,q=e.get('start'),e.get('end'),e.get('text')
            if not isinstance(q,str) or not _valid_span(clause,a,b,q):continue
            if q.casefold() in PRONOUNS or any(a<y and x<b for x,y in occupied):continue
            if not allow_negated and _negated_span(clause,a,b):continue
            l=label(e.get('label','')); score=float(e.get('score',0.))
            if not l or not 0.40<=score<=1.:continue
            # Prefer numeric interpretation when the extracted phrase itself is a number.
            n=parse_number(q)
            spans.append(Span(a,b,q,l,'number' if n is not None else 'text',literal=n,confidence=score))
        # Explicit 'field is/value' spans support IDs, names and other literals.
        # Avoid swallowing conjuncts and correction phrases.
        for t,f in fields:
            names={label(f.name),label(f.key)}
            for name in names:
                if not name:continue
                rx=re.compile(r'(?<!\w)'+re.escape(name).replace(r'\ ',r'[\s_-]+')+r'\s*(?:is\b|=|:|to\b|should be\b)\s*["\']?([^,;\n"\']{1,100}?)(?=\s+(?:and|or|not|but|however|instead)\b|[,;\n"\']|$)',re.I)
                for m in rx.finditer(clause):
                    q=m.group(1).strip(' .\t'); a=m.start(1); b=a+len(q)
                    if not q or not _valid_span(clause,a,b,q) or q.casefold() in PRONOUNS or (not allow_negated and _negated_span(clause,a,b)):continue
                    if any(a<y and x<b for x,y in occupied):continue
                    n=parse_number(q); spans.append(Span(a,b,q,name,'number' if n is not None else 'text',literal=n))
        return [s for s in dict.fromkeys(spans) if allow_negated or not _negated_span(clause,s.start,s.end)]

    def _anaphoric(self,spans,tools,prior,clause,entity,negative,preferred_keys=()):
        # A literal value alone is not sufficient: only a uniquely identifiable,
        # recent prior slot in a routed schema is eligible for anaphoric correction.
        # Negative references additionally require equality with the current value.
        if not prior or not spans:return []
        allowed={m.key:m for m in prior if m.active}
        if preferred_keys:allowed={k:m for k,m in allowed.items() if k in preferred_keys}
        else:
            latest=max((m.timestamp for m in allowed.values()),default=None)
            allowed={k:m for k,m in allowed.items() if m.timestamp==latest}
        alternatives={}
        for k,m in allowed.items():
            d,e,key=parts(k)
            if entity and e!=entity:continue
            for t,f in self.binder.fields(tools):
                if d not in self.binder.tags[t.name] or f.key!=key:continue
                for span in spans:
                    if span.targets and (t.name,f.name) not in span.targets:continue
                    value=span.value_for(f)
                    if value is None or not t.accepts(f,value):continue
                    if negative and value!=m.value:continue
                    if not negative and value==m.value:continue
                    b=Binding(t,f,d,k,value,span.quote,.80,span.start,span.end,'correction',e)
                    alternatives[(k,str(value))]=b
        return list(alternatives.values()) if len(alternatives)==1 else []

    def extract(self,msg,tools,previous_entities,prior_records=()):
        audit=[]; batches=[]; previous_negation=False; local_entities=dict(previous_entities); negated_keys=()
        for clause,contrast in split_clauses(msg):
            p=self.enc.nli(clause)
            attribution=classify_attribution(clause,p,contrast,previous_negation)
            correction=attribution['correction']
            negated=attribution['negated']
            entry={'clause':clause,'nli':p,'correction':correction,'negated':negated,'attribution_policy':attribution}
            source_status=source_only_status(clause,attribution,p)
            if not attribution['accepted']:
                if source_status and not previous_negation:
                    domain=self.binder.domain(clause,tools)
                    entity=entity_anchor(clause)
                    entry.update(decision='source_only',source_status=source_status,proposals=[],rejected=[],note=True)
                    batches.append((clause,domain,entity,[],source_status,False,False,[]))
                else:
                    entry['decision']='reject_attribution'
                audit.append(entry);previous_negation=False;negated_keys=();continue
            negative_only=negated
            if not tools:
                entry['decision']='reject_empty_route';audit.append(entry);previous_negation=False;continue
            entity=entity_anchor(clause)
            evidence='correction' if correction else 'new'
            spans=self.spans(clause,tools,allow_negated=negative_only)
            if negative_only:spans=[s for s in spans if _negated_span(clause,s.start,s.end)]
            bindings,rejected=self.binder.bind(clause,spans,tools,evidence,entity,local_entities)
            domain=self.binder.domain(clause,tools)
            if negative_only:
                # Negation can remove only a literally identified, currently stored value.
                old={m.key:m.value for m in prior_records if m.active}
                bindings=[b for b in bindings if b.key in old and old[b.key]==b.value]
                if not bindings:bindings=self._anaphoric(spans,tools,prior_records,clause,entity,True)
                negated_keys=tuple(b.key for b in bindings)
                entry.update(decision='reject_negated',retractions=[b.key for b in bindings]);audit.append(entry)
                batches.append((clause,domain,entity,bindings,False,False,True,rejected))
                previous_negation=True;continue
            if correction and not bindings and (contrast or re.search(r'\b(?:make that|change it|update it|set it|instead|actually)\b',clause,re.I)):
                bindings=self._anaphoric(spans,tools,prior_records,clause,entity,False,negated_keys if contrast else ())
            if entity:
                for b in bindings:local_entities[b.domain]=entity
            # A source-only note is evidence, not an executable argument. Preserve
            # attributed clauses when no unique schema binding exists; never allow
            # negative/correction clauses to bypass FG through this lane.
            # Admission to the source-only lane uses a separate contextual
            # schema and original IG/OG. Keep unbound evidence without forcing
            # a field assignment, but do not preserve conflicting multi-values.
            note_ok=(source_status if not bindings and not previous_negation
                     and not any(r.get('reason')=='multiple values in clause' for r in rejected) else None)
            entry.update(decision='propose',proposals=[{'key':b.key,'value':b.value,'quote':b.quote,'score':b.score,'evidence':b.evidence} for b in bindings],rejected=rejected,note=bool(note_ok),source_status=note_ok)
            audit.append(entry);batches.append((clause,domain,entity,bindings,note_ok,correction,negated,rejected))
            previous_negation=negated;negated_keys=()
        return batches,audit,local_entities
