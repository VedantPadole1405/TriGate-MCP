"""Tool-independent open facts. No MCP schema or shortlist is consulted at write time."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import re
import hashlib
from .slm_extractor_v7 import (split_clauses, classify_attribution, source_only_status,
    parse_number, NUM_RE, DATE_RE, PRONOUNS, _valid_span, _negated_span)
from .slm_schema_binding import label, entity_anchor, DEFAULT_ENTITY

# General semantic roles, not a list derived from any benchmark's tools.
OPEN_LABELS = ('person','organization','location','destination','origin','date','time',
               'duration','identifier','product','quantity','price','budget','currency',
               'language','title','category','preference','measurement','address','email',
               'phone number','url','name','occupation','color','size','number')
STOP = set('i my me we our the a an it that this these those for of on in at and or is are was were be been to from with by as please actually change set update replace make want need would like should have has not no number count'.split())
# Narrow, general lexical equivalences used only for uniquely resolved corrections.
CORRECTION_FAMILIES = ({'traveler','passenger'}, {'timezone','time zone'},
                       {'color','colour'}, {'email','email address'},
                       {'phone','phone number','telephone'})
WEAK = {'number','quantity','location','name','person','organization','identifier','product','category','preference','measurement','value','text'}


def canonical_role(s):
    tokens=label(s).split()
    tokens=[w for w in tokens if w not in STOP]
    # Small generic normalization; never infer a role from a target schema.
    return ' '.join(w[:-1] if len(w)>4 and w.endswith('s') and not w.endswith(('ss','us','is','ess')) else w for w in tokens)


def scalar(q):
    q=q.strip()
    if q.casefold() in ('true','false'):return q.casefold()=='true'
    # A currency symbol supplies literal numeric evidence; currency remains in source text.
    n=parse_number(q[1:] if q[:1] in '$€£' else q)
    return n if n is not None else q


@dataclass(frozen=True)
class OpenFact:
    entity:str
    attribute:str
    value:object
    quote:str
    start:int
    end:int
    confidence:float
    identity_strength:str  # explicit role vs weak mention
    evidence:str

    @property
    def key(self):
        attr=self.attribute.replace(' ','_')
        if self.identity_strength!='explicit':
            # Generic mentions are not treated as one mutable global slot.
            attr+='_'+hashlib.sha256((self.attribute+'\0'+self.quote).encode()).hexdigest()[:16]
        return f'open::{self.entity}::{attr}'


def extract_facts(clause,entity,enc,correction=False,negative=False):
    """Literal spans and generic role hypotheses; no schema-guided extraction.

    Explicit assignment roles are stable. Generic mentions remain distinct and
    cannot establish a correction without unique independent role evidence.
    """
    out=[]
    def add(a,b,role,strong,confidence=.85):
        q=clause[a:b]; role=canonical_role(role) or 'value'
        if not _valid_span(clause,a,b,q) or q.casefold() in PRONOUNS:return
        if not negative and _negated_span(clause,a,b):return
        if negative and not _negated_span(clause,a,b):return
        v=scalar(q)
        if strong and isinstance(v,(int,float)) and type(v) is not bool and set(role.split())&{'identifier','id','code','zip','postal','phone'} and q.isdigit():v=q
        out.append(OpenFact(entity,role,v,q,a,b,confidence,'explicit' if strong else 'mention','correction' if correction else 'new'))

    # Explicit label-value statements, including an explicit change to a value.
    # Bound the left and right phrases; coordinated values are not merged into
    # arbitrary scalar fields. Offset checking is against the original clause.
    assignment=re.compile(r'(?:^|[,;]|\band\b)\s*(?:(?:actually|please|my|our|the|change|set|update|replace)\s+)*(?P<role>[A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*){0,3})\s*(?:\bis\b|\bare\b|=|:|\bshould be\b|\bto\b)\s*(?P<val>[^;\n]{1,120}?)(?=\s+(?:and|or|but|however)\b|,(?!\d{3}\b)|$)',re.I)
    for m in assignment.finditer(clause):
        role=m.group('role');v=m.group('val'); a=m.start('val'); b=m.end('val')
        while a<b and clause[a] in ' \t\"\'':a+=1
        while b>a and clause[b-1] in ' \t.\"\'':b-=1
        # "I want to ..." is an action, not an attribute assignment.
        if re.search(r'\b(?:want|need|like|going|planning|prefer)\b',role,re.I):continue
        if canonical_role(role):add(a,b,role,True,.93)

    # Dates and times are indivisible literal mentions, not separate numbers.
    dates=[m.span() for m in DATE_RE.finditer(clause)]
    for a,b in dates:add(a,b,'date' if '-' in clause[a:b] else 'time',False,.90)
    for m in NUM_RE.finditer(clause):
        a,b=m.span()
        if any(a<y and x<b for x,y in dates):continue
        if any(a>=f.start and b<=f.end for f in out):continue
        # A noun immediately after a number supplies a generic attribute cue.
        tail=clause[b:]; head=clause[max(0,a-55):a]
        noun=re.match(r'\s+([A-Za-z][A-Za-z_-]*)\b',tail)
        role=noun.group(1) if noun and noun.group(1).lower() not in STOP else 'number'
        # Generic price/budget cues before a bare number.
        if role=='number':
            left=re.search(r'\b([A-Za-z][\w-]*)\s*(?:of|is|=|:|to)?\s*[$€£]?\s*$',head,re.I)
            if left and left.group(1).lower() not in STOP:role=left.group(1)
        if role in ('number','value') or role.lower() in ('am','pm','than','more','less','total'):role='number'
        add(a,b,role,role!='number',.88 if role!='number' else .75)

    # Use only general labels. Nested/overlapping spans from GLiNER are resolved
    # against stronger literal assignments, not by schema compatibility.
    for e in enc.entities(clause,OPEN_LABELS):
        a,b,q=e.get('start'),e.get('end'),e.get('text')
        if not isinstance(q,str) or not _valid_span(clause,a,b,q):continue
        if any(a<g.end and g.start<b for g in out):continue
        role=str(e.get('label','value')); confidence=float(e.get('score',.7))
        if not 0<=confidence<=1:continue
        add(a,b,role,False,confidence)
    # Prefer explicit roles and exact source spans; do not duplicate the same span.
    ranked=sorted(out,key=lambda f:(f.identity_strength!='explicit',-f.confidence,-(f.end-f.start),f.start,f.attribute))
    result=[]
    for f in ranked:
        if any(f.start<g.end and g.start<f.end for g in result):continue
        result.append(f)
    return sorted(result,key=lambda f:(f.start,f.end))


def clauses(message,enc):
    previous_negative=False
    for clause,contrast in split_clauses(message):
        p=enc.nli(clause)
        a=classify_attribution(clause,p,contrast,previous_negative)
        status=source_only_status(clause,a,p)
        entity=entity_anchor(clause) or DEFAULT_ENTITY
        facts=extract_facts(clause,entity,enc,a['correction'],a['negated']) if a['accepted'] else []
        yield clause,contrast,entity,a,status,facts,p
        previous_negative=bool(a['accepted'] and a['negated'])
