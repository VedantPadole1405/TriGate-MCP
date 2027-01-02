"""Causal, conservative schema-only semantic key alignment.

No benchmark labels, no hand-built catalog mapping, no complete-link guessing.
Fields are assigned once as they first appear in the shared shortlist. Match
against immutable anchors, never a chain of pairwise synonyms. Exact structural
constraint equivalence is intentionally stricter than mere value compatibility.
"""
from dataclasses import replace
import re
from trigate_ek.engine import canonical

THETA_KEY = .90  # rescaled cosine; fixed development setting
MARGIN_KEY = .04
# Development defaults; same similarity scale as immutable key assignment.
THETA_QUERY_KEY = .90
MARGIN_QUERY_KEY = .04
_STOP = frozenset('a an the of for to in is be or and this that value field parameter input required optional string integer number boolean object array id identifier name type data item result query search get find lookup use provide specify enter'.split())


def tokens(text):
    text=re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',text)
    return set(re.findall(r'[a-z0-9]+',text.casefold()))-_STOP


def schema_signature(f):
    # Never match different types/constraints, input vs contextual, or source policy.
    # Skip refs (their referents may differ by tool); retain defaults and all
    # constraints, stripping only descriptive annotations recursively.
    def strip(x):
        if not isinstance(x,dict):return x
        if '$ref' in x or '$dynamicRef' in x:raise ValueError('local ref')
        out={}
        for k,v in x.items():
            if k in {'description','title','$comment','examples'}:continue
            if k in {'properties','patternProperties','dependentSchemas','$defs','definitions'} and isinstance(v,dict):
                out[k]={name:strip(sub) for name,sub in v.items()}
            elif k in {'items','contains','additionalProperties','propertyNames','not','if','then','else','unevaluatedProperties','unevaluatedItems'}:
                out[k]=strip(v)
            elif k in {'allOf','anyOf','oneOf','prefixItems'} and isinstance(v,list):
                out[k]=[strip(sub) for sub in v]
            else:out[k]=v  # enum/const/default are literal data, never strip keys
        return out
    try:return canonical([strip(dict(f.schema)), f.contextual, sorted(f.sources)])
    except (ValueError,TypeError):return None


def descriptor(t,f):
    # Generic field names require meaningful field-description overlap. Tool
    # description is not itself permission to match an arbitrary field.
    return f'{f.name}; {f.description}'


class SemanticKeys:
    def __init__(self, full_catalog, similarity, explicit=None):
        self.raw={t.name:t for t in full_catalog};self.sim=similarity
        self.explicit=dict(explicit or {});self.mapped={};self.anchors={};self.audit=[]
        self.declared={f.key for t in full_catalog for f in t.all_fields if f.key!=f.name}
        self.declared.update(self.explicit.values())

    def _assign(self,t,f,used):
        explicit=self.explicit.get((t.name,f.name), f.key if f.key in self.declared and f.key!=f.name else None)
        if explicit is not None:
            key=canonical(['declared',explicit]); method='declared';scores=[]
            if key in used:raise ValueError('Duplicate declared key within tool')
        else:
            signature=schema_signature(f);desc=descriptor(t,f);meaning=tokens(desc)
            scores=[]
            if signature is not None and meaning:
                for key,(at,af) in self.anchors.items():
                    if at.name==t.name or key in used or schema_signature(af)!=signature:continue
                    # A conservative shared semantic anchor is required as well
                    # as a high embedding score; e.g. unrelated generic IDs fail.
                    other=descriptor(at,af); overlap=meaning & tokens(other)
                    if not overlap:continue
                    # Reject conflicting distinguishing qualifiers in names unless
                    # each is explicitly supported by the other's description.
                    # A departure_date and return_date must not collapse just
                    # because both describe dates. No benchmark-specific rules.
                    fn,an=tokens(f.name),tokens(af.name)
                    if not (fn <= tokens(other) and an <= meaning):continue
                    s=self.sim(desc,other)
                    scores.append((float(s),key,at.name,af.name))
            scores.sort(key=lambda x:(-x[0],x[1]))
            if scores and scores[0][0]>=THETA_KEY and (len(scores)==1 or scores[0][0]-scores[1][0]>=MARGIN_KEY):
                key=scores[0][1];method='semantic_match'
            else:
                key=canonical([t.name,f.name]);method='isolated'
                # Immutable anchor; a later field can match it, but cannot merge
                # previously assigned keys or create a transitive synonym chain.
                if signature is not None and meaning:self.anchors[key]=(t,f)
        used.add(key)
        self.audit.append({'tool':t.name,'field':f.name,'key':key,'method':method,
            'best_score':scores[0][0] if scores else None,'best_tool':scores[0][2] if scores else None,
            'best_field':scores[0][3] if scores else None,'runner_up_score':scores[1][0] if len(scores)>1 else None})
        return replace(f,key=key)

    def select(self,names):
        # Only fields of actually routed tools are semantically indexed; never
        # see the rest of the catalog in a prompt or a matching operation.
        for name in sorted(names):
            if name in self.mapped:continue
            t=self.raw[name];used=set()
            self.mapped[name]=replace(t,fields=tuple(self._assign(t,f,used) for f in t.fields),
                context_fields=tuple(self._assign(t,f,used) for f in t.context_fields))
        return [self.mapped[n] for n in names]

    def catalog(self):
        # For local lifecycle validation, use mapped versions where known and
        # distinct namespaces for the rest. Unseen tools are never extraction targets.
        return tuple(self.mapped.values())


# Read-only associations are intentionally restricted to scalar fields. Different
# constraints are allowed, but every value must pass the actual target schema
# in the engine. Complex schemas and references retain exact-key retrieval.
_SCALAR_SCHEMA_KEYS = frozenset('type description title $comment examples default enum const format pattern minLength maxLength minimum maximum exclusiveMinimum exclusiveMaximum multipleOf deprecated readOnly writeOnly contentEncoding contentMediaType'.split())
_ROLE_STOP = frozenset('a an the of for to in is be or and this that value field parameter input required optional string integer boolean object array data result query search get find lookup use provide specify enter'.split())
_ROLE_GROUPS = (('origin','destination'),('departure','arrival'),('departure','return'),
                ('start','end'),('minimum','maximum'),('min','max'),
                ('source','target'),('billing','shipping'),('old','new'),('id','name'))

def role_tokens(text):
    text=re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',text)
    words=set(re.findall(r'[a-z0-9]+',text.casefold()))-_ROLE_STOP
    if 'identifier' in words:words.remove('identifier');words.add('id')
    return words

def query_compatible(target, source):
    """Conservative schema-role proposal, NOT proof of semantic equivalence."""
    a,b=target.schema,source.schema
    if not isinstance(a,dict) or not isinstance(b,dict):return False
    if a.get('type') not in ('string','integer','number','boolean') or a.get('type')!=b.get('type'):return False
    if set(a)-_SCALAR_SCHEMA_KEYS or set(b)-_SCALAR_SCHEMA_KEYS:return False
    if target.contextual!=source.contextual or target.sources!=source.sources:return False
    # Format and representation must agree; do not coerce a value for retrieval.
    if any(a.get(k)!=b.get(k) for k in ('format','contentEncoding','contentMediaType')):return False
    fn,an=role_tokens(target.name),role_tokens(source.name)
    ft,at=role_tokens(descriptor(None,target)),role_tokens(descriptor(None,source))
    if not fn or not an or not (fn<=at and an<=ft):return False
    # Preserve obvious distinguishing roles even if descriptions mention both.
    def opposed(a,b):
        return any((x in a and y in b and y not in a and x not in b) or
                   (y in a and x in b and x not in a and y not in b) for x,y in _ROLE_GROUPS)
    if opposed(fn,an) or opposed(ft,at):return False
    # A one-word name such as city/date/count is not a sufficient domain anchor.
    # Both descriptions must establish a shared distinguishing role.
    if fn==an and len(fn)==1:
        if not ((tokens(target.description)-fn) & (tokens(source.description)-an)):return False
    # A generic identifier/name alone is insufficient. Require meaningful
    # shared subject information; generic names also need descriptions.
    meaning=tokens(descriptor(None,target)) & tokens(descriptor(None,source))
    if not meaning:return False
    if not tokens(target.name) or not tokens(source.name):
        if not (tokens(target.description) and tokens(source.description)):return False
        if not (tokens(target.description)<=tokens(source.description) or tokens(source.description)<=tokens(target.description)):return False
    return True

def read_bindings(keymap, tool, visible_keys):
    """Propose field->stored-key aliases for one currently routed tool.

    Exact keys always win, including unresolved/ineligible slots. Match only
    immutable historical schema anchors for keys that actually exist in memory,
    never gold arguments or unseen tools. Avoid mapping one key to two fields.
    Do not change keymap, memory, tool schema, or entity IDs. A score only proposes
    an association: the engine still checks all target-field read constraints.
    """
    visible=set(visible_keys); reserved={f.key for f in tool.all_fields}
    proposals={}; audit=[]
    for f in tool.all_fields:
        if f.key in visible:continue
        scores=[]
        for key in sorted(visible & keymap.anchors.keys()):
            if key in reserved:continue
            at,af=keymap.anchors[key]
            if at.name==tool.name or not query_compatible(f,af):continue
            score=float(keymap.sim(descriptor(tool,f),descriptor(at,af)))
            scores.append((score,key,at.name,af.name))
        scores.sort(key=lambda row:(-row[0],row[1]))
        best=scores[0] if scores else None
        second=scores[1][0] if len(scores)>1 else None
        passed=best is not None and best[0]>=THETA_QUERY_KEY and (second is None or best[0]-second>=MARGIN_QUERY_KEY)
        row={'tool':tool.name,'field':f.name,'key':best[1] if passed else f.key,
             'target_key':f.key,'method':'query_semantic_match' if passed else 'query_no_match',
             'best_score':best[0] if best else None,'best_tool':best[2] if best else None,
             'best_field':best[3] if best else None,'runner_up_score':second,
             'reason':'eligible schema-role proposal' if passed else 'no unique high-confidence stored schema anchor'}
        audit.append(row)
        if passed:proposals[f.name]=(best[1],row)
    counts={}
    for key,_ in proposals.values():counts[key]=counts.get(key,0)+1
    out={}
    for name,(key,row) in proposals.items():
        if counts[key]>1:
            row['method']='query_no_match';row['key']=row['target_key'];row['reason']='same source key proposed for multiple fields'
        else:out[name]=key
    return out,audit
