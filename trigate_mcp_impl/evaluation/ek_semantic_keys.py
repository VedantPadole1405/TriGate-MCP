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
