"""Pure helpers for the V4.2 development prototype. No gold or future events.
Stable alternative IDs use typed canonical values, not ordinal positions.
"""
from __future__ import annotations
from collections import defaultdict
import json
import re


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def id_in_quote(value, quote):
    """Case-preserved whole identifier; allow a sentence-ending period only."""
    if not isinstance(value, str) or not value.strip() or not isinstance(quote, str):
        return False
    return bool(re.search(r'(?<![\w.\-])' + re.escape(value) +
                          r'(?![\w\-]|\.(?!$|\s|["\'\)\]\}!?]))', quote))


def atomic_id(tool, field, value):
    return 'atomic:' + canonical([tool, field, value])


def explicit_enumeration(rows, field):
    """Recognize simple coordinated mentions only; no positional pairing.

    Each quote is already uniquely validated inside the common task span.
    Inspect the actual literal values, not the order of model proposals.
    Conservative: clauses with changes/negation/contrasts are not split.
    """
    selected = [r for r in rows if r['field'] == field]
    if any(r['correction'] for r in rows):
        return False
    text = rows[0]['task']
    if re.search(r'\b(?:not|never|instead|rather|except|unless|if|but|however|versus|vs)\b', text, re.I):
        return False
    spans = []
    for r in selected:
        v = r['value']
        if type(v) not in (str, int, float):
            return False
        literal = str(v)
        # Require actual distinct literal tokens in the task, not model order.
        # Use strict boundaries even for a value containing punctuation.
        hits = list(re.finditer(r'(?<![\w.\-])' + re.escape(literal) + r'(?![\w\-]|\.\w)', text))
        if len(hits) != 1:
            return False
        spans.append((hits[0].start(), hits[0].end()))
    spans = sorted(set(spans))
    return len(spans) > 1 and all(re.fullmatch(r'\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+)\s*', text[a[1]:b[0]], re.I) for a,b in zip(spans,spans[1:]))


def identifier_like(value):
    """Narrow heuristic for explicit atomic labels; not general NER."""
    return isinstance(value,str) and bool(re.fullmatch(r'[A-Za-z0-9_-]+',value)) and (any(c.isdigit() for c in value) or bool(re.fullmatch(r'[A-Z][A-Z0-9_-]+',value)))


def assign_entities(rows):
    """Return (assignments, withheld) for validated candidate rows.

    Rows: tool, field, source_id, eid, task_span, task, anchor, value,
    primary (one unambiguous schema identity field), correction.
    Assignments: (original row index, stable entity ID, display label).
    Withheld: (row index, reason). No inferred sibling replication.
    Process each source chronologically; explicit literal anchors can link to
    verified identifiers in the same or earlier observed source, never later turns.
    """
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r['source_id'],r['tool'],r['eid'],tuple(r['task_span']))].append(i)
    assignments=[]; withheld=[]; known=defaultdict(dict); broad=set()
    # Two-pass handling within a single observed message: exact entity anchors
    # may refer to a listed identifier regardless of model candidate order.
    # We never bind sibling attributes to all listed objects by default.
    for src in sorted({k[0] for k in groups}):
        local=defaultdict(dict,{tool:dict(aliases) for tool,aliases in known.items()})
        local_broad=set(broad); additions=[]; broad_add=set()
        def register(tool,label,ident):
            old=local[tool].get(label,ident)
            local[tool][label]=ident if old==ident else None
        for (source,tool,eid,_),idx in groups.items():
            if source!=src:continue
            g=[rows[i] for i in idx];anchor=g[0]['anchor'];fields=defaultdict(set)
            for r in g:fields[r['field']].add(canonical(r['value']))
            multi=[f for f,values in fields.items() if len(values)>1]
            primary=[r for r in g if r['primary']]
            if any(r['correction'] for r in g):continue
            if len(multi)==1 and primary and all(r['field']==multi[0] for r in primary) and explicit_enumeration(g,multi[0]):
                if anchor and anchor in {str(r['value']) for r in primary}:continue
                for r in primary:register(tool,str(r['value']),atomic_id(tool,r['field'],r['value']))
                if anchor:local_broad.add((tool,anchor))
            elif not multi and primary:
                r=primary[0];label=str(r['value'])
                if not anchor or anchor==label or (tool,anchor) in broad:
                    register(tool,label,atomic_id(tool,r['field'],r['value']))
        for (source,tool,eid,_), idx in groups.items():
            if source != src: continue
            group=[rows[i] for i in idx]; anchor=group[0]['anchor']; task=group[0]['task']
            fields=defaultdict(set)
            for r in group: fields[r['field']].add(canonical(r['value']))
            multi=[f for f,values in fields.items() if len(values)>1]
            primary=[r for r in group if r['primary']]
            linked=local[tool].get(anchor) if anchor else None
            corr=any(r['correction'] for r in group)
            if anchor and anchor in local[tool] and linked is None:
                withheld.extend((i,'ambiguous_typed_identity') for i in idx);continue
            if linked and primary and any(atomic_id(tool,r['field'],r['value'])!=linked for r in primary):
                withheld.extend((i,'conflicting_explicit_identity') for i in idx);continue
            if primary and anchor and identifier_like(anchor) and any(str(r['value'])!=anchor for r in primary):
                withheld.extend((i,'conflicting_explicit_identity') for i in idx);continue
            if len(multi)>1:
                withheld.extend((i,'unresolved_multi_field_pairing') for i in idx); continue
            if multi and not corr:
                f=multi[0]
                if not explicit_enumeration(group,f):
                    # Unresolved contradictory values must not become a fabricated
                    # latest-value tuple. Leave the conflict to real FG, except
                    # when unrelated sibling fields would make a misleading bundle.
                    if len(fields)>1:
                        withheld.extend((i,'unresolved_alternative_association') for i in idx);continue
                    assignments.extend((i,eid,anchor or task) for i in idx);continue
                if primary and all(r['field']==f for r in primary):
                    for i in idx:
                        r=rows[i]
                        if r['field']!=f:
                            withheld.append((i,'unproven_shared_attribute'));continue
                        label=str(r['value']); ident=atomic_id(tool,f,r['value'])
                        assignments.append((i,ident,label)); additions.append((tool,label,ident))
                    if anchor:broad_add.add((tool,anchor))
                else:
                    # Non-identity alternatives are local to the event, not
                    # persistent identities. Do not copy sibling attributes.
                    for i in idx:
                        r=rows[i]
                        if r['field']!=f:
                            withheld.append((i,'unproven_shared_attribute'));continue
                        ident='alternative:'+canonical([tool,eid,src,list(r['task_span']),f,r['value']])
                        assignments.append((i,ident,anchor or task))
                continue
            if multi and corr:
                # Real FG receives conflicting values under one resolved identity.
                # For a broad previously split anchor there is no safe target.
                if (tool,anchor) in local_broad:
                    withheld.extend((i,'ambiguous_correction_target') for i in idx);continue
                target=linked or eid; label=anchor or task
                assignments.extend((i,target,label) for i in idx);continue
            if linked:
                assignments.extend((i,linked,anchor) for i in idx);continue
            if primary:
                p=primary[0]; value=p['value']; label=str(value)
                # Keep explicit named tasks with an independently named subject
                # (e.g. "Project Alpha" with mutable reference ID) separate.
                # A bare or literal object ID, or a previously observed list
                # label, instead denotes the actual object.
                if not anchor or anchor==label or (tool,anchor) in local_broad:
                    if corr and (tool,anchor) in local_broad and anchor!=label:
                        withheld.extend((i,'ambiguous_correction_target') for i in idx);continue
                    ident=atomic_id(tool,p['field'],value)
                    assignments.extend((i,ident,label) for i in idx)
                    additions.append((tool,label,ident));continue
            if (tool,anchor) in local_broad:
                withheld.extend((i,'ambiguous_group_reference') for i in idx);continue
            assignments.extend((i,eid,anchor or task) for i in idx)
        for tool,label,ident in additions:
            # If two typed IDs render the same text, fail closed on that alias.
            old=known[tool].get(label,ident)
            known[tool][label]=ident if old==ident else None
        broad.update(broad_add)
    return assignments,withheld
