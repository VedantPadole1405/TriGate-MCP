"""Post-hoc audit of completed SLM queries, including interrupted development runs.
Never imported by the benchmark or the memory backend; no model/service calls.
"""
from __future__ import annotations
import argparse,csv,json,re
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

METRICS=('task_success','tool_selection_correct','parameter_exact_match','parameter_f1','router_shortlist_hit','serialized_records_bytes','memory_context_bytes','retrieval_ms','reader_input_tokens','write_plus_query_ms')

def rows(path,optional=False):
    if optional and not path.exists():return []
    lines=path.read_text(encoding='utf-8-sig').splitlines();out=[]
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:out.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise
            print(f'WARNING: skipped interrupted last JSONL row: {path}')
    return out

def key(r):return r['dataset'],r['case_id'],r['repeat'],r['event_index']
def completed(run):
    done={r['run_case_id'] for r in rows(run/'cases.jsonl') if r['status']=='complete'}
    arms=defaultdict(dict)
    for r in rows(run/'queries.jsonl'):
        if r['dataset']!='Mem2ActBench' or r['run_case_id'] not in done:continue
        group=arms[r['arm']];k=key(r)
        if k in group:raise ValueError(f'Duplicate completed query: {k}')
        group[k]=r
    return arms

def leaves(obj):
    if isinstance(obj,dict):
        for v in obj.values():yield from leaves(v)
    elif isinstance(obj,list):
        for v in obj:yield from leaves(v)
    elif obj is not None and str(obj).strip():yield obj

def norm(x):return re.sub(r'\s+',' ',str(x).casefold()).strip()
def coverage(values,evidence):
    if not values or evidence is None:return None
    # Boundary-aware literal substring check, not entailment or correct field binding.
    docs=[norm(v) for v in leaves(evidence)]
    hits=[]
    for val in values:
        needle=norm(val);rx=re.compile(r'(?<!\w)'+re.escape(needle)+r'(?!\w)')
        hits.append(any(rx.search(doc) for doc in docs))
    return sum(hits)/len(hits)

def avg(values):
    good=[v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool)]
    return mean(good) if good else None

def stage_report(run,queries):
    audit=defaultdict(list)
    for row in rows(run/'gate_audit.jsonl',optional=True):audit[row.get('run_case_id')].append(row)
    out=[];reasons=Counter();counts=Counter()
    for k,q in queries.items():
        es=[r for r in audit[q['run_case_id']] if r['event_index']<=q['event_index']]
        writes=[r for r in es if r.get('kind')=='message' and r['event_index']<q['event_index']]
        matching=[r for r in es if r.get('kind')=='query' and r['event_index']==q['event_index']]
        query=matching[-1] if matching else None
        attrs=[a for r in writes for a in r.get('slm_attribution',[])]
        accepted=[a for a in attrs if a.get('decision')=='propose']
        evidence_only=[a for a in attrs if a.get('decision')=='source_only']
        proposals=[p.get('value') for a in accepted for p in a.get('proposals',[]) if 'value' in p]
        for a in attrs:
            counts[a.get('decision','unknown')]+=1
            if a.get('decision')=='reject_attribution':reasons[a.get('attribution_policy',{}).get('reason','unspecified')]+=1
            for r in a.get('rejected',[]):reasons[r.get('reason','binding rejection')]+=1
        v=list(leaves(q.get('gold_arguments',{})))
        context=query.get('retrieved_context') if query else None
        hints={t:x.get('argument_hints',{}) for t,x in (context or {}).items() if not t.startswith('__') and isinstance(x,dict)} if isinstance(context,dict) else None
        out.append({'case_id':q['case_id'],'repeat':q['repeat'],'event_index':q['event_index'],'task_success':q.get('task_success'),
                    'tool_selection_correct':q.get('tool_selection_correct'),'router_shortlist_hit':q.get('router_shortlist_hit'),
                    'audited_clauses':len(attrs) if writes else None,'accepted_clauses':len(accepted) if writes else None,
                    'proposal_values':len(proposals) if writes else None,'reader_context_available':int(context is not None),
                    'history_clause_literal_recall':coverage(v,[a.get('clause','') for a in attrs]) if writes else None,
                    'accepted_clause_literal_recall':coverage(v,[a.get('clause','') for a in accepted]) if writes else None,
                    'evidence_eligible_literal_recall':coverage(v,[a.get('clause','') for a in accepted+evidence_only]) if writes else None,
                    'evidence_only_clauses':len(evidence_only) if writes else None,
                    'proposal_literal_recall':coverage(v,proposals) if writes else None,
                    'retrieved_open_fact_literal_recall':coverage(v,[a['value'] for a in query['retrieved_open_facts']]) if query and 'retrieved_open_facts' in query else None,
                    'delayed_binding_value_literal_recall':coverage(v,[a['value'] for a in query['delayed_binding_values']]) if query and 'delayed_binding_values' in query else None,
                    'active_memory_literal_recall':coverage(v,[a['value'] for a in query['active_memory_values']]) if query and 'active_memory_values' in query else None,
                    'reader_context_literal_recall':coverage(v,context),
                    'target_tool_hint_literal_recall':coverage(v,(hints or {}).get(q.get('expected_tool'),{})) if hints is not None else None,
                    'reader_evidence_value_literal_recall':coverage(v,[*list((hints or {}).values()), *[a.get('text','') for a in context.get('__supporting_source_excerpts__',[])], *[a.get('value') for a in context.get('__open_fact_evidence__',[])]]) if isinstance(context,dict) else None})
    return out,counts,reasons

def comparison(baselines,target,target_name="TriGate-SLM-v8"):
    out=[]
    for name,group in baselines.items():
        ks=set(group)&set(target)
        if not ks:continue
        for k in ks:
            for f in ('shortlist','expected_tool','expected_action','gold_arguments'):
                if f not in group[k] or f not in target[k] or group[k][f]!=target[k][f]:raise ValueError(f'Mismatched {f}: {name} {k}')
        for arm,rows_ in ((name,group),(target_name,target)):
            out.append({'comparison_against':name,'arm':arm,'matched_queries':len(ks),
                        **{m:avg([rows_[k].get(m) for k in sorted(ks)]) for m in METRICS}})
    return out

def save(path,records):
    if not records:return
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--slm-run',type=Path,required=True);p.add_argument('--baseline-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline-label',default=None,help='Optional name for a single-arm comparison run, e.g. TriGate-SLM-v6');a=p.parse_args()
    t=completed(a.slm_run).get('TriGate-SLM',{})
    if not t:raise RuntimeError('No completed SLM queries')
    # Match labels/shortlists before reporting; no claim of full protocol identity.
    b=completed(a.baseline_run)
    if a.baseline_label:
        if len(b)!=1:raise ValueError('--baseline-label requires a single completed baseline arm')
        b={a.baseline_label:next(iter(b.values()))}
    comp=comparison(b,t);stage,c,r=stage_report(a.slm_run,t)
    a.output.mkdir(parents=True,exist_ok=False);save(a.output/'matched_comparison.csv',comp);save(a.output/'stage_literal_recall.csv',stage)
    print(f'Completed SLM queries: {len(t)}')
    print('Clause counts:',dict(c));print('Rejection reasons:',dict(r.most_common(20)))
    for col in stage[0]:
        if col.endswith('literal_recall'):
            vs=[row[col] for row in stage if row[col] is not None];print(f'{col}: {avg(vs)} (n={len(vs)})')
    print('Diagnostic reports:',a.output.resolve());print('Literal coverage is not official argument F1; no inferred values or binding correctness are established.')

if __name__=='__main__':main()
