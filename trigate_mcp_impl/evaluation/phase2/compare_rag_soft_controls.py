"""Matched source-memory comparison. No model calls or oracle mixing."""
from __future__ import annotations
import argparse
from pathlib import Path
from .compare_rag_controls import manifest, write, same_labels, row_metrics, paired, stages
from .diagnose_slm_recall_v8 import completed, rows, avg
from .run_slm_phase2 import sha
from .slm_rag_soft import ARMS

PAIRS=(('RAG-BGE',ARMS[0]),(ARMS[0],ARMS[1]),('RAG-BGE',ARMS[2]),
       ('RAG-BGE',ARMS[3]),(ARMS[1],ARMS[3]),(ARMS[2],ARMS[3]))


def verify_manifests(run,ref,baseline=None):
    a,b=manifest(run),manifest(ref)
    if a.get('rag_control_protocol')!='source-rag-soft-controls-v1' or b.get('rag_control_protocol')!='source-rag-controls-v1':raise ValueError('Incorrect run type')
    if a.get('gold_tool_oracle') is not False or b.get('gold_tool_oracle') is not False:raise ValueError('Oracle runs must remain separate')
    for k in ('baseline_manifest_sha256','baseline_routing_sha256','evaluated_cases','rag_context'):
        if a.get(k)!=b.get(k):raise ValueError('Reference mismatch: '+k)
    for k in ('model','top_k'):
        if a['settings'].get(k)!=b['settings'].get(k):raise ValueError('Reference setting mismatch: '+k)
    for field,name in (('reference_manifest_sha256','manifest.json'),('reference_query_sha256','queries.jsonl'),('reference_cases_sha256','cases.jsonl')):
        if a.get(field)!=sha(ref/name):raise ValueError('Reference files changed: '+name)
    if baseline is not None:
        if a['baseline_manifest_sha256']!=sha(baseline/'manifest.json') or a['baseline_routing_sha256']!=sha(baseline/'routing.jsonl'):
            raise ValueError('Original baseline changed')
    return a,b


def common_table(groups):
    if not groups:raise RuntimeError('No completed query groups')
    ks=set.intersection(*(set(g) for g in groups.values()))
    if not ks:raise RuntimeError('No common completed queries')
    first=next(iter(groups.values()))
    for g in groups.values():same_labels(first,g,ks)
    return [{**row_metrics(name,g,ks),'available_completed_queries':len(g)} for name,g in groups.items()]


def budget_report(run,groups):
    audits={(r.get('run_case_id'),r.get('event_index')):r for r in rows(run/'gate_audit.jsonl',optional=True) if r.get('kind')=='query'}
    out=[]
    for arm,g in groups.items():
        metrics=[]
        for q in g.values():
            a=audits.get((q['run_case_id'],q['event_index']),{});b=a.get('retrieval_budget')
            if b:metrics.append(b)
        out.append({'arm':arm,'audited_queries':len(metrics),
            'mean_active_chunks':avg([b['active_chunks'] for b in metrics]),'mean_selected_chunks':avg([b['selected_chunks'] for b in metrics]),
            'mean_selected_chars':avg([b['selected_chars'] for b in metrics]),
            'queries_with_unselected_chunks':sum(b['unselected_active_chunks']>0 for b in metrics),
            'queries_all_active_chunks_returned':sum(b['unselected_active_chunks']==0 for b in metrics)})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--reference-run',type=Path,required=True);p.add_argument('--baseline-run',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    m,_=verify_manifests(a.run,a.reference_run,a.baseline_run)
    new=completed(a.run);old=completed(a.reference_run)
    if not new or any(x not in ARMS for x in new) or 'RAG-BGE' not in old:raise RuntimeError('Missing expected query groups')
    if set(new)!=set(m['settings']['arms']):print('WARNING: some planned arms have no completed queries; not a full comparison.')
    main_groups={'RAG-BGE':old['RAG-BGE'],**new};table=common_table(main_groups)
    all_groups={**old,**new}
    if a.baseline_run:
        for name,g in completed(a.baseline_run).items():
            if name in all_groups:raise ValueError('Overlapping arm label: '+name)
            all_groups[name]=g
    leaderboard=common_table(all_groups)
    pairs=[]
    for x,y in PAIRS:
        if x in main_groups and y in main_groups:
            r=paired(x,main_groups[x],y,main_groups[y])
            if r:pairs.append(r)
    detail=stages(a.reference_run,{'RAG-BGE':old['RAG-BGE']})+stages(a.run,new)
    fields=('literal_history_recall','literal_after_nli_recall','literal_admitted_recall','literal_active_recall','literal_reader_context_recall')
    summary=[{'arm':arm,'queries':len(g),**{k:avg([r[k] for r in detail if r['arm']==arm]) for k in fields}} for arm,g in main_groups.items()]
    a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/'matched_comparison.csv',table)
    write(a.output/'all_architectures_matched.csv',leaderboard)
    write(a.output/'paired_gate_effects.csv',pairs)
    write(a.output/'stage_literal_recall.csv',detail);write(a.output/'stage_summary.csv',summary)
    write(a.output/'retrieval_budget.csv',budget_report(a.run,new))
    print(f'Primary matched comparison: {table[0]["matched_queries"]} queries across {len(table)} arms')
    print(f'All-architecture intersection: {leaderboard[0]["matched_queries"]} queries across {len(leaderboard)} arms')
    print('Reports:',a.output,'| Literal recall is not argument F1. Final combined arm does not independently isolate OG.')

if __name__=='__main__':main()
