"""Offline matched comparisons, literal coverage, paired wins/losses.
Gold-tool results are never mixed with the normal leaderboard.
"""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from .diagnose_slm_recall_v8 import rows,completed,leaves,coverage,avg
from .slm_rag_control import ARMS

METRICS=('task_success','tool_selection_correct','parameter_exact_match','parameter_f1','serialized_records_bytes','memory_context_bytes','retrieval_ms','reader_input_tokens','reader_output_tokens','internal_input_tokens','internal_output_tokens','internal_model_calls','known_total_input_tokens','known_total_output_tokens','router_input_tokens_since_query','embedding_tokens_since_query','write_plus_query_ms')

def manifest(run):return json.loads((run/'manifest.json').read_text(encoding='utf-8-sig'))
def write(path,records):
    if not records:return
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));writer.writeheader();writer.writerows(records)

def same_labels(a,b,ks,*,check_route=True):
    for k in ks:
        for field in ('expected_tool','expected_action','gold_arguments')+ (('shortlist',) if check_route else ()):
            if field not in a[k] or field not in b[k] or a[k][field]!=b[k][field]:raise ValueError(f'Mismatched {field} for {k}')

def row_metrics(name,group,ks):
    return {'arm':name,'matched_queries':len(ks),**{m:avg([group[k].get(m) for k in sorted(ks)]) for m in METRICS},
            'successful_tasks':sum(group[k].get('task_success',0)==1 for k in ks)}

def paired(a_name,a,b_name,b,*,check_route=True):
    ks=set(a)&set(b)
    if not ks:return None
    same_labels(a,b,ks,check_route=check_route)
    av=[a[k]['task_success'] for k in ks];bv=[b[k]['task_success'] for k in ks]
    return {'reference':a_name,'candidate':b_name,'matched_queries':len(ks),
            'reference_task_success':mean(av),'candidate_task_success':mean(bv),'delta_pp':100*(mean(bv)-mean(av)),
            'candidate_wins':sum(y>x for x,y in zip(av,bv)),'candidate_losses':sum(y<x for x,y in zip(av,bv)),
            'ties':sum(y==x for x,y in zip(av,bv)),
            'reference_parameter_f1':avg([a[k].get('parameter_f1') for k in ks]),'candidate_parameter_f1':avg([b[k].get('parameter_f1') for k in ks])}

def stages(run,groups):
    audits=defaultdict(list)
    for r in rows(run/'gate_audit.jsonl',optional=True):audits[r.get('run_case_id')].append(r)
    output=[]
    for arm,group in groups.items():
        for k,q in group.items():
            a=audits.get(q['run_case_id'],[])
            chunks=[c for r in a if r.get('kind')=='message' and r['event_index']<q['event_index'] for c in r.get('rag_chunks',[])]
            query=next((r for r in reversed(a) if r.get('kind')=='query' and r['event_index']==q['event_index']),None)
            vals=list(leaves(q.get('gold_arguments')))
            output.append({'arm':arm,'case_id':q['case_id'],'repeat':q['repeat'],'event_index':q['event_index'],
                'task_success':q.get('task_success'),'literal_history_recall':coverage(vals,[c['clause'] for c in chunks]) if chunks else None,
                'literal_after_nli_recall':coverage(vals,[c['clause'] for c in chunks if c['decision']!='reject_attribution']) if chunks else None,
                'literal_admitted_recall':coverage(vals,[c['clause'] for c in chunks if c['ig_admitted']]) if chunks else None,
                'literal_active_recall':coverage(vals,query.get('active_sources')) if query else None,
                'literal_reader_context_recall':coverage(vals,query.get('retrieved_context')) if query else None,
                'chunks':len(chunks),'admitted':sum(bool(c['ig_admitted']) for c in chunks),
                'rejected_nli':sum(c['decision']=='reject_attribution' for c in chunks),'rejected_ig':sum(c['decision']=='reject_ig' for c in chunks),
                'fg_actions':sum(len([g for g in r.get('gate_audit',[]) if g.get('gate')=='FG']) for r in a if r['event_index']<q['event_index']),
                'og_examined':len(query.get('gate_audit',[])) if query else None})
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--baseline-run',type=Path);p.add_argument('--normal-run',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();m=manifest(a.run);groups=completed(a.run)
    if not groups:raise RuntimeError('No completed queries')
    oracle=bool(m.get('gold_tool_oracle'))
    if oracle and a.baseline_run:p.error('Oracle cannot be combined with normal baseline leaderboard')
    if not oracle and a.normal_run:p.error('--normal-run is for oracle diagnostics only')
    if a.baseline_run:
        from .run_slm_phase2 import sha
        if sha(a.baseline_run/'manifest.json')!=m['baseline_manifest_sha256']:raise RuntimeError('Baseline manifest mismatch')
        if sha(a.baseline_run/'routing.jsonl')!=m['baseline_routing_sha256']:raise RuntimeError('Baseline routing mismatch')
    a.output.mkdir(parents=True,exist_ok=False)
    if oracle:
        report=[]
        if a.normal_run:
            n=manifest(a.normal_run)
            if n.get('gold_tool_oracle') or n.get('baseline_manifest_sha256')!=m.get('baseline_manifest_sha256') or n.get('baseline_routing_sha256')!=m.get('baseline_routing_sha256') or n.get('rag_controls_sha256')!=m.get('rag_controls_sha256'):
                raise RuntimeError('Oracle/normal source protocol mismatch')
            normal=completed(a.normal_run)
            for arm in groups:
                if arm in normal:
                    r=paired(arm+' normal',normal[arm],arm+' oracle',groups[arm],check_route=False)
                    if r:report.append(r)
        write(a.output/'oracle_matched_diagnostic.csv',report)
        write(a.output/'oracle_results.csv',[{k:v for k,v in row_metrics(arm,g,set(g)).items() if k in ('arm','matched_queries','task_success','tool_selection_correct','parameter_exact_match','parameter_f1','successful_tasks')} for arm,g in groups.items()])
    else:
        merged=dict(groups)
        if a.baseline_run:
            for name,g in completed(a.baseline_run).items():
                if name in merged:raise ValueError('Overlapping arm label '+name)
                merged[name]=g
        # Common complete query intersection across all included arms. Report
        # coverage loss rather than silently comparing different denominators.
        ks=set.intersection(*(set(g) for g in merged.values()))
        if not ks:raise RuntimeError('No common completed queries across all arms')
        first=next(iter(merged.values()))
        for g in merged.values():same_labels(first,g,ks)
        table=[{**row_metrics(name,g,ks),'available_completed_queries':len(g)} for name,g in merged.items()]
        write(a.output/'matched_comparison.csv',table)
        pairs=[]
        for x,y in zip(ARMS,ARMS[1:]):
            if x in groups and y in groups:
                r=paired(x,groups[x],y,groups[y]);
                if r:pairs.append(r)
        if ARMS[0] in groups and ARMS[-1] in groups:
            r=paired(ARMS[0],groups[ARMS[0]],ARMS[-1],groups[ARMS[-1]])
            if r:pairs.append(r)
        write(a.output/'paired_gate_effects.csv',pairs)
        print(f'Matched comparison: {len(ks)} queries across {len(merged)} arms')
    details=stages(a.run,groups);write(a.output/'stage_literal_recall.csv',details)
    names=('literal_history_recall','literal_after_nli_recall','literal_admitted_recall','literal_active_recall','literal_reader_context_recall')
    write(a.output/'stage_summary.csv',[{'arm':arm,'queries':len(g),**{key:avg([r[key] for r in details if r['arm']==arm]) for key in names}} for arm,g in groups.items()])
    print('Reports:',a.output,'| Literal coverage is not argument F1; oracle kept separate.')

if __name__=='__main__':main()
