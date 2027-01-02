"""Export blinded manual-review worksheets; never feed adjudications into a run.

Candidate correctness is not equivalent to matching the final gold arguments:
irrelevant but true facts can be valid admissions. Review the original source,
field meaning, entity association, typed value and evidence of correction.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv,json
from collections import Counter


def lines(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def write(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def export(path,out):
    out.mkdir(parents=True,exist_ok=True);cand=[];mappings=[]
    for r in lines(path):
        if r.get('arm') not in ('TriGate-EK','Structured-EKV'):continue
        a=r.get('gate_audit',{});a=a if isinstance(a,dict) else {}
        base={k:r.get(k) for k in ('dataset','case_id','arm','repeat','event_index')}
        links={x['candidate_index']:x for x in a.get('links',[]) if 'candidate_index' in x}
        rejected={x['candidate_index']:x.get('code') for x in a.get('rejection_details',[]) if 'candidate_index' in x}
        if r.get('kind')=='message':
            proposals=a.get('proposals',r.get('extracted',{}).get('candidates',[]) if isinstance(r.get('extracted'),dict) else [])
            for i,p in enumerate(proposals):
                l=links.get(i,{});admitted=l.get('admitted')
                # Old audits lacked decision linkage; don't fabricate an admission label.
                if admitted is None and i in rejected:admitted=False
                cand.append({**base,'candidate_index':i,'source_message':r.get('source_message',''),
                    'tool':p.get('tool'),'field':p.get('field'),'value_json':p.get('value_json',json.dumps(p.get('value'),ensure_ascii=False)),
                    'quote':p.get('quote'),'proposed_label':p.get('entity_label'),'linked_label':l.get('entity_label'),
                    'entity_id':l.get('entity_id'),'link_method':l.get('link_method'),'evidence':p.get('evidence'),
                    'ig_action':l.get('ig_action'),'fg_action':l.get('fg_action'),'rejection_code':rejected.get(i,''),
                    'admitted':'yes' if admitted is True else 'no' if admitted is False else 'unknown',
                    'supported_value_field_entity':'','review_notes':''})
        for m in a.get('semantic_key_mappings',[])+a.get('query_field_alignment',[]):
            mappings.append({**base,**{k:m.get(k) for k in ('tool','field','key','method','best_tool','best_field','best_score','runner_up_score')},
                'mapping_correct':'','review_notes':''})
    base=['dataset','case_id','arm','repeat','event_index']
    write(out/'candidate_review.csv',cand,base+['candidate_index','source_message','tool','field','value_json','quote','proposed_label','linked_label','entity_id','link_method','evidence','ig_action','fg_action','rejection_code','admitted','supported_value_field_entity','review_notes'])
    write(out/'key_mapping_review.csv',mappings,base+['tool','field','key','method','best_tool','best_field','best_score','runner_up_score','mapping_correct','review_notes'])
    print(json.dumps({'candidate_rows':len(cand),'mapping_rows':len(mappings),'unknown_admission_labels':sum(x['admitted']=='unknown' for x in cand)},indent=2))


def summarize(out):
    def read(name):
        with (out/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    rows=read('candidate_review.csv');mappings=read('key_mapping_review.csv');result={}
    for arm in sorted({x['arm'] for x in rows}):
        rr=[x for x in rows if x['arm']==arm];aa=[x for x in rr if x['admitted'].lower()=='yes'];reviewed=[x for x in aa if x['supported_value_field_entity'].lower() in ('yes','no')];false=sum(x['supported_value_field_entity'].lower()=='no' for x in reviewed)
        all_reviewed=[x for x in rr if x['supported_value_field_entity'].lower() in ('yes','no') and x['admitted'].lower() in ('yes','no')]
        supported=[x for x in all_reviewed if x['supported_value_field_entity'].lower()=='yes']
        mm=[x for x in mappings if x['arm']==arm and x['method'] in ('semantic_match','query_semantic_match')];mr=[x for x in mm if x['mapping_correct'].lower() in ('yes','no')];correct=sum(x['mapping_correct'].lower()=='yes' for x in mr)
        result[arm]={'proposals':len(rr),'known_admissions':len(aa),'unknown_admissions':sum(x['admitted'].lower()=='unknown' for x in rr),
            'reviewed_admissions':len(reviewed),'false_admissions':false,'false_admission_rate_reviewed':false/len(reviewed) if reviewed else None,
            'reviewed_supported_proposals':len(supported),'supported_proposal_admission_rate':sum(x['admitted'].lower()=='yes' for x in supported)/len(supported) if supported else None,
            'semantic_matches':len(mm),'reviewed_semantic_matches':len(mr),'mapping_precision_reviewed':correct/len(mr) if mr else None}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--summarize',action='store_true');args=p.parse_args()
    if args.summarize:summarize(args.out)
    elif args.audit:export(args.audit,args.out)
    else:p.error('Supply --audit or --summarize')
