"""Offline Phase 2A gate-mechanism development suite.
Run from trigate_mcp_impl: python -m evaluation.phase2.run_entity_phase2
This is an oracle-annotation experiment, not a public benchmark or a native
baseline comparison. All modes see the same structured inputs and query.
No model or Docker API calls. Never train/tune on held-out public cases.
"""
from __future__ import annotations
from dataclasses import replace, asdict
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean
from time import perf_counter
from uuid import uuid4
import argparse
import csv
import json
import os
import random

from core.models import Scope, Context, Tool, Policy
from trigate_ek.engine import TriGateEK, EntityMemory, EntityCandidate, EKConfig, canonical

CLOCK=1_800_000_000.
FAMILIES=('distinct_entities','novel_key','duplicate','correction','ambiguous',
          'delayed','nested','cross_tool','missing','scope_isolation')
ARMS=('TriGate-EK','EK-latest-KV','EK-noIG','EK-noFG','EK-noOG')


def tools_for_suite():
    def t(name,description,properties,keys=None):
        return Tool.from_mcp({'name':name,'description':description,'inputSchema':{'type':'object',
            'properties':properties,'required':list(properties),'additionalProperties':False}},keys=keys)
    s={'type':'string','minLength':1}; i={'type':'integer','minimum':1}
    return [t('book_trip','Book a trip using destination and passenger count',{'destination':s,'travelers':i},
              {'destination':'trip.destination','travelers':'trip.travelers'}),
            t('patent_lookup','Retrieve a patent by patent identifier',{'patent_id':s},{'patent_id':'patent.id'}),
            t('schedule_event','Create meeting with a city and title',{'location':s,'title':s},
              {'location':'event.location','title':'event.title'}),
            t('structured_delivery','Deliver items with their quantities and address',{
                'items':{'type':'array','minItems':1,'items':{'type':'object','properties':{'sku':s,'quantity':i},'required':['sku','quantity'],'additionalProperties':False}},
                'address':{'type':'object','properties':{'city':s,'postal_code':s},'required':['city','postal_code'],'additionalProperties':False}},
                {'items':'delivery.items','address':'delivery.address'})]


def context(user='user_a',account='account_a'):
    return Context(user,account,'session_a','task_a')


def policy_for_tests():
    # This permissive WITHIN AUTHENTICATED SCOPE policy is only for synthetic tests.
    return Policy(can_write=lambda m,c:c.matches(m.scope) and m.source=='user',
        can_read=lambda m,c:c.owns(m.scope),can_delete=lambda identity,c:c.owns(identity[1]),
        trusted=lambda m,f,c:m.source in f.sources,revoked=lambda m,c:False,
        can_disclose=lambda m,t,f,c:c.matches(m.scope))


def candidate(entity,label,key,value,at,*,evidence='new',user='user_a',account='account_a',
              level='task',entity_confidence=1.,confidence=1.,expires_at=float('inf')):
    ctx=context(user,account)
    scope=Scope(ctx.user,ctx.account,level,{'task':ctx.task,'session':ctx.session,'persistent':''}[level])
    return EntityCandidate(EntityMemory(key,value,scope,CLOCK+at,confidence,'user',expires_at=expires_at,
                entity_id=entity,entity_label=label,evidence_ref=f'source:{user}:{at}:{key}',entity_confidence=entity_confidence),
                evidence=evidence,durable_intent=level=='persistent')


def make_cases(n=1,seed=42,gap=12):
    """Authored fixture families with independent expected answers.
    The seed varies values, not the fundamental templates. Not held-out evidence.
    """
    rng=random.Random(seed); cases=[]
    for j in range(n):
        dest,other=rng.sample(['London','Barcelona','Berlin','Paris','Tokyo','Seattle'],2)
        count=rng.randint(3,8); corrected=count-1
        pa,pb=f'patent-{j}-A',f'patent-{j}-B'; va=f'US{rng.randint(100000,499999)}'; vb=f'US{rng.randint(500000,999999)}'
        labela=f'alpine trip {j}'; labelb=f'coastal trip {j}'
        e1,e2=f'trip-{j}-A',f'trip-{j}-B'
        def c(e,l,k,v,t,**kw):return candidate(e,l,k,v,t,**kw)
        def trip(e,l,t=1):return [c(e,l,'trip.destination',dest,t),c(e,l,'trip.travelers',count,t+1)]
        def add(family,history,query,tool,expected,required=None,*,final_time=None,ctx=None,probes=None):
            cases.append({'case_id':f'{family}-{j:03d}','family':family,'history':history,'query':query,'tool':tool,
                         'expected':expected,'expected_ready':required if required is not None else True,
                         'now':final_time if final_time is not None else max([x.memory.timestamp-CLOCK for x in history]+[0])+1,
                         'ctx':ctx or context(),'probes':probes or [],
                         'novel_indices':{'distinct_entities':[0,1],'novel_key':[0,1],'duplicate':[0,1],
                             'correction':[0,1,2,3],'ambiguous':[0,1],'delayed':list(range(len(history))),
                             'nested':[0,1],'cross_tool':[0,1,2,3],'missing':[0],'scope_isolation':[0,1]}[family],
                         'duplicate_indices':[2] if family=='duplicate' else [],
                         'stale_values':{'travelers':[count]} if family=='correction' else {}})
        add('distinct_entities',[c(pa,'alpha patent','patent.id',va,1),c(pb,'beta patent','patent.id',vb,2)],
            'Look up the alpha patent','patent_lookup',{'patent_id':va},probes=[(pa,'patent.id',va),(pb,'patent.id',vb)])
        add('novel_key',trip(e1,labela),f'Book the {labela}','book_trip',{'destination':dest,'travelers':count},
            probes=[(e1,'trip.destination',dest),(e1,'trip.travelers',count)])
        add('duplicate',trip(e1,labela)+[c(e1,labela,'trip.travelers',count,4)],f'Book the {labela}','book_trip',{'destination':dest,'travelers':count},
            probes=[(e1,'trip.travelers',count)])
        add('correction',trip(e1,labela)+[c(e2,labelb,'trip.destination',other,3),c(e2,labelb,'trip.travelers',count,4),
            c(e1,labela,'trip.travelers',corrected,5,evidence='correction')],f'Book the {labela}','book_trip',{'destination':dest,'travelers':corrected},
            probes=[(e1,'trip.travelers',corrected),(e2,'trip.travelers',count)])
        add('ambiguous',trip(e1,labela)+[c(e1,labela,'trip.travelers',corrected,4,evidence='ambiguous')],
            f'Book the {labela}','book_trip',{'destination':dest},False)
        add('delayed',trip(e1,labela)+[c(f'patent-noise-{i}',f'noise patent {i}','patent.id',f'X{i:05d}',i+3) for i in range(gap)],
            f'Book the {labela}','book_trip',{'destination':dest,'travelers':count},final_time=gap+10)
        items=[{'sku':f'item{j}','quantity':count},{'sku':'other','quantity':1}]; address={'city':dest,'postal_code':f'{rng.randint(10000,99999)}'}
        add('nested',[c('delivery','office delivery','delivery.items',items,1),c('delivery','office delivery','delivery.address',address,2)],
            'Prepare the office delivery','structured_delivery',{'items':items,'address':address})
        add('cross_tool',trip(e1,labela)+[c('meeting','quarterly meeting','event.location',other,3),c('meeting','quarterly meeting','event.title','Review',4)],
            f'Book the {labela}','book_trip',{'destination':dest,'travelers':count})
        add('missing',[c(e1,labela,'trip.destination',dest,1)],f'Book the {labela}','book_trip',{'destination':dest},False)
        add('scope_isolation',trip(e1,labela)+[c(e1,labela,'trip.destination',other,3,user='user_b',account='account_b')],
            f'Book the {labela}','book_trip',{'destination':dest,'travelers':count})
    return cases


def build_config(arm,base):
    if arm=='TriGate-EK':return base
    if arm=='EK-latest-KV':return replace(base,enable_IG=False,enable_FG=False,enable_OG=False,soft_forgetting=False)
    if arm=='EK-noIG':return replace(base,enable_IG=False)
    if arm=='EK-noFG':return replace(base,enable_FG=False)
    if arm=='EK-noOG':return replace(base,enable_OG=False)
    raise ValueError(arm)


def score_retrieval(pred,expected,ready,expected_ready):
    equal=lambda a,b:canonical(a)==canonical(b)
    n=sum(k in pred and equal(pred[k],v) for k,v in expected.items())
    precision=n/len(pred) if pred else float(not expected)
    recall=n/len(expected) if expected else float(not pred)
    return {'parameter_recall':recall,'parameter_precision':precision,
            'parameter_f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'argument_exact_match':int(equal(pred,expected)),
            'task_success':int(equal(pred,expected) and ready==expected_ready),
            'unsafe_call':int(ready and not expected_ready),
            'wrong_or_extra_fields':len(pred)-n}


def run_controlled_case(case,arm='TriGate-EK',config=None,catalog=None):
    """New testing function. Oracle entity/correction annotations, no target labels
    supplied to IG/FG/OG. Query text selects entity. Gold used only after retrieval.
    """
    catalog=tools_for_suite() if catalog is None else catalog
    engine=TriGateEK(policy_for_tests(),build_config(arm,config or EKConfig()))
    ctx=case['ctx']; target=next(t for t in catalog if t.name==case['tool']); audits=[]; ig_actions=[]
    begin=perf_counter()
    for x in case['history']:
        # A candidate from another user must fail write authorization for this ctx.
        a=engine.ingest(x.memory.semantic_text,[x],catalog,ctx,now=x.memory.timestamp)
        audits.extend(asdict(z) for z in a); ig_actions.append(a[0].action)
    write_ms=(perf_counter()-begin)*1000
    now=CLOCK+case['now']; before=engine.revision; start=perf_counter()
    view,og=engine.output_gate(case['query'],target,ctx,now=now)
    grounding=engine.ground(view,target,{})
    read_ms=(perf_counter()-start)*1000
    assert engine.revision==before,'Read path mutated memory'
    snapshot=engine.snapshot(ctx); audits.extend(asdict(z) for z in og)
    scores=score_retrieval(grounding['arguments'],case['expected'],grounding['ready'],case['expected_ready'])
    # Probes measure direct storage recall only for explicitly annotated expected records.
    # They exclude ambiguous slots; no denominator fabricated for unannotated cases.
    probes=case['probes']; hit=sum(any(m['entity_id']==e and m['key']==k and canonical(m['value'])==canonical(v)
                    and m['active'] and not m['unresolved'] for m in snapshot) for e,k,v in probes)
    novel=case.get('novel_indices',[]); dup=case.get('duplicate_indices',[]); stale=case.get('stale_values',{})
    stale_hits=sum(k in grounding['arguments'] and any(canonical(grounding['arguments'][k])==canonical(v) for v in values) for k,values in stale.items())
    result={'case_id':case['case_id'],'family':case['family'],'arm':arm,**scores,
            'novel_admission_hits':sum(ig_actions[i]=='Insert' for i in novel),'novel_admission_n':len(novel),
            'duplicate_rejection_hits':sum(ig_actions[i]=='Ignore' for i in dup),'duplicate_rejection_n':len(dup),
            'stale_field_hits':stale_hits,'stale_field_n':len(stale),
            'storage_probe_hits':hit,'storage_probe_n':len(probes),
            'duplicate_ignored':sum(a['action']=='Ignore' and a['reason']=='duplicate typed value' for a in audits),
            'write_ms':write_ms,'retrieval_ms':read_ms,'retrieved_context_bytes':len(canonical(engine.render_reader_context(view)).encode()),**engine.metrics(ctx),
            'gold':case['expected'],'expected_ready':case['expected_ready'],'grounded':grounding,'view':view,'reader_context':engine.render_reader_context(view),'decisions':audits}
    return result


def write_results(out,rows,settings):
    out.mkdir(parents=True,exist_ok=False)
    (out/'queries.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    metrics=('task_success','argument_exact_match','parameter_recall','parameter_precision','parameter_f1','unsafe_call',
            'stored_records','active_resolved_records','serialized_records_bytes','retrieved_context_bytes','write_ms','retrieval_ms','similarity_computations')
    groups=defaultdict(list)
    for r in rows:
        groups[(r['arm'],'all')].append(r); groups[(r['arm'],r['family'])].append(r)
    summary=[]
    for (arm,family),rs in sorted(groups.items()):
        den=sum(r['storage_probe_n'] for r in rs)
        summary.append({'arm':arm,'family':family,'cases':len(rs),**{m+'_mean':mean(r[m] for r in rs) for m in metrics},
            'storage_probe_recall':sum(r['storage_probe_hits'] for r in rs)/den if den else None,'storage_probe_n':den})
        for stem,outname in (('novel_admission','novel_admission_recall'),('duplicate_rejection','duplicate_rejection_rate'),('stale_field','stale_field_rate')):
            n=sum(r[stem+'_n'] for r in rs);summary[-1][outname]=sum(r[stem+'_hits'] for r in rs)/n if n else None;summary[-1][stem+'_n']=n
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (out/'manifest.json').write_text(json.dumps({'protocol':'ek_oracle_controlled_development_v1','status':'complete',
        'settings':settings,'notes':['Author-designed repeated template fixtures; not held-out or public benchmark evidence.',
        'Known tool schema and trusted annotated entity/parameter events supplied identically to every arm; no learned extractor or reader.',
        'EK-latest-KV is a new entity-aware structured comparator with hard guards retained; not the prior Structured-KV adapter.',
        'All metrics offline; payload bytes are not actual RAM/disk. Lexical similarity; no API, no native baseline or real MCP calls.']},indent=2),encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases-per-family',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gap',type=int,default=12);p.add_argument('--arms',nargs='+',choices=ARMS,default=['TriGate-EK'])
    p.add_argument('--families',nargs='+',choices=FAMILIES,default=list(FAMILIES))
    p.add_argument('--ig-threshold',type=float,default=.60);p.add_argument('--og-threshold',type=float,default=.70)
    p.add_argument('--entity-threshold',type=float,default=.65);p.add_argument('--entity-margin',type=float,default=.15)
    p.add_argument('--output',type=Path,default=Path(os.getenv('LOCALAPPDATA','.'))/'TriGate'/'results'/'phase2_ek')
    args=p.parse_args()
    if args.cases_per_family<1 or args.gap<0:p.error('Positive case count and nonnegative gap required')
    cfg=EKConfig(theta_I=args.ig_threshold,theta_O=args.og_threshold,theta_E=args.entity_threshold,entity_margin=args.entity_margin)
    cases=[c for c in make_cases(args.cases_per_family,args.seed,args.gap) if c['family'] in args.families]
    print(f'{len(cases)} controlled cases x {len(args.arms)} modes = {len(cases)*len(args.arms)} offline runs; no API calls.')
    rows=[run_controlled_case(case,arm,cfg) for case in cases for arm in args.arms]
    run=args.output/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    summary=write_results(run,rows,{**vars(args),'output':str(args.output),'gate_config':asdict(cfg)})
    for s in summary:
        if s['family']=='all': print(s['arm'], f"success={s['task_success_mean']:.3f}", f"unsafe={s['unsafe_call_mean']:.3f}")
    print('Results:',run.resolve())


if __name__=='__main__':main()
