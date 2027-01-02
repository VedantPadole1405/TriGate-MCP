"""Four additive source-memory controls, replaying the same archived 20 cases.
No new router calls; saved raw RAG control reused. Dry run by default.
"""
from __future__ import annotations
import argparse, asyncio, importlib, inspect, os, random, sys
from pathlib import Path
from types import SimpleNamespace
from .run_slm_phase2 import sha, read_json, read_rows, write_json, build_plan, validate_gold, verify_code
from .run_rag_controls import exact_runner, load_plan
from .slm_adapter import SLMAdapter
from .slm_rag_control import CHUNK_CHARS, CONTEXT_CHARS, DENSE_WEIGHT
from .slm_rag_soft import ARMS, STAGES, RagSoftBackend, ATTRIBUTION_WEIGHT
from .slm_rag_models import BGE_MODEL, NLI_MODEL


def plan_ids(plan):
    return [{'dataset':c['dataset'],'case_id':c['case_id'],'repeat':r} for c,r,_ in plan]


def reference_check(base, reference, manifest, plan, here=None):
    """Do not compare a different reader, route, budget, or inspected cohort."""
    m=read_json(reference/'manifest.json')
    if m.get('gold_tool_oracle') is not False or m.get('rag_control_protocol')!='source-rag-controls-v1':
        raise RuntimeError('Reference must be the completed NORMAL first RAG-control run, not the oracle')
    if m.get('status')!='complete' or 'RAG-BGE' not in m.get('settings',{}).get('arms',[]):
        raise RuntimeError('Reference lacks a completed RAG-BGE control')
    if m.get('baseline_manifest_sha256')!=sha(base/'manifest.json') or m.get('baseline_routing_sha256')!=sha(base/'routing.jsonl'):
        raise RuntimeError('Reference baseline or saved routes changed')
    if m.get('evaluated_cases')!=plan_ids(plan):
        raise RuntimeError('Reference and new planned case/repeat IDs differ. Use the exact same cohort.')
    expected={'chunk_chars':CHUNK_CHARS,'max_context_chars':CONTEXT_CHARS,'top_k':manifest['settings']['top_k'],'dense_weight':DENSE_WEIGHT}
    if m.get('rag_context')!=expected or m['settings'].get('model')!=manifest['settings'].get('model'):
        raise RuntimeError('Reference reader/context configuration differs')
    here=Path(here) if here is not None else Path(__file__).resolve().parent
    hashes=m.get('rag_controls_sha256')
    if not hashes:raise RuntimeError('Reference source hashes missing')
    for name,digest in hashes.items():
        if Path(name).name!=name or not (here/name).is_file() or sha(here/name)!=digest:
            raise RuntimeError('Reference control dependency changed: '+name+'; restore archived code')
    reference_plan=build_plan([c for c,_,_ in { (c['dataset'],c['case_id']):(c,r,t) for c,r,t in plan}.values()],read_rows(reference/'routing.jsonl'))
    if plan_ids(reference_plan)!=plan_ids(plan) or any(a[2]!=b[2] for a,b in zip(plan,reference_plan)):
        raise RuntimeError('Reference per-event routes differ')
    validate_gold(plan,read_rows(reference/'queries.jsonl'))
    from .diagnose_slm_recall_v8 import completed
    raw=completed(reference).get('RAG-BGE',{})
    expected_queries={(c['dataset'],c['case_id'],r,i) for c,r,_ in plan for i,e in enumerate(c['events']) if e['kind']=='query'}
    if set(raw)!=expected_queries:raise RuntimeError('Reference RAG-BGE does not cover exactly the planned queries')
    return m


def encoder_reference(reference):
    """Pin cached revisions/precision when archived per-case metadata exists."""
    records=[read_json(p).get('models',{}) for p in reference.rglob('rag_control_metadata.json')]
    out={};revs={}
    for key in ('device','bge_precision','nli_precision','bge_max_seq_length','embedding_batch_size'):
        vals={r[key] for r in records if r.get(key) is not None}
        if len(vals)>1:raise RuntimeError('Reference encoder setting varies: '+key)
        if vals:out[key]=next(iter(vals))
    for repo in (BGE_MODEL,NLI_MODEL):
        vals={r.get('models',{}).get(repo) for r in records if r.get('models',{}).get(repo)}
        if len(vals)>1:raise RuntimeError('Reference model revision varies: '+repo)
        if vals:revs[repo]=next(iter(vals))
    out['models']=revs
    return out


def pin_encoder_reference(expected):
    for repo,var in ((BGE_MODEL,'TRIGATE_BGE_REVISION'),(NLI_MODEL,'TRIGATE_NLI_REVISION')):
        rev=expected['models'].get(repo)
        if rev:
            if os.environ.get(var) and os.environ[var]!=rev:raise RuntimeError('Model revision differs from reference: '+var)
            os.environ[var]=rev


def validate_encoder_metadata(expected,actual,uses_nli):
    for k,v in expected.items():
        if k=='models':
            for repo,rev in v.items():
                if repo==NLI_MODEL and not uses_nli:continue
                if actual.get('models',{}).get(repo)!=rev:raise RuntimeError('Encoder revision mismatch: '+repo)
        elif k=='nli_precision' and not uses_nli:continue
        elif actual.get(k)!=v:raise RuntimeError(f'Encoder configuration mismatch: {k}; expected {v!r}, got {actual.get(k)!r}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run',type=Path,required=True)
    p.add_argument('--reference-run',type=Path,required=True,help='Previous normal five-arm RAG run, e.g. C:\\normal')
    p.add_argument('--mem2act-root',type=Path,required=True)
    p.add_argument('--mem2act-registry',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args();args.all_cases=False
    if args.limit<1 or len(args.arms)!=len(set(args.arms)):p.error('Invalid limit or duplicate arms')
    args.baseline_run=args.baseline_run.resolve();base=args.baseline_run
    reference=args.reference_run.resolve();run=args.output.resolve()
    if any(run==old or old in run.parents for old in (base,reference)):p.error('Output must be separate from archived runs')
    manifest=read_json(base/'manifest.json');settings=manifest['settings']
    plan=load_plan(args,manifest)
    if not plan:raise RuntimeError('No selected cases')
    reference_manifest=reference_check(base,reference,manifest,plan)
    expected_models=encoder_reference(reference)
    if not expected_models['models'].get(BGE_MODEL) or not expected_models['models'].get(NLI_MODEL):
        print('WARNING: reference encoder revision metadata incomplete; exact encoder equivalence cannot be verified.')
    runner=exact_runner(manifest)
    sys.path.insert(0,str(Path(runner.__file__).resolve().parents[1]))
    p1=importlib.import_module(settings['phase1_module']);verify_code(manifest,runner,p1)
    if tuple(inspect.signature(runner.run_case).parameters)!=('case','arm','rep','run','p1','client','args','trace'):
        raise RuntimeError('Unsupported archived run_case signature')
    for fn in ('create','summarize','append'):
        if not callable(getattr(runner,fn,None)):raise RuntimeError('Archived runner missing '+fn)
    print('Matched runner:',runner.__file__)
    print(f'Plan: {len(plan)} case/repeats x {len(args.arms)} arms = {len(plan)*len(args.arms)} method-case runs')
    print('Arms:',', '.join(args.arms));print('Case IDs:',', '.join(c['case_id'] for c,_,_ in plan))
    print('Reader:',settings.get('model'),'| top_k:',settings.get('top_k'),'| normal saved routing; old RAG-BGE reused')
    print('Archived encoder settings:',expected_models)
    if not args.execute:
        print('Dry run: hashes, cohort, reference and routes verified; no model/service calls.');return
    if run.exists():p.error('Output already exists. Choose a new run directory.')
    pin_encoder_reference(expected_models)
    from openai import OpenAI
    opts=SimpleNamespace(**settings);opts.arms=list(args.arms);opts.output=run;opts.audit=True;opts.execute=True
    opts.mem2act_root=args.mem2act_root;opts.mem2act_registry=args.mem2act_registry
    async def create(arm,p1,client,args,tools,path):
        if arm not in STAGES:raise ValueError('Only registered soft control arms allowed')
        backend=RagSoftBackend(full_catalog=tuple(tools),path=path,top_k=args.top_k,ig_threshold=args.ig_threshold,arm=arm)
        try:validate_encoder_metadata(expected_models,backend.metadata['models'],STAGES[arm].nli)
        except Exception:backend.close();raise
        return SLMAdapter(backend,tools)
    here=Path(__file__).resolve().parent
    names=set(reference_manifest['rag_controls_sha256'])|{'run_rag_soft_controls.py','slm_rag_soft.py'}
    recorded={**manifest,'status':'running','settings':vars(opts),'baseline_run':str(base),
        'baseline_manifest_sha256':sha(base/'manifest.json'),'baseline_routing_sha256':sha(base/'routing.jsonl'),
        'reference_run':str(reference),'reference_manifest_sha256':sha(reference/'manifest.json'),
        'reference_query_sha256':sha(reference/'queries.jsonl'),'reference_cases_sha256':sha(reference/'cases.jsonl'),
        'evaluated_cases':plan_ids(plan),'rag_control_protocol':'source-rag-soft-controls-v1','routing_replayed':True,
        'gold_tool_oracle':False,'rag_controls_sha256':{name:sha(here/name) for name in sorted(names)},
        'development_only':True,'rag_context':reference_manifest['rag_context'],'reference_encoder_settings':expected_models,
        'soft_attribution_weight':ATTRIBUTION_WEIGHT,'notes':[*manifest.get('notes',[]),
        'Four new source-memory development arms. Original RAG-BGE is not rerun. Same chunks, BGE/BM25 base score, context budgets and reader.',
        'IG uses original rules-only synthetic source schema with relevance floor 0. FG uses the original explicit slot reconciler with lexical evidence; no NLI-based slot rejection. OG uses original rules-only hard contextual validation. No hard NLI cutoff; soft weight fixed at .15.',
        'No argument hints or production authorization claims. Original routing costs attributed, not newly incurred. Offline scoring only. No held-out claims.']}
    run.mkdir(parents=True,exist_ok=False);write_json(run/'manifest.json',recorded)
    old_create=runner.create;runner.create=create;client=None;failures=0
    async def execute():
        nonlocal failures
        for i,(case,rep,trace) in enumerate(plan,1):
            for j,(event,row) in enumerate(zip(case['events'],trace)):
                meta={'dataset':case['dataset'],'case_id':case['case_id'],'repeat':rep,'event_index':j,'kind':event['kind']}
                runner.append(run/'routing.jsonl',{**meta,**row})
            order=list(args.arms);random.Random(settings.get('seed',42)+rep*100003+i).shuffle(order)
            for arm in order:
                print(f'{i}/{len(plan)} {case["case_id"]} {arm}',flush=True)
                try:await runner.run_case(case,arm,rep,run,p1,client,opts,trace)
                except Exception as exc:
                    failures+=1;runner.append(run/'cases.jsonl',{'dataset':case['dataset'],'case_id':case['case_id'],'repeat':rep,'arm':arm,'status':'failed','error_type':type(exc).__name__})
                    print(f'FAILED {arm}: {type(exc).__name__}: {exc}',flush=True);raise
                finally:runner.summarize(run)
    try:
        client=OpenAI();asyncio.run(execute());recorded['status']='complete'
    except BaseException:
        recorded['status']='incomplete';raise
    finally:
        runner.create=old_create;recorded['failures']=failures;write_json(run/'manifest.json',recorded)
        if client is not None:client.close()
        print('Results:',run,flush=True)

if __name__=='__main__':main()
