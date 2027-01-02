"""Run matched RAG-first development controls on archived Mem2ActBench routes.
Default dry run. Normal arms are label-blind; --gold-tool is separate oracle.
"""
from __future__ import annotations
import argparse, asyncio, importlib, inspect, json, random, sys
from pathlib import Path
from types import SimpleNamespace
from .run_slm_phase2 import sha, read_json, read_rows, write_json, build_plan, validate_gold, verify_code
from .slm_adapter import SLMAdapter
from .slm_rag_control import ARMS, STAGES, RagControlBackend, CHUNK_CHARS, CONTEXT_CHARS, DENSE_WEIGHT


def exact_runner(manifest, folder=None):
    folder=Path(folder) if folder is not None else Path(__file__).resolve().parent
    digest=manifest.get('runner_sha256')
    if not digest:raise RuntimeError('Missing archived runner_sha256')
    matches=[p for p in sorted(folder.glob('*.py')) if p.stem.isidentifier() and sha(p)==digest]
    if not matches:raise RuntimeError('Exact baseline runner not found. Restore archived source; expected '+digest)
    return importlib.import_module(f'{__package__}.{matches[0].stem}')


def oracle_trace(case,trace):
    """Only query routes change. No gold arguments supplied. Separate diagnostic."""
    catalog={t['name'] for t in case['registry']}
    output=[]
    for event,row in zip(case['events'],trace):
        copied={**row,'shortlist':list(row['shortlist']),'candidates':list(row['candidates'])}
        if event['kind']=='query':
            target=event.get('target_tool')
            if target not in catalog:raise ValueError('Oracle query lacks a valid target tool')
            copied['shortlist']=[target]
            # Keep original candidates and attributed routing cost. Neither recall
            # nor routing latency is a normal result in this diagnostic.
        output.append(copied)
    return output


def load_plan(args,manifest):
    from .datasets import load_mem2act
    settings=manifest['settings']
    if settings.get('mem2act_registry') and args.mem2act_registry is None:
        raise RuntimeError('Original run used a custom registry; supply frozen --mem2act-registry')
    cases,audit=load_mem2act(args.mem2act_root,args.mem2act_registry)
    old=[x for x in manifest['datasets'] if x.get('dataset')=='Mem2ActBench']
    if len(old)!=1:raise RuntimeError('Missing unique archived dataset audit')
    for field in ('source_rows','history_rows','usable','rejected','registry_source'):
        if field in old[0] and audit.get(field)!=old[0][field]:raise RuntimeError('Dataset audit mismatch: '+field)
    plan=build_plan(cases,read_rows(args.baseline_run/'routing.jsonl'))
    declared=manifest.get('evaluated_cases')
    if declared:
        expected={(c['dataset'],c['case_id']) for c in declared if c['dataset']=='Mem2ActBench'}
        actual={(c['dataset'],c['case_id']) for c,_,_ in plan}
        if actual!=expected:raise RuntimeError('Saved routes differ from declared baseline cases')
    if args.all_cases:chosen=plan
    else:chosen=plan[:args.limit]
    validate_gold(chosen,read_rows(args.baseline_run/'queries.jsonl'))
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run',type=Path,required=True)
    p.add_argument('--mem2act-root',type=Path,required=True)
    p.add_argument('--mem2act-registry',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--limit',type=int,default=20,help='First N saved case/repeats; development only')
    p.add_argument('--all-cases',action='store_true',help='Explicit full development sweep; do not use to tune on heldout')
    p.add_argument('--gold-tool',action='store_true',help='Separate oracle diagnostic. Gold tool at query only; never gold args.')
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.limit<1 or len(args.arms)!=len(set(args.arms)):p.error('Invalid limit or duplicate arms')
    if args.gold_tool and args.all_cases:p.error('Oracle is limited to development subsets')
    args.baseline_run=args.baseline_run.resolve();base=args.baseline_run;run=args.output.resolve()
    if run==base or base in run.parents: p.error('Output must be separate from original baseline directory')
    manifest=read_json(base/'manifest.json');settings=manifest['settings']
    plan=load_plan(args,manifest)
    if not plan:raise RuntimeError('No selected cases')
    runner=exact_runner(manifest)
    sys.path.insert(0,str(Path(runner.__file__).resolve().parents[1]))
    p1=importlib.import_module(settings['phase1_module'])
    verify_code(manifest,runner,p1)
    if tuple(inspect.signature(runner.run_case).parameters)!=('case','arm','rep','run','p1','client','args','trace'):
        raise RuntimeError('Unsupported archived run_case signature')
    for fn in ('create','summarize','append'):
        if not callable(getattr(runner,fn,None)):raise RuntimeError('Archived runner missing '+fn)
    print('Matched runner:',runner.__file__)
    print(f'Plan: {len(plan)} case/repeats x {len(args.arms)} arms = {len(plan)*len(args.arms)} method-case runs')
    print('Arms:',', '.join(args.arms))
    print('Case IDs:',', '.join(c['case_id'] for c,_,_ in plan))
    print('Reader:',settings.get('model'),'| top_k:',settings.get('top_k'),'| mode:', 'ORACLE (separate diagnostic)' if args.gold_tool else 'normal saved routing')
    print('No fresh router calls. Memory path encoder-only; reader API billable.')
    if not args.execute:
        print('Dry run: hashes verified; no encoder weights loaded, no model/service calls.');return
    if run.exists():p.error('Output already exists. Choose a new run directory.')
    from openai import OpenAI
    opts=SimpleNamespace(**settings);opts.arms=list(args.arms);opts.output=run;opts.audit=True;opts.execute=True
    opts.mem2act_root=args.mem2act_root;opts.mem2act_registry=args.mem2act_registry
    # Use exact archived scoring/reader functions, but no original native adapter.
    async def create(arm,p1,client,args,tools,path):
        if arm not in STAGES:raise ValueError('Only registered source RAG arms allowed')
        backend=RagControlBackend(full_catalog=tuple(tools),path=path,top_k=args.top_k,ig_threshold=args.ig_threshold,arm=arm)
        return SLMAdapter(backend,tools)
    source_names=('run_rag_controls.py','slm_rag_control.py','slm_rag_models.py','slm_encoders.py','slm_extractor_v7.py','slm_retrieval.py','slm_schema_binding.py','slm_adapter.py','run_slm_phase2.py')
    here=Path(__file__).resolve().parent
    recorded={**manifest,'status':'running','settings':vars(opts),'baseline_run':str(base),
        'baseline_manifest_sha256':sha(base/'manifest.json'),'baseline_routing_sha256':sha(base/'routing.jsonl'),
        'evaluated_cases':[{'dataset':c['dataset'],'case_id':c['case_id'],'repeat':r} for c,r,_ in plan],
        'rag_control_protocol':'source-rag-controls-v1','routing_replayed':True,'gold_tool_oracle':args.gold_tool,
        'rag_controls_sha256':{name:sha(here/name) for name in source_names},'development_only':True,
        'rag_context':{'chunk_chars':CHUNK_CHARS,'max_context_chars':CONTEXT_CHARS,'top_k':opts.top_k,'dense_weight':DENSE_WEIGHT},
        'notes':[*manifest.get('notes',[]),'Development source RAG controls. Same chunking, ranking and context budget. Only NLI/IG/FG/OG added successively.',
            'Source-level synthetic IG and weighted contextual OG; FG on explicit slots only. No direct argument hints or production safety claim.',
            'Original routing costs are attributed, not incurred. Mem2ActBench offline scoring. No baseline reruns.',
            'Gold-tool mode is an oracle diagnostic; never compare its routing metrics/cost/accuracy to normal arms as a leaderboard.' if args.gold_tool else 'Normal label-blind saved routes.']}
    run.mkdir(parents=True,exist_ok=False);write_json(run/'manifest.json',recorded)
    old_create=runner.create;runner.create=create
    client=None;failures=0
    async def execute():
        nonlocal failures
        for i,(case,rep,original) in enumerate(plan,1):
            trace=oracle_trace(case,original) if args.gold_tool else original
            for j,(event,row) in enumerate(zip(case['events'],trace)):
                meta={'dataset':case['dataset'],'case_id':case['case_id'],'repeat':rep,'event_index':j,'kind':event['kind']}
                runner.append(run/'routing.jsonl',{**meta,**row})
                if args.gold_tool:runner.append(run/'original_routing.jsonl',{**meta,**original[j]})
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
