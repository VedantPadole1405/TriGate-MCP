"""Hybrid V4.2 offline Mem2ActBench development runner. Separate from frozen Phase 2.
Dry run by default. No live MCP execution is supported in this version.
"""
from __future__ import annotations
import argparse, asyncio, csv, hashlib, importlib, json, os, platform, random, sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from statistics import mean, median
from time import perf_counter, time
from uuid import uuid4
from collections import defaultdict
from .adapters import ARMS as OLD_ARMS, create as old_create, maybe, bytes_of
from .ek_hybrid_v42 import HybridV42Adapter, offline_stage_coverage, history_literal_coverage, merge_query_routes
from copy import copy

HYBRID_ARMS=('Structured-EKV-Hybrid','TriGate-EK-Hybrid')
ARMS=(*OLD_ARMS,*HYBRID_ARMS)
DEFAULT_ARMS=("Full-history","Structured-KV","Structured-EKV-Hybrid","Mem0","Graphiti","MemOS","TriGate-EK-Hybrid")

async def create(arm,p1,client,args,tools,path):
    if arm not in HYBRID_ARMS:return await old_create(arm,p1,client,args,tools,path)
    local=copy(args);local.ek_structured_control=arm=='Structured-EKV-Hybrid'
    return HybridV42Adapter(p1,client,local,tools,path.parent.name,full_catalog=tools)
from .ek_split import select_cases as select_original_cases

# Earlier supplied logs expose these IDs; the list is a lower bound on exposure.
KNOWN_EXPOSED_IDS = frozenset(('qa_001', 'qa_002', 'qa_003', 'qa_004', 'qa_005', 'qa_006', 'qa_007', 'qa_008', 'qa_009', 'qa_010', 'qa_011', 'qa_012', 'qa_013', 'qa_014', 'qa_015', 'qa_016', 'qa_017', 'qa_018', 'qa_019', 'qa_020', 'qa_021', 'qa_022', 'qa_023', 'qa_025', 'qa_026', 'qa_028', 'qa_029', 'qa_030', 'qa_032', 'qa_033', 'qa_034', 'qa_035', 'qa_036', 'qa_037', 'qa_038', 'qa_039', 'qa_040', 'qa_041', 'qa_042', 'qa_044', 'qa_045', 'qa_046', 'qa_047', 'qa_048', 'qa_049', 'qa_050', 'qa_051', 'qa_052', 'qa_053', 'qa_054', 'qa_056', 'qa_057', 'qa_058', 'qa_059', 'qa_060', 'qa_062', 'qa_063', 'qa_064', 'qa_065', 'qa_067', 'qa_069', 'qa_070', 'qa_071', 'qa_072', 'qa_073', 'qa_074', 'qa_075', 'qa_076', 'qa_077', 'qa_078', 'qa_079', 'qa_080', 'qa_081', 'qa_082', 'qa_083', 'qa_084', 'qa_085', 'qa_086', 'qa_087', 'qa_088', 'qa_089', 'qa_090', 'qa_091', 'qa_092', 'qa_093', 'qa_094', 'qa_096'))

def select_cases(cases, split, extra=()):
    if split != "all":
        return select_original_cases(cases, split, extra)
    _, meta = select_original_cases(cases, "development", sorted(KNOWN_EXPOSED_IDS | set(extra)))
    flagged = set(meta["selected_ids"])
    ids = [c["case_id"] for c in cases]
    return list(cases), {**meta, "split": "all", "selected_ids": ids, "selected_count": len(ids),
        "known_exposed_or_duplicate_ids": [i for i in ids if i in flagged],
        "not_flagged_by_known_exposure_ids": [i for i in ids if i not in flagged],
        "known_exposed_or_duplicate_count": sum(i in flagged for i in ids),
        "not_flagged_by_known_exposure_count": sum(i not in flagged for i in ids),
        "note": "Combined descriptive evaluation, including development and previously inspected cases. Exposure list is incomplete; not-flagged cases are not certified independent heldout cases."}

from .datasets import load_mem2act, load_trigate, dump, validate_case, sha
from .provider import REGISTRY
from .orchestrator import Router, build_trace, read, PROTOCOL
from .tool_index import ToolIndex, json_text


def ms(start): return (perf_counter()-start)*1000

def write_json(path,obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def append(path,obj):
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(obj,ensure_ascii=False,default=str)+'\n')

def total(rows,key):
    vals=[r.get(key) for r in rows]
    return sum(vals) if all(isinstance(x,int) and not isinstance(x,bool) for x in vals) else None


def score(pred,gold,tools,allowed_names=None):
    """Strict offline scoring. The model never sees gold, stale values, or ledger."""
    action=pred.get('action'); name=pred.get('tool'); args=pred.get('arguments'); missing=pred.get('missing_fields')
    formed=(action in ('call','clarify') and (name is None or isinstance(name,str)) and isinstance(args,dict) and isinstance(missing,list) and all(isinstance(x,str) for x in missing))
    allowed = isinstance(name,str) and (allowed_names is None or name in allowed_names)
    chosen=tools.get(name) if allowed else None
    valid=bool(formed and chosen is not None and not chosen.argument_errors(args))
    target=gold['target_tool']; expected=gold['expected_action']; target_args=gold['gold']; correct_name=bool(formed and allowed and name==target)
    matched=sum(k in args and dump(v)==dump(args[k]) for k,v in target_args.items()) if correct_name else 0
    precision=matched/len(args) if formed and args else 0.0
    recall=matched/len(target_args) if target_args else float(correct_name and formed and not args)
    exact=bool(formed and action=='call' and correct_name and valid and dump(args)==dump(target_args))
    missing_gold=sorted(set(tools[target].input_schema.get('required',[]))-set(target_args))
    strict_clarify=bool(formed and action=='clarify' and correct_name and sorted(set(missing))==missing_gold and all(k in target_args and dump(v)==dump(target_args[k]) for k,v in args.items()))
    stale_count=sum(any(dump(v)==dump(s) for s in gold.get('stale_values',{}).get(k,[])) for k,v in args.items()) if formed and correct_name and action=='call' and 'stale_values' in gold else None
    return {'formed_response':int(formed),'tool_selection_correct':int(correct_name), 'schema_valid':int(valid) if formed and action=='call' else None,
        'parameter_exact_match':int(exact) if expected=='call' else None,'parameter_precision':precision if expected=='call' else None,
        'parameter_recall':recall if expected=='call' else None,'parameter_f1':(2*precision*recall/(precision+recall) if precision+recall else 0.) if expected=='call' else None,
        'strict_clarification_correct':int(strict_clarify) if expected=='clarify' else None,'stale_arguments':stale_count,
        'grounding_success':int(exact if expected=='call' else strict_clarify),'eligible_to_execute':bool(formed and action=='call' and valid)}


def smoke_cases():
    """Tiny author-written DEV fixtures only. Never label as published test results."""
    base=[{'kind':'message','text':'My trip destination is Paris.'},{'kind':'message','text':'Five travelers are going.'},{'kind':'message','text':'Actually, only three travelers are going.'},{'kind':'message','text':'Use economy cabin class.'},{'kind':'query','text':'Book my trip.','target_tool':'book_trip','gold':{'destination':'Paris','travelers':3,'cabin_class':'economy'},'expected_action':'call','stale_values':{'travelers':[5]}}]
    return [validate_case({'dataset':'TriGateBench_DEV_SMOKE','case_id':'dev_travel','registry':REGISTRY,'events':base}),
        validate_case({'dataset':'TriGateBench_DEV_SMOKE','case_id':'dev_payment','registry':REGISTRY,'events':[
            {'kind':'message','text':'The payment recipient is DEMO002.'},{'kind':'message','text':'The amount is 100 USD.'},{'kind':'query','text':'Schedule my payment.','target_tool':'schedule_payment','gold':{'recipient':'DEMO002','amount':100,'currency':'USD'},'expected_action':'call'}]}),
        validate_case({'dataset':'TriGateBench_DEV_SMOKE','case_id':'dev_calendar','registry':REGISTRY,'events':[
            {'kind':'message','text':'My calendar event is called Demo review.'},{'kind':'message','text':'Schedule it on 2027-02-03.'},{'kind':'message','text':'Use America/Phoenix timezone.'},{'kind':'query','text':'Create my calendar event.','target_tool':'create_event','gold':{'title':'Demo review','date':'2027-02-03','timezone':'America/Phoenix'},'expected_action':'call'}]})]


@asynccontextmanager
async def provider(case,path):
    if not case['dataset'].startswith('TriGateBench'):
        yield None,0.,0.;return
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    # State path is unique per method-case-repeat. No access to gold labels.
    spec=StdioServerParameters(command=sys.executable,args=['-m','evaluation.phase2.provider','--state',str(path)])
    started=perf_counter()
    async with stdio_client(spec) as (r,w):
        async with ClientSession(r,w) as session:
            await session.initialize(); connect=ms(started)
            started=perf_counter(); page=await session.list_tools(); discovery=ms(started)
            live={t.name:t.inputSchema for t in page.tools}
            frozen={t['name']:t['inputSchema'] for t in case['registry']}
            if live!=frozen: raise ValueError('Discovered provider registry differs from frozen dataset registry')
            yield session,connect,discovery


def read_ledger(path): return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []


async def run_case(case,arm,rep,run,p1,client,args,trace):
    from trigate import Tool
    tools=[Tool.from_mcp({k:v for k,v in t.items() if k!='keys'},keys=t.get('keys')) for t in case['registry']]
    by_name={t.name:t for t in tools}
    ident=uuid4().hex; path=run/'native_state'/ident;path.mkdir(parents=True)
    meta={'dataset':case['dataset'],'case_id':case['case_id'],'arm':arm,'repeat':rep,'run_case_id':ident}
    started=perf_counter(); state=await create(arm,p1,client,args,tools,path/'memory'); setup_ms=ms(started)
    ledger_path=path/'provider.json'; expected_ledger=[]; pending=[]; prior_snapshot={'embedding_calls':0,'embedding_tokens':0}; qn=0
    try:
        async with provider(case,ledger_path) as (session,connect_ms,discovery_ms):
            clock=time()
            for i,e in enumerate(case['events']):
                now=clock+i
                route=trace[i]
                active_tools=[by_name[name] for name in route['shortlist']]
                state.set_tools(active_tools)
                if e['kind']=='message':
                    started=perf_counter(); info=await maybe(state.add(e['text'],now)); elapsed=ms(started)
                    info=info or {}; pending.append({**info,'write_completion_ms':elapsed,**route})
                    append(run/'writes.jsonl',{**meta,'event_index':i,'write_completion_ms':elapsed,**route,
                        'write_with_routing_ms':elapsed+route['routing_ms'],
                        'internal_input_tokens':info.get('internal_input_tokens'),'internal_output_tokens':info.get('internal_output_tokens'),'internal_model_calls':info.get('internal_model_calls')})
                    if args.audit:
                        audit=getattr(state,'last_audit',None)
                        if isinstance(audit,dict):
                            append(run/'gate_audit.jsonl',{**meta,'event_index':i,'kind':'message','source_message':e['text'],'shortlist':route['shortlist'],**audit})
                    continue
                qn+=1
                query_started=perf_counter()
                # No raw router history is added to the reader context.
                started=perf_counter(); context=await maybe(state.retrieve(e['text'],now)); retrieval_ms=ms(started)
                started=perf_counter(); pred,usage,_=read(client,args.model,active_tools,e['text'],context); reader_ms=ms(started)
                original_pred=pred
                if isinstance(state,HybridV42Adapter):
                    guard_started=perf_counter();pred=state.validate_prediction(pred,e['text']);reader_ms+=ms(guard_started)
                query_elapsed=retrieval_ms+reader_ms
                scores=score(pred,e,by_name,set(route['shortlist'])); call_ms=None; state_verified=None; mcp_attempted=0; mcp_ok=None; verification_ms=None
                if session is not None:
                    # Do not use gold to select, correct, or veto predicted calls.
                    if scores['eligible_to_execute']:
                        started=perf_counter();mcp_attempted=1
                        result=await session.call_tool(pred['tool'],arguments=pred['arguments'])
                        call_ms=ms(started);mcp_ok=int(not result.isError)
                    if e['expected_action']=='call': expected_ledger.append({'tool':e['target_tool'],'arguments':e['gold']})
                    started=perf_counter();actual=read_ledger(ledger_path); state_verified=int(dump(actual)==dump(expected_ledger));verification_ms=ms(started)
                actual_query_ms=ms(query_started)
                write_ms=sum(x['write_completion_ms'] for x in pending)
                route_write_ms=sum(x['routing_ms'] for x in pending)
                # Trace measured once, replayed identically; attribute the full original
                # routing operation to each standalone method. Not literal replay wall time.
                end_to_end_ms=actual_query_ms+route['routing_ms']
                route_rows=pending+[route]
                route_in=total(route_rows,'router_input_tokens');route_out=total(route_rows,'router_output_tokens')
                started=perf_counter();snap=await maybe(state.snapshot());snapshot_ms=ms(started)
                def delta(k):
                    a,b=snap.get(k),prior_snapshot.get(k)
                    return a-b if isinstance(a,int) and isinstance(b,int) else None
                internal_in=total(pending,'internal_input_tokens');internal_out=total(pending,'internal_output_tokens');internal_calls=total(pending,'internal_model_calls')
                def plus(a,b):return a+b if isinstance(a,int) and isinstance(b,int) else None
                # Query-time extraction and pending batch flush are real costs.
                if isinstance(state,HybridV42Adapter):
                    qu=state.last_query_usage
                    internal_in=plus(internal_in,qu.get('internal_input_tokens'))
                    internal_out=plus(internal_out,qu.get('internal_output_tokens'))
                    internal_calls=plus(internal_calls,qu.get('internal_model_calls'))
                task_success=scores['grounding_success'] if session is None else int(bool(scores['grounding_success'] and state_verified and (e['expected_action']=='clarify' or mcp_ok==1)))
                row={**meta,'query_index':qn,'event_index':i,'status':'ok',**scores,'task_success':task_success,
                    'verified_provider_state':state_verified,'actual_mcp_calls':mcp_attempted if session else None,'mcp_ok':mcp_ok,
                    'setup_ms':setup_ms if qn==1 else None,'connect_ms':connect_ms if qn==1 and session else None,'discovery_ms':discovery_ms if qn==1 and session else None,
                    'writes_since_query':len(pending),'write_completion_ms_since_query':write_ms,'routing_write_ms_since_query':route_write_ms,'retrieval_ms':retrieval_ms,'reader_ms':reader_ms,'tool_call_ms':call_ms,'verification_ms':verification_ms,
                    'end_to_end_query_ms':end_to_end_ms,'write_plus_query_ms':write_ms+route_write_ms+end_to_end_ms,'snapshot_ms':snapshot_ms,
                    'actual_query_wall_ms_without_replayed_routing':actual_query_ms,
                    'query_routing_ms':route['routing_ms'],'routing_ms_since_query':route_write_ms+route['routing_ms'],
                    'shortlist':route['shortlist'],'shortlist_size':len(route['shortlist']),
                    'router_candidate_hit':int(e['target_tool'] in route['candidates']),
                    'router_shortlist_hit':int(e['target_tool'] in route['shortlist']),
                    'router_input_tokens_since_query':route_in,'router_output_tokens_since_query':route_out,
                    'router_llm_calls_since_query':total(route_rows,'router_llm_calls'),
                    'router_embedding_calls_since_query':total(route_rows,'router_embedding_calls'),
                    'router_embedding_tokens_since_query':total(route_rows,'router_embedding_tokens'),
                    'router_fallback_count_since_query':sum(bool(x['routing_fallback']) for x in route_rows),
                    'reader_input_tokens':usage.get('input_tokens'),'reader_output_tokens':usage.get('output_tokens'),'internal_input_tokens':internal_in,'internal_output_tokens':internal_out,'internal_model_calls':internal_calls,
                    'known_total_input_tokens':plus(plus(internal_in,usage.get('input_tokens')),route_in),'known_total_output_tokens':plus(plus(internal_out,usage.get('output_tokens')),route_out),
                    'embedding_calls_since_query':delta('embedding_calls'),'embedding_tokens_since_query':delta('embedding_tokens'),
                    'stored_records':snap.get('stored_records'),'serialized_records_bytes':snap.get('serialized_records_bytes'),'memory_context_bytes':bytes_of(context),
                    'predicted_action':pred.get('action'),'predicted_tool':pred.get('tool'),'predicted_arguments':pred.get('arguments'),
                    'expected_tool':e['target_tool'],'expected_action':e['expected_action'],'gold_arguments':e['gold']}
                for key in ('embedding_logical_calls','embedding_cache_hits','embedding_cache_misses','embedding_cache_entries','embedding_cache_payload_bytes'):
                    if key in snap:
                        row[key]=snap[key]
                if isinstance(state,HybridV42Adapter):
                    row.update(offline_stage_coverage(state.last_audit,e['target_tool'],e['gold']))
                    row.update(history_literal_coverage([h['text'] for h in case['events'][:i] if h['kind']=='message'],e['gold']))
                    row.update({'raw_reader_action':original_pred.get('action'),'raw_reader_tool':original_pred.get('tool'),'raw_reader_arguments':original_pred.get('arguments'),'hybrid_guard_reason':pred.get('hybrid_guard_reason'),'hybrid_query_model_calls':state.last_query_usage.get('internal_model_calls'),'hybrid_query_input_tokens':state.last_query_usage.get('internal_input_tokens'),'hybrid_query_output_tokens':state.last_query_usage.get('internal_output_tokens'),'materialized_records':snap.get('materialized_records'),'materialized_records_bytes':snap.get('materialized_records_bytes')})
                append(run/'queries.jsonl',row)
                if args.audit:
                    last_audit=getattr(state,'last_audit',None)
                    if last_audit is not None:
                        append(run/'gate_audit.jsonl',{**meta,'event_index':i,'kind':'query','shortlist':route['shortlist'],**last_audit})
                prior_snapshot=snap;pending=[]
    finally:
        await maybe(state.close())
    append(run/'cases.jsonl',{**meta,'status':'complete','queries':qn})


def quantile(vals,p):
    vals=sorted(vals)
    if not vals:return None
    i=(len(vals)-1)*p;lo=int(i);hi=min(lo+1,len(vals)-1)
    return vals[lo]+(vals[hi]-vals[lo])*(i-lo)


def summarize(run):
    def rows(name):
        f=run/name
        return [json.loads(s) for s in f.read_text(encoding='utf-8').splitlines() if s] if f.exists() else []
    raw=rows('queries.jsonl');writes=rows('writes.jsonl');cases=rows('cases.jsonl')
    groups=defaultdict(list); wg=defaultdict(list); cg=defaultdict(list)
    complete_ids={r['run_case_id'] for r in cases if r['status']=='complete'}
    for r in raw:
        if r['run_case_id'] in complete_ids: groups[r['dataset'],r['arm']].append(r)
    for r in writes:
        if r['run_case_id'] in complete_ids: wg[r['dataset'],r['arm']].append(r)
    for r in cases:cg[r['dataset'],r['arm']].append(r)
    result=[]
    fields=('task_success','grounding_success','tool_selection_correct','parameter_exact_match','parameter_f1','verified_provider_state','retrieval_ms','reader_ms','tool_call_ms','end_to_end_query_ms','write_plus_query_ms','stored_records','serialized_records_bytes','memory_context_bytes','reader_input_tokens','reader_output_tokens','known_total_input_tokens','known_total_output_tokens','actual_mcp_calls','router_candidate_hit','router_shortlist_hit','shortlist_size','query_routing_ms','routing_ms_since_query','router_input_tokens_since_query','router_output_tokens_since_query','router_embedding_calls_since_query','router_embedding_tokens_since_query','router_llm_calls_since_query','embedding_calls_since_query','embedding_tokens_since_query','hybrid_query_model_calls','hybrid_query_input_tokens','hybrid_query_output_tokens','materialized_records','materialized_records_bytes','history_literal_field_recall','history_literal_all_values') + tuple(stage+suffix for stage in ('candidate_pool','normalized_pool','entity_pool','reconciled_pool','og_pool','reader_pool') for suffix in ('_field_recall','_all_values','_same_bundle'))
    for d,a in sorted(set(groups)|set(cg)):
        g=groups[d,a]; w=wg[d,a]; c=cg[d,a]; row={'dataset':d,'arm':a,'queries':len(g),'complete_cases':sum(x['status']=='complete' for x in c),'failed_cases':sum(x['status']!='complete' for x in c)}
        for f in fields:
            vals=[r[f] for r in g if isinstance(r.get(f),(int,float))]; row[f+'_mean']=mean(vals) if vals else None; row[f+'_n']=len(vals)
            if f.endswith('_ms'):
                for q in (.50,.95,.99):row[f+'_p'+str(round(q*100))]=quantile(vals,q)
        times=[r['write_completion_ms'] for r in w];row['write_completion_ms_mean']=mean(times) if times else None;row['write_completion_ms_p95']=quantile(times,.95);row['write_n']=len(times);result.append(row)
    if result:
        with (run/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    if raw:
        with (run/'queries.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in raw for k in row)));writer.writeheader();writer.writerows(raw)


def installed_versions():
    out={}
    for p in ('openai','jsonschema','mcp','mem0ai','graphiti-core','hindsight-client','ai-memory-sdk','agent-memory-client','httpx'):
        try:out[p]=version(p)
        except PackageNotFoundError:out[p]=None
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mem2act-root',type=Path);p.add_argument('--mem2act-registry',type=Path)
    p.add_argument('--trigate-dataset',type=Path);p.add_argument('--smoke',action='store_true')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(DEFAULT_ARMS));p.add_argument('--repeats',type=int,default=1);p.add_argument('--limit-per-dataset',type=int)
    p.add_argument('--split',choices=['development','heldout','all'],default='development',help='all is combined descriptive evaluation, not an independent heldout split')
    p.add_argument('--exclude-case-id',action='append',default=[],help='Additional exposed ID (repeatable); in all mode, labels exposure without excluding cases')
    p.add_argument('--expected-cases',type=int,help='Abort before model calls if selected case count differs')
    p.add_argument('--legacy-r-verified',action='store_true',help='Confirm original archived TriGate-R source was restored and validated; optional legacy control')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--model',default='gpt-4.1-mini');p.add_argument('--embedding-model',default='text-embedding-3-small')
    p.add_argument('--ig-threshold',type=float,default=.60);p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--ek-policy',choices=['strict','permissive'],default='strict',help='EK policy only; permissive lowers OG threshold and enables bounded assertion-based FG updates; EKV is unchanged')
    p.add_argument('--phase1-module',default='phase1_unified_v2');p.add_argument('--output',type=Path,default=Path('results/phase2_hybrid_v42_all372'))
    p.add_argument('--router-model',default=None,help='Default: same as --model')
    p.add_argument('--route-candidates',type=int,default=50);p.add_argument('--route-k',type=int,default=20)
    p.add_argument('--route-history',type=int,default=3,help='Number of preceding user messages visible to shared router only')
    p.add_argument('--route-only',action='store_true',help='Evaluate routing recall, no memory or reader calls')
    p.add_argument('--audit',action='store_true',help='Save extracted candidates and gate decisions; contains benchmark text/values')
    p.add_argument('--execute',action='store_true');p.add_argument('--allow-rejected',action='store_true');p.add_argument('--continue-on-error',action='store_true')
    p.add_argument('--hybrid-mode',choices=['batch','lazy'],default='batch')
    p.add_argument('--hybrid-batch-size',type=int,default=8)
    p.add_argument('--hybrid-source-k',type=int,default=5)
    p.add_argument('--hybrid-source-cap',type=int,default=24)
    p.add_argument('--hybrid-source-chars',type=int,default=24000)
    p.add_argument('--hybrid-max-bundles',type=int,default=3)
    p.add_argument('--hybrid-route-history-reserve',type=int,default=0,help='Optional shared query route merge; reserve up to N slots for previously routed tools in current candidate pool')
    p.add_argument('--hybrid-og-zero',action='store_true',help='Explicit weighted-OG ablation only; hard checks remain')
    p.add_argument('--allow-fresh-heldout',action='store_true',help='Explicit confirmation all previously inspected cases excluded')
    args=p.parse_args()
    if args.smoke or args.trigate_dataset:p.error('Hybrid V4.2 runner is offline Mem2ActBench only; no live provider calls')
    if args.split=='heldout' and not args.allow_fresh_heldout:p.error('Use development split first; heldout requires explicit fresh-split confirmation')
    if not 0<=args.hybrid_route_history_reserve<args.route_k:p.error('Invalid history route reserve')
    if args.route_k>20 or min(args.hybrid_batch_size,args.hybrid_source_k,args.hybrid_source_cap,args.hybrid_source_chars,args.hybrid_max_bundles)<1:p.error('Invalid hybrid bounds')
    if args.hybrid_og_zero and 'TriGate-EK-Hybrid' not in args.arms:p.error('OG ablation requires TriGate-EK-Hybrid')
    if args.repeats<1 or args.top_k<1 or not 0<=args.ig_threshold<=1 or (args.limit_per_dataset is not None and args.limit_per_dataset<1):p.error('Invalid counts/threshold')
    if len(set(args.arms))!=len(args.arms):p.error('Duplicate arms')
    if not 1 <= args.route_k <= args.route_candidates or args.route_history<0:p.error('Invalid routing settings')
    if ('TriGate-EK' in args.arms or 'Structured-EKV' in args.arms) and args.route_k>10:p.error('EK extraction is restricted to at most 10 routed tools')
    if 'TriGate-R' in args.arms and not args.legacy_r_verified:p.error('Restore and verify original Phase 1 gate source before using --legacy-r-verified')
    if args.mem2act_root and args.split=='heldout' and args.limit_per_dataset is not None:p.error('Do not tune on a held-out subset; use --split development for pilots')
    if args.mem2act_root and args.split=='heldout' and (args.smoke or args.trigate_dataset):p.error('Keep held-out Mem2ActBench separate from synthetic/other development cases')
    if args.router_model is None: args.router_model=args.model
    # Reject unknown engine/adapter versions; no existing file is overwritten.
    expected={'trigate_ek/engine.py':'2a6456b783ef9b43df85bee1b253dfa1ef80095ddc7ccfc71375aadd6721f9f6','evaluation/phase2/ek_adapter.py':'c4e4ece0d57c183d2b7572e92e7811ab1da89768bf528c5efbf76f4efc39f6f7'}
    root=Path(__file__).resolve().parents[2]
    for rel,digest in expected.items():
        if not (root/rel).is_file() or sha(root/rel)!=digest:p.error('Hybrid V4.2 requires the frozen duration-evidence engine/adapter: '+rel)
    sets=[];audits=[]
    if args.mem2act_root:
        cs,a=load_mem2act(args.mem2act_root,args.mem2act_registry);cs,split_info=select_cases(cs,args.split,args.exclude_case_id);a['evaluation_split']=split_info;sets.append(cs);audits.append(a)
    if args.trigate_dataset:
        cs,a=load_trigate(args.trigate_dataset);sets.append(cs);audits.append(a)
    if args.smoke:sets.append(smoke_cases());audits.append({'dataset':'TriGateBench_DEV_SMOKE','usable':len(sets[-1]),'rejected':[]})
    if not sets:p.error('Supply at least one dataset or --smoke')
    print(json.dumps(audits,indent=2,ensure_ascii=False),flush=True)
    if any(a.get('rejected') for a in audits) and not args.allow_rejected:p.error('Dataset rejected rows; audit/fix the mapping before evaluation')
    cases=[c for s in sets for c in s[:args.limit_per_dataset]]
    if not cases:p.error('No usable cases')
    if args.expected_cases is not None and len(cases)!=args.expected_cases:p.error(f'Expected {args.expected_cases} cases, selected {len(cases)}; no model calls made')
    if args.split=='all':print('Combined descriptive evaluation: previously exposed cases included; no independent heldout claim.',flush=True)
    if len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):p.error('Duplicate case IDs')
    print(f'Routing: top {args.route_candidates} semantic candidates -> top {args.route_k} tools, recent messages={args.route_history}',flush=True)
    if args.route_only:
        print(f'Plan: {len(cases)} cases × {args.repeats} repeats; router-only, no memory arms or reader',flush=True)
    else:
        print(f'Plan: {len(cases)} cases × {len(args.arms)} arms × {args.repeats} repeats = {len(cases)*len(args.arms)*args.repeats} method-case runs',flush=True)
    print(f'Shared routing events: {sum(len(c["events"]) for c in cases)*args.repeats}; each may invoke one router LLM call and one batch embedding request.',flush=True)
    if not args.execute:print('Dry run: no model calls, no memory services contacted. Add --execute explicitly.');return
    if not os.getenv('OPENAI_API_KEY','').startswith('sk-') or len(os.getenv('OPENAI_API_KEY',''))<20:p.error('Set your complete OPENAI_API_KEY in the environment')
    # Existing Phase 1 modules import their siblings as top-level modules.
    p1=None
    if not args.route_only:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]));p1=importlib.import_module(args.phase1_module)
        for attr in ('extract_all','TriArm','Mem0Arm'):
            if not hasattr(p1,attr):p.error(f'Existing Phase 1 module lacks {attr}')
    from openai import OpenAI
    client=OpenAI();run=(args.output/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])).resolve();run.mkdir(parents=True,exist_ok=True)
    manifest={'status':'running','protocol':PROTOCOL+'+hybrid_v42_stable_entity_'+args.ek_policy,'router_protocol':PROTOCOL,'evaluation_design':('combined_descriptive' if args.split=='all' else args.split),'split_code_sha256':sha(Path(__file__).with_name('ek_split.py')),'settings':vars(args),'datasets':audits,'evaluated_cases':[{'dataset':c['dataset'],'case_id':c['case_id']} for c in cases],'versions':installed_versions(),'python':platform.python_version(),'platform':platform.platform(),'phase1_module_sha256':sha(p1.__file__) if p1 else None,
        'router_sha256':sha(Path(__file__).with_name('orchestrator.py')),'index_sha256':sha(Path(__file__).with_name('tool_index.py')),'runner_sha256':sha(__file__),'adapters_sha256':sha(Path(__file__).with_name('adapters.py')),
        'notes':['One isolated case/arm/repeat. Offline scoring only. No gold is passed into router, memory, reader or final guard.',
        'Hybrid V4.2 retains case-local original messages plus optional batched open facts. Each query runs schema-guided extraction before reader, then chronological real IG/FG materialization and OG on all eligible entity bundles.',
        'Structured-EKV-Hybrid uses the identical hybrid pipeline with weighted gates disabled and latest-value reconciliation. A controlled fixed-candidate replay is still required for causal gate attribution.',
        'Raw source policy is synthetic case retention only, not a production consent/deletion service. Selected-source reconstruction can miss lifecycle events; not evidence of production security.',
        'Shared wider routing settings apply equally to all arms. Optional query route augmentation reserves slots for historical candidates still in current candidate pool. Identical schema signatures are audited, not automatically collapsed; tool IDs remain exact.',
        'Open fact strings and query binding proposals require literal source spans; normalization is deterministic and logged; explicit schema defaults or current query or a single eligible bundle are required at final guard.',
        'Known token totals include query-time extraction and pending batch flush. Stored records count sources plus open facts; materialized records separately reported. Storage bytes are logical payload, not physical storage.',
        'Stable typed object identity; no positional pairing or unproven sibling replication. Explicit known entity guard; duration derivation requires governing source phrase. Entity assignment recall logged separately. Unseen entity/coreference and lifecycle enforcement remain limitations.',
        'Development settings are unoptimized. Failed arms remain reported. Native internal tokens may be unavailable. No live MCP or provider verification.']}
    from dataclasses import asdict, replace
    from .ek_adapter import effective_ek_config
    manifest['hybrid_adapter_sha256']=sha(Path(__file__).with_name('ek_hybrid_v42.py'))
    manifest['hybrid_helpers_sha256']=sha(Path(__file__).with_name('hybrid_v42_helpers.py'))
    manifest['ek_engine_sha256']=sha(Path(__file__).resolve().parents[2]/'trigate_ek'/'engine.py')
    manifest['ek_adapter_sha256']=sha(Path(__file__).with_name('ek_adapter.py'))
    cfg=effective_ek_config(args)
    if args.hybrid_og_zero:cfg=replace(cfg,theta_O=0.)
    manifest['hybrid_ek_config']=asdict(cfg)
    manifest['hybrid_ekv_config']=asdict(effective_ek_config(args,True))
    if any(a in args.arms for a in ('TriGate-EK','Structured-EKV')) and not args.route_only:
        from dataclasses import asdict
        from .ek_adapter import effective_ek_config
        root=Path(__file__).resolve().parents[2]
        manifest['ek_engine_sha256']=sha(root/'trigate_ek'/'engine.py')
        manifest['ek_adapter_sha256']=sha(Path(__file__).with_name('ek_adapter.py'))
        manifest['ek_extraction_repair']={'raw_string_fallback':'only non-JSON source-literal schema-valid strings','duration_normalization':'explicit fixed-unit spans only; literal containing source span recovery for clipped evidence; no guessed calendar dates','entity_linking':'literal atomic identifier anchors for new nonliteral labels; separate conflicting label proposals sharing a span','gate_policies_changed':False,'extra_chat_calls':False}
        manifest['notes'].append('Both EK arms share the repaired extraction adapter: source-literal scalar string decoding, explicit fixed-unit duration normalization with literal source-span recovery for clipped evidence, compact entity-label prompts and atomic identifier anchors. These are heuristics; extraction completeness and semantic factual correctness remain empirical.')
        manifest['ek_config']=asdict(effective_ek_config(args))
        manifest['ek_policy']=args.ek_policy
        manifest['notes'].append('Permissive profile: theta_O=0.60 and opt-in newer explicitly linked direct task-scoped user assertions (confidence and link >=0.90) can replace one resolved user value. Strict profile retains theta_O=0.70 and evidence-based quarantine. Hard checks and entity resolution are unchanged; heuristic updates are not verified truth. Structured-EKV keeps its original unweighted reconciliation policies; both EK arms share query-time alignment.')
        from .ek_semantic_keys import THETA_KEY,MARGIN_KEY,THETA_QUERY_KEY,MARGIN_QUERY_KEY
        manifest['ek_key_policy']={'mode':'causal immutable schema anchors; structural equivalence and semantic/name guard','similarity_threshold':THETA_KEY,'margin':MARGIN_KEY,'scope':'previously routed tools only','hand_curated_mapping':False}
        manifest['ek_query_alignment']={'mode':'read-only fallback for missing exact keys; scalar schema-role guard, stored anchors only, same matcher for EK and EKV','similarity_threshold':THETA_QUERY_KEY,'margin':MARGIN_QUERY_KEY,'preserve_exact_key_even_if_blocked':True,'target_schema_and_policy_checked':True,'mutates_memory':False}
        manifest['notes'].append('Query-time alignment may bind a selected scalar field to a unique compatible historical stored key when its exact key is absent. Association is read-only and shared by EK and EKV; all target field schema/policy checks and entity separation remain. No values, gold, or future messages enter schema matching. This conservative heuristic is not a guarantee of semantic equivalence.')
        manifest['ek_semantic_keys_sha256']=sha(Path(__file__).with_name('ek_semantic_keys.py'))
        manifest['split_code_sha256']=sha(Path(__file__).with_name('ek_split.py'))
        manifest['ek_extraction_max_tools']=args.route_k
        manifest['ek_singleton_policy']='select exactly one eligible compatible entity unless another known routed entity is explicitly named; unknown names not reliably detected'
        if 'Structured-EKV' in args.arms:manifest['structured_ekv_config']=asdict(effective_ek_config(args,True))
    if args.split=='all':
        manifest['notes'].append('All usable cases evaluated together; known exposed IDs and exact duplicate histories flagged, not excluded. Remaining IDs are not guaranteed untouched. Do not report this as independent heldout performance.')
    write_json(run/'manifest.json',manifest)
    async def execute():
        failures=0; indexes={}; routing_checks=[]
        for rep in range(args.repeats):
            for idx,case in enumerate(cases):
                # The router interface cannot receive gold labels, expected tools or case-specific schema masks.
                digest=hashlib.sha256(json_text(sorted(case['registry'],key=lambda t:t['name'])).encode('utf-8')).hexdigest()
                if digest not in indexes:
                    index=ToolIndex(client,args.embedding_model,case['registry']);indexes[digest]=index
                    append(run/'routing_index.jsonl',index.stats)
                router=Router(client,indexes[digest],args.router_model,args.embedding_model,args.route_candidates,args.route_k,args.route_history)
                print(f'Routing {rep+1}/{args.repeats} {idx+1}/{len(cases)} {case["case_id"]}',flush=True)
                trace=build_trace(router,[{'kind':e['kind'],'text':e['text']} for e in case['events']])
                trace=merge_query_routes(trace,[e['kind'] for e in case['events']],case['registry'],args.route_k,args.hybrid_route_history_reserve)
                for i,(e,r) in enumerate(zip(case['events'],trace)):
                    base={'dataset':case['dataset'],'case_id':case['case_id'],'repeat':rep,'event_index':i,'kind':e['kind']}
                    append(run/'routing.jsonl',{**base,**r})
                    if e['kind']=='query':
                        hit={'expected_tool':e['target_tool'],'candidate_hit':int(e['target_tool'] in r['candidates']),'shortlist_hit':int(e['target_tool'] in r['shortlist']),'shortlist_hit_before_merge':int(e['target_tool'] in r.get('shortlist_before_history_merge',r['shortlist']))}
                        check={**base,**hit};routing_checks.append(check);append(run/'routing_checks.jsonl',check)
                # Save routing diagnostics even for route-only runs.
                groups=defaultdict(list)
                for r in routing_checks:groups[r['dataset']].append(r)
                rows=[{'dataset':d,'queries':len(g),'candidate_recall':mean(r['candidate_hit'] for r in g),'shortlist_recall':mean(r['shortlist_hit'] for r in g)} for d,g in sorted(groups.items())]
                with (run/'routing_summary.csv').open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=['dataset','queries','candidate_recall','shortlist_recall']);writer.writeheader();writer.writerows(rows)
                if args.route_only:continue
                order=list(args.arms);random.Random(args.seed+rep*100003+idx).shuffle(order)
                for arm in order:
                    print(f'{rep+1}/{args.repeats} {idx+1}/{len(cases)} {case["dataset"]} {case["case_id"]} {arm}',flush=True)
                    wall_start=perf_counter()
                    try:await run_case(case,arm,rep,run,p1,client,args,trace)
                    except Exception as exc:
                        failures+=1;append(run/'cases.jsonl',{'dataset':case['dataset'],'case_id':case['case_id'],'arm':arm,'repeat':rep,'status':'failed','error_type':type(exc).__name__})
                        print(f'FAILED {arm}: {type(exc).__name__}',flush=True)
                        if not args.continue_on_error:raise
                    finally:
                        append(run/'method_wall.jsonl',{'dataset':case['dataset'],'case_id':case['case_id'],'arm':arm,'repeat':rep,'wall_ms':ms(wall_start)})
                        try:
                            summarize(run)
                        except PermissionError as exc:
                            print(
                                f"WARNING: Summary export temporarily blocked: {exc}",
                                flush=True
                            )
        return failures
    try:
        n=asyncio.run(execute());manifest['status']='complete' if n==0 else 'incomplete';manifest['failures']=n
    except BaseException as exc:
        manifest['status']='failed';manifest['error_type']=type(exc).__name__;raise
    finally:
        write_json(run/'manifest.json',manifest);print(f'Results: {run}',flush=True)
    if manifest['status']!='complete':sys.exit(2)


if __name__=='__main__':main()
