"""Project observed development-pilot workload; no API calls.

Counts shared routing once, rather than summing attributed route costs across
methods. Unknown native provider usage remains unknown; the estimate is a
partial projection, not a bill or an upper bound. Prices are supplied by the
operator from the current pricing page, in USD per million tokens.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import json


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()] if path.exists() else []


def casekey(r):return (r['dataset'],r['case_id'],r['repeat'])


def estimate(run,n,prices):
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8-sig'));arms=manifest['settings']['arms']
    cases=read(run/'cases.jsonl');complete={a:{casekey(r) for r in cases if r['arm']==a and r['status']=='complete'} for a in arms};common=set.intersection(*complete.values()) if complete else set()
    if not common:raise ValueError('No cases completed by every requested arm; finish development pilot first')
    m=len(common);q=read(run/'queries.jsonl');routes=read(run/'routing.jsonl');wall=read(run/'method_wall.jsonl');idx=read(run/'routing_index.jsonl')
    if len({k[0] for k in common})!=1:raise ValueError('Estimate one dataset at a time')
    def add(rows,key):return sum(x[key] for x in rows if isinstance(x.get(key),(int,float)) and not isinstance(x[key],bool))
    rr=[r for r in routes if casekey(r) in common];routing={'input':add(rr,'router_input_tokens'),'output':add(rr,'router_output_tokens'),'embedding':add(rr,'router_embedding_tokens'),'ms':add(rr,'routing_ms')}
    totals=dict(routing);per={};unknown=[]
    for a in arms:
        aa=[r for r in q if r['arm']==a and casekey(r) in common];ww=[r for r in wall if r['arm']==a and casekey(r) in common]
        if not aa:raise ValueError(f'No queries for {a}')
        inp=add(aa,'internal_input_tokens')+add(aa,'reader_input_tokens');out=add(aa,'internal_output_tokens')+add(aa,'reader_output_tokens');emb=add(aa,'embedding_tokens_since_query')
        native_unknown=any(r.get('internal_input_tokens') is None or r.get('internal_output_tokens') is None or r.get('embedding_tokens_since_query') is None for r in aa)
        if native_unknown:unknown.append(a)
        # Old run files might lack method_wall. Use attributed write/query cycle
        # minus shared routing only as a labelled, setup-excluded approximation.
        elapsed=add(ww,'wall_ms') if len(ww)==m else add(aa,'write_plus_query_ms')-add(aa,'routing_ms_since_query')
        per[a]={'input_tokens':round(inp*n/m),'output_tokens':round(out*n/m),'embedding_tokens':round(emb*n/m),
            'hours':round(elapsed*n/m/3_600_000,3),'wall_includes_setup':len(ww)==m,'unknown_internal_usage':native_unknown}
        for k,v in [('input',inp),('output',out),('embedding',emb),('ms',elapsed)]:totals[k]+=v
    projected={k:round(v*n/m) for k,v in totals.items()};projected['embedding']+=round(add(idx,'index_embedding_tokens'));projected['ms']+=round(add(idx,'index_build_ms'))
    price=sum(projected[k]*p/1e6 for k,p in zip(('input','output','embedding'),prices)) if all(p is not None for p in prices) else None
    return {'pilot_matched_cases':m,'projected_cases':n,'shared_routing_counted_once':True,'projected_known_llm_input_tokens':projected['input'],
        'projected_known_llm_output_tokens':projected['output'],'projected_known_embedding_tokens':projected['embedding'],'projected_serial_hours_approx':round(projected['ms']/3_600_000,2),
        'projected_known_cost_usd':round(price,2) if price is not None else None,'unknown_internal_usage_arms':unknown,
        'per_arm_excluding_shared_routing':per,'caution':'Linear extrapolation from a small dev pilot; prices assume supplied rates, no cache discount, unknown native usage excluded. Index build counted once per observed registry. Not a budget cap.'}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--cases',type=int,required=True);p.add_argument('--input-price',type=float);p.add_argument('--output-price',type=float);p.add_argument('--embedding-price',type=float);a=p.parse_args()
    if a.cases<1 or any(x is not None and x<0 for x in (a.input_price,a.output_price,a.embedding_price)):p.error('Positive case count and nonnegative price required')
    print(json.dumps(estimate(a.run,a.cases,(a.input_price,a.output_price,a.embedding_price)),indent=2))
