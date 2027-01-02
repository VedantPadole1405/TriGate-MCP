"""Opt-in billable synthetic extraction smoke: distinct IDs and fixed durations.

Uses actual model extraction/embeddings but no live MCP provider or benchmark
labels. The user-authored expected values are checked only after retrieval.
"""
from argparse import ArgumentParser
from types import SimpleNamespace as NS
import json
from core.models import Tool
from .ek_adapter import EKAdapter


def make_tool(name,description,fields):
    return Tool.from_mcp({'name':name,'description':description,'inputSchema':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--model',default='gpt-4.1-mini');p.add_argument('--embedding-model',default='text-embedding-3-small')
    p.add_argument('--ek-policy',choices=['strict','permissive'],default='permissive')
    p.add_argument('--execute',action='store_true');args=p.parse_args()
    if not args.execute:
        print('Dry run: two extraction calls, embeddings and three direct memory queries; add --execute.');return
    from openai import OpenAI
    cfg=NS(model=args.model,embedding_model=args.embedding_model,ig_threshold=.60,ek_policy=args.ek_policy,route_k=10)
    client=OpenAI();results=[];now=1800000000
    t=make_tool('inspect_sensor','Inspect one installed sensor by its unique identifier',{'sensor_id':{'type':'string','description':'Unique identifier of the individual sensor'}})
    a=EKAdapter(None,client,cfg,[t],full_catalog=[t])
    message='Sensors with identifiers S-101 and S-202 are installed.'
    info=a.add(message,now);print(json.dumps({'scenario':'atomic_ids','write_audit':info['audit']},ensure_ascii=False))
    retrieved=[]
    for q,e in [('Inspect sensor S-101.',{'sensor_id':'S-101'}),('Inspect sensor S-202.',{'sensor_id':'S-202'})]:
        context=a.retrieve(q,now+1);actual=context.get(t.name,{}).get('argument_hints',{})
        retrieved.append({'query':q,'context':context,'exact_match':actual==e})
    entity_count=len({l['entity_id'] for l in info['audit']['links'] if l.get('admitted')})
    results.append({'scenario':'atomic_ids','distinct_entities':entity_count,'queries':retrieved,'passed':entity_count==2 and all(x['exact_match'] for x in retrieved)})
    a.close()
    t=make_tool('reserve_room','Reserve a room for a named workshop using its location and requested duration in days',{'location':{'type':'string','description':'City where the workshop takes place'},'days':{'type':'integer','minimum':1,'description':'Duration of the reservation in days'}})
    a=EKAdapter(None,client,cfg,[t],full_catalog=[t])
    message='Workshop Alpha will be in Denver for two weeks.'
    info=a.add(message,now);print(json.dumps({'scenario':'duration_and_fields','write_audit':info['audit']},ensure_ascii=False))
    context=a.retrieve('Reserve the room for Workshop Alpha.',now+1)
    actual=context.get(t.name,{}).get('argument_hints',{})
    results.append({'scenario':'duration_and_fields','context':context,'passed':actual=={'location':'Denver','days':14}})
    a.close()
    passed=all(r['passed'] for r in results)
    print(json.dumps({'all_passed':passed,'results':results},indent=2,ensure_ascii=False))
    if not passed:raise SystemExit(1)

if __name__=='__main__':main()
