"""Opt-in LIVE cross-tool smoke, independent synthetic development example.

The source tool is visible only during ingestion, the destination tool only
at query time. Their schemas intentionally differ in a scalar constraint.
The expected value is checked AFTER retrieval, never passed into the adapter.
This does not test the shared LLM reader or Mem2ActBench.
"""
from argparse import ArgumentParser
from types import SimpleNamespace
import json
from core.models import Tool
from .ek_adapter import EKAdapter


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--model',default='gpt-4.1-mini')
    p.add_argument('--embedding-model',default='text-embedding-3-small');p.add_argument('--ek-policy',choices=['strict','permissive'],default='permissive')
    args=p.parse_args()
    if not args.execute:print('Dry run: one synthetic write, one read, no API calls. Add --execute.');return
    from openai import OpenAI
    source=Tool.from_mcp({'name':'prepare_order','description':'Prepare a shipping order',
        'inputSchema':{'type':'object','properties':{'shipping_city':{'type':'string','description':'Shipping city of delivery address'}},'required':['shipping_city']}})
    target=Tool.from_mcp({'name':'dispatch_order','description':'Dispatch an order to its shipping address',
        'inputSchema':{'type':'object','properties':{'city':{'type':'string','minLength':2,'description':'Shipping city of delivery address'}},'required':['city']}})
    a=EKAdapter(None,OpenAI(),SimpleNamespace(model=args.model,embedding_model=args.embedding_model,
        ig_threshold=.60,route_k=10,ek_policy=args.ek_policy),[source],full_catalog=[source,target])
    a.set_tools([source]);info=a.add('Order Alpha shipping city is Seattle.',1)
    print(json.dumps({'write_audit':info['audit']},ensure_ascii=False),flush=True)
    a.set_tools([target]);context=a.retrieve('Dispatch Order Alpha.',2)
    audit=a.last_audit['gate_audit']
    matched=context.get(target.name,{}).get('argument_hints')=={'city':'Seattle'}
    aligned=any(r['method']=='query_semantic_match' for r in audit['query_field_alignment'])
    print(json.dumps({'direct_exact_match':matched,'query_alignment_used':aligned,'memory_context':context,
        'retrieval_audit':audit,'snapshot':a.snapshot()},ensure_ascii=False,indent=2))
    if not (matched and aligned):raise SystemExit(1)

if __name__=='__main__':main()
