"""Billable single-tool raw-text EK integration smoke, not a held-out benchmark."""
from argparse import ArgumentParser
from types import SimpleNamespace
import json
from core.models import Tool
from .ek_adapter import EKAdapter


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--model',default='gpt-4.1-mini');p.add_argument('--embedding-model',default='text-embedding-3-small')
    p.add_argument('--ek-policy',choices=['strict','permissive'],default='strict')
    p.add_argument('--execute',action='store_true');args=p.parse_args()
    if not args.execute:print('Dry run: 3 extraction calls and embeddings; add --execute to start.');return
    from openai import OpenAI
    t=Tool.from_mcp({'name':'lookup_patent','description':'Look up a patent by exact ID',
        'inputSchema':{'type':'object','properties':{'patent_id':{'type':'string','description':'The exact patent ID'}},'required':['patent_id'],'additionalProperties':False}})
    a=EKAdapter(None,OpenAI(),SimpleNamespace(model=args.model,embedding_model=args.embedding_model,ig_threshold=.60,ek_policy=args.ek_policy),[t],full_catalog=[t])
    for i,msg in enumerate(['The Alpha patent has patent ID US123456.','The Beta patent has patent ID US789012.',
        'Correction: the Alpha patent ID is US345678.'],1):
        print(json.dumps({'turn':i,'audit':a.add(msg,1800000000+i)['audit']},ensure_ascii=False))
    q='Look up the Alpha patent.'
    actual=a.retrieve(q,1800000004).get(t.name,{})
    print(json.dumps({'query':q,'memory_context':actual,'expected':{'patent_id':'US345678'},'direct_exact_match':actual.get('argument_hints')=={'patent_id':'US345678'},'snapshot':a.snapshot()},indent=2,ensure_ascii=False))
    a.close()
    if actual.get('argument_hints')!={'patent_id':'US345678'}: raise SystemExit(1)

if __name__=='__main__':main()
