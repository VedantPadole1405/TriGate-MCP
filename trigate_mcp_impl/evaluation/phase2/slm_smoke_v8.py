"""Real encoder diagnostic without OpenAI, routing API or external memory containers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from core.models import Tool
from .slm_backend_v8 import create_phase2_backend


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='Load the actual models (first run downloads weights)')
    p.add_argument('--output',type=Path,default=Path('results/slm_encoder_smoke_v8.json'))
    args=p.parse_args()
    if not args.execute:
        print('Dry run: no models loaded. Use --execute to test real local encoders.');return
    tool=Tool.from_mcp({'name':'book_flight','description':'Book a flight for a user','inputSchema':{'type':'object','properties':{'travelers':{'type':'integer','minimum':1,'description':'Number of travelers'},'cabin':{'type':'string','enum':['economy','business'],'description':'Cabin class'}},'required':['travelers']}})
    with TemporaryDirectory() as d:
        b=create_phase2_backend(full_catalog=(tool,),path=Path(d)/'memory',top_k=10,ig_threshold=.60)
        try:
            b.set_tools([]);t=time();out=[]
            for i,msg in enumerate(['I want 5 travelers on my flight.','My friend wants 9 travelers on his flight.','Actually, change the travelers to 3.']):
                # Exercise tool-independent ingestion: even an empty write route is legal.
                b.set_tools([]);usage=b.add(msg,t+i*2);a=b.last_audit
                b.set_tools([tool])
                context,q_usage=b.retrieve('Book my flight with the remembered number of travelers.',t+i*2+1)
                value=context.get(tool.name,{}).get('argument_hints',{}).get('travelers')
                expected=[5,5,3][i]
                out.append({'message':msg,'expected':expected,'retrieved':value,'passed':value==expected,'context':context,'usage':usage,'query_usage':q_usage,'write_audit':a,'query_audit':b.last_audit})
                print(f'Check {i+1}: expected {expected}, got {value}; '+('PASS' if value==expected else 'FAIL'),flush=True)
            report={'checks':out,'all_passed':all(x['passed'] for x in out),'metadata':b.metadata,'snapshot':b.snapshot()}
        finally:b.close()
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    print('Diagnostic:',args.output.resolve());print('Real encoder checks:', 'PASS' if report['all_passed'] else 'FAIL; inspect audit before the full benchmark.')
    if not report['all_passed']:raise SystemExit(2)

if __name__=='__main__':main()
