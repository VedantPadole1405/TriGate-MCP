"""Optional real-encoder check. No OpenAI API, no dataset, no benchmark labels."""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
from core.models import Tool
from .slm_rag_control import RagControlBackend,ARMS,ZERO

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--output',type=Path,default=Path('results/rag_controls_smoke.json'));a=p.parse_args()
    if not a.execute:print('Dry run: add --execute to load cached local encoders.');return
    tool=Tool.from_mcp({'name':'book_flight','description':'Book a flight with number of travelers','inputSchema':{'type':'object','properties':{'travelers':{'type':'integer'}}}})
    msg=['My travelers is 5.','My friend wants 9 travelers.','Actually, change my travelers to 3.']
    results=[]
    with tempfile.TemporaryDirectory() as d:
        for arm in (ARMS[0],ARMS[3],ARMS[-1]):
            b=RagControlBackend(full_catalog=(tool,),path=Path(d)/str(len(results)),top_k=10,ig_threshold=.60,arm=arm)
            try:
                b.set_tools([tool]);audit=[]
                for i,text in enumerate(msg):
                    assert b.add(text,1000+i)==ZERO;audit.append(b.last_audit)
                ctx,u=b.retrieve('Book my flight',1010);assert u==ZERO
                expected=msg if arm==ARMS[0] else [msg[-1]]
                result={'arm':arm,'expected':expected,'context':ctx,'pass':ctx==expected,'writes':audit,'query':b.last_audit,'snapshot':b.snapshot()}
                results.append(result);print(arm,'PASS' if result['pass'] else 'FAIL',ctx,flush=True)
            finally:b.close()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(results,indent=2),encoding='utf-8');print('Diagnostics:',a.output)
    if not all(r['pass'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
