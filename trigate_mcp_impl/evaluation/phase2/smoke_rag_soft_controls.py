"""Real local encoder smoke. No OpenAI calls or benchmark labels."""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
from core.models import Tool
from .slm_rag_soft import RagSoftBackend, ARMS, ZERO


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--output',type=Path,default=Path('results/rag_soft_smoke.json'));a=p.parse_args()
    if not a.execute:print('Dry run: add --execute to load cached encoders.');return
    tool=Tool.from_mcp({'name':'book_flight','description':'Book flights','inputSchema':{'type':'object','properties':{'travelers':{'type':'integer'}}}})
    messages=['My travelers is 5.','My friend wants 9 travelers.','Actually, change my travelers to 3.','Suppose there were eight travelers.']
    results=[]
    with tempfile.TemporaryDirectory() as d:
        for arm in ARMS:
            b=RagSoftBackend(full_catalog=(tool,),path=Path(d)/str(len(results)),top_k=10,ig_threshold=.60,arm=arm)
            try:
                b.set_tools([tool]);writes=[]
                for i,msg in enumerate(messages):
                    assert b.add(msg,1000+i)==ZERO;writes.append(b.last_audit)
                ctx,u=b.retrieve('Book my flight',1010);assert u==ZERO
                expected=messages if arm==ARMS[2] else messages[1:]
                # No text is silently destroyed by low NLI support. FG only
                # removes the known stale linked source. Third-party text is raw evidence.
                ok=ctx==expected and all(c['ig_admitted'] for w in writes for c in w['rag_chunks'])
                results.append({'arm':arm,'expected':expected,'context':ctx,'pass':ok,'writes':writes,'query':b.last_audit,'snapshot':b.snapshot()})
                print(arm,'PASS' if ok else 'FAIL',ctx,flush=True)
            finally:b.close()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(results,indent=2),encoding='utf-8');print('Diagnostics:',a.output)
    if not all(r['pass'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
