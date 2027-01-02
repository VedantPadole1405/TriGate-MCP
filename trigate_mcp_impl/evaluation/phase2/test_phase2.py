import json, tempfile, unittest
from pathlib import Path
from jsonschema import Draft202012Validator
from .datasets import load_mem2act, load_trigate, registry_from
from .provider import REGISTRY, apply
from .run_phase2 import score, smoke_cases, quantile, read_ledger
from .adapters import History, ARMS

class FakeTool:
    def __init__(self,t):self.input_schema=t['inputSchema']
    def argument_errors(self,args):return list(Draft202012Validator(self.input_schema).iter_errors(args))

class Tests(unittest.TestCase):
    def test_all_arms(self):self.assertEqual(len(set(ARMS)),9)
    def test_smoke(self):self.assertEqual(len(smoke_cases()),3)
    def test_score(self):
        e=smoke_cases()[0]['events'][-1]; tools={t['name']:FakeTool(t) for t in REGISTRY}
        p={'action':'call','tool':e['target_tool'],'arguments':e['gold'],'missing_fields':[]}
        self.assertEqual(score(p,e,tools)['grounding_success'],1)
        p['arguments']={**e['gold'],'travelers':5}; self.assertEqual(score(p,e,tools)['grounding_success'],0); self.assertEqual(score(p,e,tools)['stale_arguments'],1)
    def test_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'state.json'; e=smoke_cases()[0]['events'][-1]
            apply(p,e['target_tool'],e['gold']);self.assertEqual(read_ledger(p),[{'tool':e['target_tool'],'arguments':e['gold']}])
            with self.assertRaises(Exception):apply(p,e['target_tool'],{**e['gold'],'travelers':0})
            self.assertEqual(len(read_ledger(p)),1)
    def test_mem2act_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);h={'session_id':'s','original_conversation_ids':['orig'],'turns':[{'role':'user','content':'Paris trip','source_id':'orig'},{'role':'assistant','content':'okay','source_id':'orig'}]}
            q={'qa_id':'q1','source_conversation_ids':['orig'],'query':'Book it','tool_call':{'name':'book_trip','arguments':{'destination':'Paris','travelers':2,'cabin_class':'economy'}},'target_tool_schema':REGISTRY[0]}
            for name,row in [('Mem2ACT_conversation.jsonl',h),('qa_dataset.jsonl',q)]: (p/name).write_text(json.dumps(row)+'\n')
            cases,a=load_mem2act(p);self.assertEqual(a['usable'],1);self.assertEqual(len(cases[0]['events']),2);self.assertEqual(cases[0]['events'][0],{'kind':'message','text':'Paris trip'})
    def test_trigate_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cases.jsonl';p.write_text(json.dumps(smoke_cases()[0])+'\n');cases,a=load_trigate(p);self.assertEqual(len(cases),1)
    def test_history(self):
        a=History();a.add('a',0);a.add('b',1);self.assertEqual(a.retrieve('q',2),['a','b']);self.assertEqual(a.snapshot()['stored_records'],2)
    def test_quantile(self):self.assertEqual(quantile([0,10],.95),9.5)
    def test_registry_conflict(self):
        with self.assertRaises(ValueError): registry_from([REGISTRY[0],{**REGISTRY[0],'description':'different'}])

if __name__=='__main__':unittest.main()
