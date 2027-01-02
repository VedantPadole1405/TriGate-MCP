import unittest
from types import SimpleNamespace
from .slm_adapter import SLMAdapter, check_zero_usage, create_slm
from .run_slm_phase2 import build_plan, validate_gold, ROUTE_FIELDS

ZERO = {'internal_input_tokens': 0, 'internal_output_tokens': 0, 'internal_model_calls': 0}

class FakeBackend:
    def __init__(self): self.data = []
    def set_tools(self, tools): self.tools = tools
    def add(self, msg, now): self.data.append(msg); return ZERO
    def retrieve(self, query, now): return list(self.data), ZERO
    def snapshot(self): return {'stored_records':len(self.data),'serialized_records_bytes':None,'embedding_calls':None,'embedding_tokens':None}
    def close(self): pass

class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_contract_and_isolation(self):
        args=SimpleNamespace(top_k=10, ig_threshold=.60)
        tool=SimpleNamespace(name='book')
        def factory(**kwargs): return FakeBackend()
        a=await create_slm(factory,args,[tool],None)
        b=await create_slm(factory,args,[tool],None)
        a.set_tools([tool]); await a.add('Paris',1)
        self.assertEqual(await a.retrieve('where',2),['Paris'])
        self.assertEqual(await b.retrieve('where',2),[])
        self.assertIsNone((await a.snapshot())['embedding_calls'])
        await a.close(); await b.close()
    async def test_unknown_tool(self):
        a=SLMAdapter(FakeBackend(),[SimpleNamespace(name='a')])
        with self.assertRaises(ValueError): a.set_tools([SimpleNamespace(name='b')])
    def test_fail_closed_usage(self):
        for value in ({}, {**ZERO,'internal_model_calls':1}, {**ZERO,'internal_input_tokens':None}):
            with self.assertRaises(RuntimeError): check_zero_usage(value)
    async def test_query_llm_usage_rejected(self):
        backend=FakeBackend()
        backend.retrieve=lambda q,n: ({}, {**ZERO,'internal_model_calls':1})
        a=SLMAdapter(backend,[])
        with self.assertRaises(RuntimeError): await a.retrieve('x',1)

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.case={'dataset':'Mem2ActBench','case_id':'qa_001','registry':[{'name':'book'}], 'events':[{'kind':'message','text':'Paris'},{'kind':'query','text':'book','target_tool':'book','expected_action':'call','gold':{'city':'Paris'}}]}
        self.routes=[{**{f:0 for f in ROUTE_FIELDS},'dataset':'Mem2ActBench','case_id':'qa_001','repeat':0,'event_index':i,'kind':e['kind'],'shortlist':['book'],'candidates':['book']} for i,e in enumerate(self.case['events'])]
        self.query={'dataset':'Mem2ActBench','case_id':'qa_001','repeat':0,'event_index':1,'expected_tool':'book','expected_action':'call','gold_arguments':{'city':'Paris'}}
    def test_replay(self):
        plan=build_plan([self.case],self.routes)
        self.assertEqual(len(plan),1)
        self.assertNotIn('case_id',plan[0][2][0]); validate_gold(plan,[self.query])
    def test_missing_event(self):
        with self.assertRaises(ValueError): build_plan([self.case],self.routes[:1])
    def test_mismatched_labels(self):
        with self.assertRaises(ValueError): validate_gold(build_plan([self.case],self.routes),[{**self.query,'gold_arguments':{}}])

if __name__=='__main__': unittest.main()
