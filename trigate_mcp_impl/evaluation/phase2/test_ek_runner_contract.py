"""Offline runner contract with mocked router/reader/native dependencies.
No claim about the actual live reader, API, or external memory services.
"""
import asyncio
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS,ModuleType
from unittest import TestCase
from unittest.mock import patch
import sys
from core.models import Tool
from .test_ek_adapter import Scripted,candidate
from .ek_estimate_budget import estimate
from .ek_audit_review import export


def stub(name,**kw):
    m=ModuleType(name);m.__dict__.update(kw);return m


def read_rows(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


class RunnerContractTest(TestCase):
    def test_real_runner_contract_two_ek_arms_mocked_reader(self):
        from trigate_ek.engine import canonical
        def mock_reader(client,model,tools,query,context):
            t=tools[0];args=context[t.name]['argument_hints']
            return {'action':'call','tool':t.name,'arguments':args,'missing_fields':[]},{'input_tokens':20,'output_tokens':5},None
        dependencies={
            'trigate':stub('trigate',Tool=Tool),
            'evaluation.phase2.datasets':stub('evaluation.phase2.datasets',load_mem2act=None,load_trigate=None,dump=canonical,validate_case=None,sha=None),
            'evaluation.phase2.provider':stub('evaluation.phase2.provider',REGISTRY=[]),
            'evaluation.phase2.orchestrator':stub('evaluation.phase2.orchestrator',Router=None,build_trace=None,read=mock_reader,PROTOCOL='mock'),
            'evaluation.phase2.tool_index':stub('evaluation.phase2.tool_index',ToolIndex=None,json_text=canonical)}
        file=Path(__file__).with_name('run_phase2.py');spec=importlib.util.spec_from_file_location('evaluation.phase2._runner_contract',file);runner=importlib.util.module_from_spec(spec)
        registry=[{'name':'patent_lookup','description':'Find a patent by ID','inputSchema':{'type':'object','properties':{'patent_id':{'type':'string'}},'required':['patent_id'],'additionalProperties':False}}]+[{'name':f'noise_{i}','description':'Unrelated tool','inputSchema':{'type':'object','properties':{}}} for i in range(11)]
        c=candidate('alpha','US123');case={'dataset':'Mem2ActBench','case_id':'synthetic_contract','registry':registry,'events':[{'kind':'message','text':c['quote']},{'kind':'query','text':'Look up alpha','target_tool':'patent_lookup','gold':{'patent_id':'US123'},'expected_action':'call'}]}
        route={'shortlist':['patent_lookup'],'candidates':['patent_lookup'],'routing_ms':2.,'router_input_tokens':3,'router_output_tokens':1,'router_embedding_calls':1,'router_embedding_tokens':2,'router_llm_calls':1,'routing_fallback':False}
        args=NS(model='test',embedding_model='test',ig_threshold=.60,top_k=10,route_k=10,audit=True)
        with TemporaryDirectory() as tmp,patch.dict(sys.modules,dependencies):
            spec.loader.exec_module(runner);run=Path(tmp)
            for arm in ('TriGate-EK','Structured-EKV'):
                asyncio.run(runner.run_case(case,arm,0,run,None,Scripted([[c]]),args,[route,route]))
            runner.summarize(run)
            rows=read_rows(run/'queries.jsonl');self.assertEqual([x['parameter_exact_match'] for x in rows],[1,1])
            self.assertEqual([x['router_shortlist_hit'] for x in rows],[1,1])
            self.assertEqual(len(read_rows(run/'cases.jsonl')),2)
            audit=read_rows(run/'gate_audit.jsonl');self.assertEqual(len(audit),4)
            for row in audit:
                if row['kind']=='message':
                    self.assertEqual(row['source_message'],c['quote']);self.assertEqual(row['gate_audit']['selected_tools'],['patent_lookup']);self.assertTrue(row['gate_audit']['links'][0]['admitted'])
            self.assertTrue((run/'summary.csv').is_file())
            # The adjudication worksheet exports actual linked admission decisions.
            export(run/'gate_audit.jsonl',run/'review')
            self.assertIn('yes', (run/'review'/'candidate_review.csv').read_text())

    def test_budget_shared_routing_not_multiplied(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);arms=['TriGate-EK','Structured-EKV'];base={'dataset':'D','case_id':'x','repeat':0}
            (p/'manifest.json').write_text(json.dumps({'settings':{'arms':arms}}))
            def put(name,rows):(p/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            put('cases.jsonl',[dict(base,arm=a,status='complete') for a in arms])
            put('routing.jsonl',[dict(base,router_input_tokens=100,router_output_tokens=10,router_embedding_tokens=20,routing_ms=1000)])
            put('queries.jsonl',[dict(base,arm=a,internal_input_tokens=40,reader_input_tokens=10,internal_output_tokens=4,reader_output_tokens=1,embedding_tokens_since_query=5) for a in arms])
            put('method_wall.jsonl',[dict(base,arm=a,wall_ms=2000) for a in arms])
            result=estimate(p,10,(1.,2.,3.))
            self.assertEqual(result['projected_known_llm_input_tokens'],2000)
            self.assertEqual(result['projected_known_llm_output_tokens'],200)
            self.assertEqual(result['projected_known_embedding_tokens'],300)
            self.assertEqual(result['unknown_internal_usage_arms'],[])
