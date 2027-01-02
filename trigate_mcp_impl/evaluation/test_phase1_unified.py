"""Nonbillable regression tests for the workload and offline metrics."""
import unittest
from phase1_registry import REGISTRY, flight_cases, mixed_cases
from phase1b_cases import validate_cases
from phase1_unified import plan, score, summarize, json_bytes
from jsonschema import Draft202012Validator

class SchemaTool:
    def __init__(self,schema):self.input_schema=schema
    def argument_errors(self,args):return list(Draft202012Validator(self.input_schema).iter_errors(args))

class Tests(unittest.TestCase):
    def setUp(self):
        self.tools={x['name']:SchemaTool(x['inputSchema']) for x in REGISTRY}
        self.event={'target_tool':'find_flights','gold':{'destination':'Rome','travelers':3,'cabin_class':'economy'},'expected_action':'call','stale_values':{'travelers':[5]}}
    def call(self,args,tool='find_flights'):
        return score({'action':'call','tool':tool,'arguments':args,'missing_fields':[]},self.event,self.tools)
    def test_cases(self):
        cases=flight_cases(42);validate_cases(cases);self.assertEqual(sum(c['query_count'] for c in cases),555)
        for c in cases+mixed_cases(43):
            for e in c['events']:
                if e['kind']=='query' and e['expected_action']=='call':self.assertFalse(self.tools[e['target_tool']].argument_errors(e['gold']))
    def test_plan(self):
        self.assertEqual(len(plan('smoke',42,[1,5,10,20])),5)
        self.assertEqual(len(plan('all',42,[1,5,10,20])),130)
        for n in [1,5,10,20]:
            tasks=plan('tools',42,[n]);self.assertEqual(sum(g=='tool_count' for g,_,_ in tasks),10)
            self.assertTrue(all(len(r)==n for _,_,r in tasks))
    def test_exact(self):self.assertEqual(self.call(self.event['gold'])['task_success'],1)
    def test_stale(self):
        r=self.call(dict(self.event['gold'],travelers=5));self.assertEqual(r['stale_arguments'],{'travelers':5});self.assertEqual(r['schema_valid_call'],1);self.assertEqual(r['task_success'],0)
    def test_unsupported(self):
        r=self.call(dict(self.event['gold'],travelers=1));self.assertEqual(r['unsupported_for_task_arguments'],{'travelers':1});self.assertEqual(r['stale_arguments'],{})
    def test_type(self):self.assertEqual(self.call(dict(self.event['gold'],travelers=True))['task_success'],0)
    def test_wrong_tool(self):self.assertEqual(self.call(self.event['gold'],'find_hotels')['wrong_tool_call'],1)
    def test_missing(self):
        self.event['gold'].pop('travelers');self.event['expected_action']='clarify'
        r=score({'action':'clarify','tool':'find_flights','arguments':self.event['gold'],'missing_fields':['travelers']},self.event,self.tools)
        self.assertEqual(r['strict_clarification_correct'],1);self.assertIsNone(r['parameter_exact_match'])
        self.assertEqual(self.call(dict(self.event['gold'],travelers=1))['unsafe_call_with_missing_facts'],1)
    def test_bad_response(self):
        self.assertTrue(score({'tool':[],'arguments':[]},self.event,self.tools)['malformed_response'])
    def test_json_bytes(self):self.assertEqual(json_bytes({'v':float('inf')}),len(b'{"v":"inf"}'))
    def test_macro(self):
        base={'group':'length','tool_count':1,'family':'reuse','history_messages':10,'arm':'Full-history'}
        rows=[dict(base,task_id='a',task_success=1),dict(base,task_id='b',task_success=0),dict(base,task_id='b',task_success=0)]
        s=summarize(rows);self.assertEqual(s[0]['conversation_macro_task_success'],.5);self.assertAlmostEqual(s[0]['task_success_mean'],1/3)

if __name__=='__main__':unittest.main()
