"""Offline tests: real installed TriGate gates, injected deterministic encoder fixtures.
Never use these fake encoders for a benchmark or report their scores as model results.
"""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from core.models import Tool
from .slm_backend import TriGateSLMBackend, ZERO
from .slm_extractor import split_clauses
from .slm_retrieval import bm25

class FixtureEncoders:
    def __init__(self): self.static_vectors={}
    def vectors(self, texts):return [np.ones(8,dtype=np.float32) for _ in texts]
    def tokens(self,texts):return sum(len(t.split()) for t in texts)
    def nli(self,text):
        s=text.lower()
        return {'other':.99 if 'my friend' in s else .01,'hyp':.99 if 'hypothetically' in s else .01,
                'update':.95 if 'actually' in s or 'change' in s else .01,'self':.98,'negated':.99 if 'not ' in s else .01}
    def entities(self,text,labels):return []


def flight():
    return Tool.from_mcp({'name':'flight','description':'Book a flight', 'inputSchema':{'type':'object','properties':{
        'travelers':{'type':'integer','minimum':1},'destination':{'type':'string'},
        'cabin':{'type':'string','enum':['economy','business','premium economy']},'timezone':{'type':'string'}},'required':['travelers']}})

def calendar():
    return Tool.from_mcp({'name':'calendar','description':'Schedule calendar event','inputSchema':{'type':'object','properties':{'timezone':{'type':'string'},'title':{'type':'string'}},'required':['title']}})

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.models=FixtureEncoders();self.flight=flight();self.calendar=calendar();self.t=1000
        self.b=self.make('a')
    def tearDown(self): self.b.close();self.tmp.cleanup()
    def make(self,name):
        b=TriGateSLMBackend(full_catalog=[self.flight,self.calendar],path=Path(self.tmp.name)/name,top_k=10,ig_threshold=.60,models=self.models)
        # Domain assignment is an explicitly controlled fixture, not a model result.
        b.binder.tags.update(flight=('travel',),calendar=('calendar',));b.set_tools([self.flight]);return b
    def add(self,s):
        self.t+=1;self.assertEqual(self.b.add(s,self.t),ZERO)
    def read(self,q='Book my flight'):
        self.t+=1;result,usage=self.b.retrieve(q,self.t);self.assertEqual(usage,ZERO);return result
    def hints(self,context=None,tool='flight'):
        if context is None:context=self.read()
        return context.get(tool,{}).get('argument_hints',{})
    def test_actual_original_gates(self):
        self.assertTrue(self.b.memory.config.rules_only)
        self.assertTrue(self.b.memory.config.enable_IG and self.b.memory.config.enable_FG and self.b.memory.config.enable_OG)
        self.add('My travelers is 5.')
        self.assertEqual(self.hints()['travelers'],5)
        self.assertIn('OG',{a['gate'] for a in self.b.last_audit['gate_audit']})
    def test_verified_correction_removes_stale_snippet(self):
        self.add('My travelers is 5.'); self.add('Actually travelers is 3.')
        self.assertTrue(any(a['gate']=='FG' and a['action']=='Replace' for a in self.b.last_audit['gate_audit']))
        r=self.read();self.assertEqual(self.hints(r)['travelers'],3)
        self.assertNotIn('travelers: 5',json.dumps(r))
    def test_unresolved_conflict_blocks_output(self):
        self.add('My travelers is 5.');self.add('My travelers is 7.')
        self.assertNotIn('travelers',self.hints());self.assertEqual(self.b.snapshot()['active_records'],0)
        self.add('Actually travelers is 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_third_party_hypothetical(self):
        self.add('My travelers is 5.');self.add('My friend travelers is 9.');self.add('Hypothetically travelers is 8.')
        self.assertEqual(self.hints()['travelers'],5)
    def test_longest_literal_enum_and_schema(self):
        self.add('My cabin is premium economy.');self.assertEqual(self.hints()['cabin'],'premium economy')
        self.add('My travelers is 0.');self.assertNotIn('travelers',self.hints())
    def test_anaphoric_correction(self):
        self.add('My travelers is 5.');self.add('Actually make that 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_negation_retracts_exact_value(self):
        self.add('My cabin is economy.');self.add('I do not want economy.');self.assertNotIn('cabin',self.hints())
    def test_explicit_correction_negation(self):
        self.add('My cabin is economy.');self.add('Actually I do not want economy.');self.assertNotIn('cabin',self.hints())
    def test_negation_then_contrast(self):
        self.add('My travelers is 5.');self.add('Not 5 but 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_entity_scopes(self):
        self.add('For project Alpha, destination is Paris.');self.add('For project Beta, destination is Rome.')
        self.assertEqual(self.hints(self.read('Book project Alpha'))['destination'],'Paris')
        self.assertEqual(self.hints(self.read('Book project Beta'))['destination'],'Rome')
        self.assertNotIn('destination',self.hints())
    def test_cross_tool_route_preserves_memory(self):
        self.add('My timezone is UTC.');self.b.set_tools([self.calendar]);self.add('My title is Review.')
        self.assertEqual(self.hints(self.read('Schedule my calendar event'),tool='calendar')['timezone'],'UTC')
        self.b.set_tools([self.flight]);self.assertEqual(self.hints()['timezone'],'UTC')
    def test_note_and_snapshot(self):
        self.add('I enjoy quiet places with natural scenery.')
        r=self.read('Find quiet places');self.assertIn('quiet places',json.dumps(r));s=self.b.snapshot()
        self.assertGreater(s['serialized_records_bytes'],0);self.assertGreater(s['stored_records'],0)
        self.assertGreater(s['embedding_calls'],0);self.assertTrue((self.b.path/'slm_backend_metadata.json').exists())
    def test_case_isolation(self):
        self.add('My destination is Paris.');self.assertEqual(self.hints()['destination'],'Paris')
        other=self.make('b')
        try:
            ctx,usage=other.retrieve('Book my flight',self.t+1);self.assertEqual(ctx,{});self.assertEqual(usage,ZERO)
            self.assertEqual(other.snapshot()['stored_records'],0)
        finally:other.close()
    def test_unknown_tool_fails(self):
        t=Tool.from_mcp({'name':'unknown','inputSchema':{'type':'object','properties':{}}})
        with self.assertRaises(ValueError): self.b.set_tools([t])
    def test_decimal_clause_split_and_bm25(self):
        parts=split_clauses('My value is 3.14; however, change it.')
        self.assertEqual(parts[0][0],'My value is 3.14');self.assertGreater(bm25('quiet garden',['quiet garden','calendar event'])[0],0)

if __name__=='__main__':unittest.main()
