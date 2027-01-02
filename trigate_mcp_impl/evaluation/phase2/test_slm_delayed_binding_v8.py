"""Offline structural/regression tests. Actual TriGate gates, deterministic encoders.
Not model accuracy tests and not Mem2ActBench results.
"""
from __future__ import annotations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from core.models import Tool
from .slm_backend_v8 import TriGateSLMBackendV8, ZERO
from .slm_open_facts_v8 import OPEN_LABELS
from .test_slm_backend import FixtureEncoders, flight, calendar


def tool(name,fields):
    return Tool.from_mcp({'name':name,'description':name.replace('_',' '),'inputSchema':{'type':'object','properties':fields}})

class Spy(FixtureEncoders):
    def __init__(self):super().__init__();self.ner_labels=[]
    def entities(self,text,labels):
        self.ner_labels.append(tuple(labels));return []

class TypedCity(Spy):
    def entities(self,text,labels):
        super().entities(text,labels)
        return [{'start':text.index('Paris'),'end':text.index('Paris')+5,'text':'Paris','label':'location','score':.9}] if 'Paris' in text else []

class Uncertain(Spy):
    def nli(self,s):
        p=super().nli(s)
        if 'maybe mine' in s.lower():p.update(self=.35,other=.32,hyp=.20)
        return p

class V8Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.models=Spy();self.f=flight();self.c=calendar();self.t=1000;self.instances=[]
        self.b=self.make([self.f,self.c]);self.b.set_tools([self.f])
    def tearDown(self):
        for b in self.instances:b.close()
        self.tmp.cleanup()
    def make(self,tools,models=None):
        b=TriGateSLMBackendV8(full_catalog=tools,path=Path(self.tmp.name)/str(len(self.instances)),top_k=10,ig_threshold=.6,models=models or self.models)
        self.instances.append(b);return b
    def add(self,msg,b=None):
        self.t+=1;self.assertEqual((b or self.b).add(msg,self.t),ZERO)
    def read(self,q='Book my flight',b=None):
        self.t+=1;r,usage=(b or self.b).retrieve(q,self.t);self.assertEqual(usage,ZERO);return r
    def hints(self,r=None,name='flight'):
        return (r if r is not None else self.read()).get(name,{}).get('argument_hints',{})
    def facts(self,b=None):
        b=b or self.b
        return {(m.key,json.dumps(m.value)) for m in b.memory.visible() if b.memory.provenance.get(m.key,{}).get('kind')=='open_fact'}
    def test_write_route_independence_and_generic_ner(self):
        self.b.set_tools([]);self.add('I want 5 travelers on my flight.')
        b=self.make([self.f,self.c]);b.set_tools([self.c]);self.add('I want 5 travelers on my flight.',b)
        self.assertEqual(self.facts(),self.facts(b));self.assertTrue(self.facts())
        self.assertTrue(all(labels==OPEN_LABELS for labels in self.models.ner_labels))
        self.assertFalse(b.last_audit['write_schema_binding'])
        self.b.set_tools([self.f]);self.assertEqual(self.hints()['travelers'],5)
    def test_late_binding_reuses_fact_for_different_tools(self):
        g=tool('reserve_trip',{'passenger_count':{'type':'integer','minimum':1}})
        b=self.make([self.f,g]);b.set_tools([]);self.add('My travelers is 5.',b);before=self.facts(b)
        b.set_tools([self.f,g]);r=self.read(b=b)
        self.assertEqual(self.hints(r)['travelers'],5);self.assertEqual(self.hints(r,g.name)['passenger_count'],5)
        self.assertEqual(before,self.facts(b));self.assertEqual(len(b.last_audit['delayed_binding_values']),2)
    def test_read_does_not_mutate_memory(self):
        self.add('My travelers is 5.');before=self.facts();rev=self.b.memory.store.revision
        self.read();self.read('Book a flight again');self.assertEqual(before,self.facts());self.assertEqual(rev,self.b.memory.store.revision)
    def test_original_gates_and_explicit_correction(self):
        self.add('I want 5 travelers on my flight.');self.assertTrue(any(a['gate']=='IG' and a['action']=='Insert' for a in self.b.last_audit['gate_audit']))
        self.add('Actually change the travelers to 3.')
        self.assertTrue(any(a['gate']=='FG' and a['action']=='Replace' for a in self.b.last_audit['gate_audit']))
        r=self.read();self.assertEqual(self.hints(r)['travelers'],3);self.assertNotIn('5 travelers',json.dumps(r))
        self.assertTrue(any(a['gate']=='OG' and a['action']=='Admit' for a in self.b.last_audit['gate_audit']))
    def test_alias_correction(self):
        self.add('My travelers is 5.');self.add('Actually passengers is 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_anaphoric_correction(self):
        self.add('My travelers is 5.');self.add('Actually make that 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_ambiguous_anaphoric_update_quarantines(self):
        self.add('My travelers is 5 and budget is 200.');self.add('Actually make that 3.')
        self.assertNotIn('travelers',self.hints());self.assertTrue(self.b.memory.blocked)
    def test_negation_and_contrast(self):
        self.add('My travelers is 5.');self.add('Not 5 but 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_negation_blocks_stale_enum(self):
        self.add('My cabin is economy.');self.add('I do not want economy.');r=self.read()
        self.assertNotIn('cabin',self.hints(r));self.assertNotIn('economy',json.dumps(r))
    def test_conflict_and_recovery(self):
        self.add('My travelers is 5.');self.add('My travelers is 7.')
        self.assertNotIn('travelers',self.hints());self.add('Actually travelers is 3.');self.assertEqual(self.hints()['travelers'],3)
    def test_third_party_hypothetical_ignored(self):
        self.add('My travelers is 5.');self.add('My friend wants 9 travelers.');self.add('Hypothetically travelers is 8.')
        r=self.read();self.assertEqual(self.hints(r)['travelers'],5);self.assertNotIn('9 travelers',json.dumps(r));self.assertNotIn('8 travelers',json.dumps(r))
    def test_open_value_may_fail_actual_tool_schema(self):
        self.add('My travelers is 0.');self.assertTrue(any(v=='0' for _,v in self.facts()));self.assertNotIn('travelers',self.hints())
    def test_exact_enum_projection(self):
        self.add('My cabin is Premium Economy.');self.assertEqual(self.hints()['cabin'],'premium economy')
    def test_ambiguous_field_abstains(self):
        g=tool('ambiguous',{'count_a':{'type':'integer'},'count_b':{'type':'integer'}})
        b=self.make([g]);self.add('My travelers is 5.',b);b.set_tools([g]);self.assertEqual(self.hints(self.read(b=b),g.name),{})
    def test_ambiguous_competing_fact_values_abstain(self):
        self.add('My travelers is 5.');self.add('My passengers is 7.');self.assertNotIn('travelers',self.hints())
    def test_distinct_roles_do_not_cross(self):
        g=tool('route',{'origin':{'type':'string'},'destination':{'type':'string'}});b=self.make([g]);b.set_tools([g]);self.add('My origin is Boston and destination is Paris.',b)
        self.assertEqual(self.hints(self.read(b=b),g.name),{'origin':'Boston','destination':'Paris'})
    def test_typed_generic_mention_late_binding(self):
        g=tool('weather',{'city':{'type':'string'}});b=self.make([g],TypedCity());self.add('I will visit Paris.',b);b.set_tools([g]);self.assertEqual(self.hints(self.read('Check weather',b),g.name)['city'],'Paris')
    def test_uncertain_note_not_fact(self):
        b=self.make([self.f],Uncertain());self.add('Maybe mine: travelers is 7.',b);b.set_tools([self.f]);r=self.read(b=b)
        self.assertNotIn('travelers',self.hints(r));self.assertIn('ownership_uncertain',json.dumps(r));self.assertFalse(self.facts(b))
    def test_named_entity_separation(self):
        self.add('For project Alpha, destination is Paris.');self.add('For project Beta, destination is Rome.')
        self.assertEqual(self.hints(self.read('Book project Alpha'))['destination'],'Paris');self.assertEqual(self.hints(self.read('Book project Beta'))['destination'],'Rome');self.assertNotIn('destination',self.hints())
    def test_named_entity_correction_preserves_other_entity(self):
        self.add('For project Alpha, destination is Paris.');self.add('For project Beta, destination is Rome.');self.add('For project Alpha, actually change destination to Berlin.')
        self.assertEqual(self.hints(self.read('Book project Alpha'))['destination'],'Berlin');r=self.read('Book project Beta');self.assertEqual(self.hints(r)['destination'],'Rome');self.assertNotIn('Berlin',json.dumps(r))
    def test_case_isolation(self):
        self.add('My destination is Paris.');b=self.make([self.f]);b.set_tools([self.f]);self.assertEqual(self.read(b=b),{});self.assertEqual(b.snapshot()['stored_records'],0)
    def test_unknown_tool_rejected(self):
        with self.assertRaises(ValueError):self.b.set_tools([tool('unknown',{})])
    def test_usage_and_metadata(self):
        self.add('My travelers is 5.');self.read();snap=self.b.snapshot()
        self.assertGreater(snap['stored_records'],0);self.assertGreater(snap['serialized_records_bytes'],0);self.assertGreater(snap['embedding_calls'],0)
        self.assertIn('v8',self.b.metadata['variant']);self.assertIn('IG',self.b.metadata['source_sha256'])

if __name__=='__main__':unittest.main()
