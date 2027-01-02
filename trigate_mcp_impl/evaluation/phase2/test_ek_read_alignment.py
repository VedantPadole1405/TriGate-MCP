"""Synthetic read-alignment tests; no benchmark labels or actual model calls."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from core.models import Tool
from .ek_adapter import EKAdapter
from .ek_semantic_keys import query_compatible
from .test_ek_adapter import Scripted


def tool(name, field='shipping_city', desc='Shipping city of delivery address', **schema):
    return Tool.from_mcp({'name':name,'description':'Operate on an order',
        'inputSchema':{'type':'object','properties':{field:{'type':'string','description':desc,**schema}},'required':[field]}})


def proposal(name='prepare_order',field='shipping_city',label='Order Alpha',value='Seattle',evidence='new'):
    return {'tool':name,'field':field,'value':value,'quote':f'{label} {field} is {value}.',
            'entity_label':label,'entity_quote':label,'entity_ref':'','confidence':1.,'entity_confidence':1.,'evidence':evidence}


class ReadAlignmentTests(unittest.TestCase):
    def make(self,ts,events,control=False):
        self.client=Scripted(events)
        return EKAdapter(None,self.client,NS(model='test',embedding_model='test',ig_threshold=.60,
                         route_k=10,ek_policy='permissive',ek_structured_control=control),ts,'case',full_catalog=ts)
    def pair(self,**schema):
        return [tool('prepare_order'),tool('dispatch_order','city','Shipping city of delivery address',**({'minLength':2}|schema))]
    def add(self,a,t,c,now=1):
        a.set_tools([t]);a.add(c['quote'],now)
    def test_cross_tool_fallback_and_control(self):
        for control in (False,True):
            with self.subTest(control=control):
                ts=self.pair();c=proposal();a=self.make(ts,[[c]],control)
                self.add(a,ts[0],c);before=a.engine.snapshot(a.ctx);rev=a.engine.revision
                a.set_tools(ts[1:]);out=a.retrieve('Dispatch Order Alpha',2)
                self.assertEqual(out['dispatch_order']['argument_hints'],{'city':'Seattle'})
                self.assertNotEqual(a.keymap.mapped[ts[0].name].fields[0].key,a.keymap.mapped[ts[1].name].fields[0].key)
                audit=a.last_audit['gate_audit'];self.assertEqual(audit['query_field_alignment'][0]['method'],'query_semantic_match')
                self.assertEqual(audit['retrieval_eligibility'][0]['semantic_binding_count'],1)
                self.assertEqual(audit['decisions'][0]['gate'],'OG')
                self.assertEqual(before,a.engine.snapshot(a.ctx));self.assertEqual(rev,a.engine.revision)
                self.assertEqual(len(self.client.requests),1) # no extra extractor/reader calls
    def test_exact_match_retains_priority_even_if_inactive(self):
        ts=self.pair();c=proposal();d=proposal('dispatch_order','city',value='Boston');a=self.make(ts,[[c],[d]])
        self.add(a,ts[0],c);self.add(a,ts[1],d,2)
        self.assertEqual(a.retrieve('Dispatch Order Alpha',3)['dispatch_order']['argument_hints'],{'city':'Boston'})
        exact=a.keymap.mapped[ts[1].name].fields[0].key
        for (_,_,k),slot in a.engine.slots.items():
            if k==exact:slot.alternatives=[replace(m,active=False) for m in slot.alternatives]
        self.assertEqual(a.retrieve('Dispatch Order Alpha',3),{})
        self.assertEqual(a.last_audit['gate_audit']['query_field_alignment'],[])
    def test_target_schema_revalidated(self):
        ts=self.pair(pattern='^[A-Z]+$');c=proposal();a=self.make(ts,[[c]])
        self.add(a,ts[0],c);a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
        self.assertEqual(a.last_audit['gate_audit']['retrieval_eligibility'][0]['reason'],'no_eligible_profiles')
    def test_type_mismatch_rejected(self):
        ts=self.pair(type='integer');c=proposal();a=self.make(ts,[[c]])
        self.add(a,ts[0],c);a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
        self.assertEqual(a.last_audit['gate_audit']['retrieval_eligibility'][0]['semantic_binding_count'],0)
    def test_distinct_departure_arrival_same_field(self):
        ts=[tool('a','city','Departure city of journey'),tool('b','city','Arrival city of journey',minLength=2)]
        self.assertFalse(query_compatible(ts[0].fields[0],ts[1].fields[0]))
    def test_distinct_generic_identifiers(self):
        a=tool('a','id','Customer identifier');b=tool('b','id','Order identifier',minLength=2)
        self.assertFalse(query_compatible(a.fields[0],b.fields[0]))
    def test_ambiguous_anchors_do_not_map(self):
        ts=[tool('prepare_order'),tool('second_order',minLength=1),tool('dispatch_order','city','Shipping city of delivery address',minLength=2)]
        c=proposal();d=proposal('second_order',value='Boston');a=self.make(ts,[[c],[d]])
        self.add(a,ts[0],c);self.add(a,ts[1],d,2);a.set_tools(ts[2:])
        self.assertEqual(a.retrieve('Dispatch Order Alpha',3),{})
        self.assertEqual(a.last_audit['gate_audit']['query_field_alignment'][0]['method'],'query_no_match')
    def test_disclosure_checks_actual_target_key(self):
        ts=self.pair();c=proposal();a=self.make(ts,[[c]]);self.add(a,ts[0],c)
        seen=[]
        def check(m,t,f,ctx):
            seen.append((t.name,f.key,m.key));return t.name!='dispatch_order'
        a.engine.policy=replace(a.engine.policy,can_disclose=check)
        a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
        self.assertTrue(any(t=='dispatch_order' and fk!=mk for t,fk,mk in seen))
    def test_ambiguity_not_bypassed(self):
        ts=self.pair();c=proposal();d=proposal(value='Boston',evidence='ambiguous');a=self.make(ts,[[c],[d]])
        self.add(a,ts[0],c);self.add(a,ts[0],d,2);a.set_tools(ts[1:]);out=a.retrieve('Dispatch Order Alpha',3)
        self.assertEqual(out['dispatch_order']['argument_hints'],{})
        self.assertIn('city',out['dispatch_order']['ambiguous_fields'])
    def test_entities_stay_separate(self):
        ts=self.pair();c=proposal();d=proposal(label='Order Beta',value='Boston');a=self.make(ts,[[c],[d]])
        self.add(a,ts[0],c);self.add(a,ts[0],d,2);a.set_tools(ts[1:]);out=a.retrieve('Dispatch Order Beta',3)
        self.assertEqual(out['dispatch_order']['argument_hints'],{'city':'Boston'})
        self.assertEqual(a.retrieve('Dispatch the order',3)['dispatch_order']['argument_hints'],{})
    def test_scope_isolation(self):
        ts=self.pair();c=proposal();a=self.make(ts,[[c]]);self.add(a,ts[0],c)
        a.ctx=replace(a.ctx,task='other');a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
    def test_no_records_not_recoverable(self):
        ts=self.pair();a=self.make(ts,[[]]);a.set_tools(ts[:1]);a.add('Unrelated historical statement',1)
        a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
        self.assertEqual(a.last_audit['gate_audit']['retrieval_eligibility'][0]['reason'],'no_key_association')
    def test_low_similarity_does_not_map(self):
        ts=self.pair();c=proposal();a=self.make(ts,[[c]])
        self.add(a,ts[0],c);a.keymap.sim=lambda x,y:.89
        a.set_tools(ts[1:]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
    def test_one_source_key_not_used_for_two_fields(self):
        src=tool('prepare_order');dst=Tool.from_mcp({'name':'dispatch_order','description':'Dispatch order',
            'inputSchema':{'type':'object','properties':{
                'city':{'type':'string','description':'Shipping city of delivery address','minLength':2},
                'shipping_city':{'type':'string','description':'Shipping city of delivery address','minLength':3}}}})
        c=proposal();a=self.make([src,dst],[[c]]);self.add(a,src,c);a.set_tools([dst]);self.assertEqual(a.retrieve('Dispatch Order Alpha',2),{})
        self.assertEqual({r['reason'] for r in a.last_audit['gate_audit']['query_field_alignment']},{'same source key proposed for multiple fields'})
    def test_complex_schemas_not_aliased(self):
        a=tool('a',type='array',items={'type':'string'});b=tool('b',type='array',items={'type':'string'},minItems=1)
        self.assertFalse(query_compatible(a.fields[0],b.fields[0]))


if __name__=='__main__':unittest.main()
