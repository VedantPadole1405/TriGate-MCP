"""Synthetic regression tests, no external service calls or benchmark gold."""
from types import SimpleNamespace as NS
import unittest
from core.models import Tool
from .ek_adapter import EKAdapter, literal_supported
from .test_ek_adapter import Scripted, candidate, tool


def make_tool(name,props):
    return Tool.from_mcp({'name':name,'description':name.replace('_',' '),'inputSchema':{'type':'object','properties':props,'required':list(props),'additionalProperties':False}})


def fact(tool_name,field,value,label,quote,mention='',evidence='new'):
    return dict(candidate(label,value,quote,evidence,tool_name),field=field,entity_quote=mention)


def adapter(events,tools,control=False):
    return EKAdapter(None,Scripted(events),NS(model='test',embedding_model='test',ig_threshold=.60,ek_policy='permissive',ek_structured_control=control),tools,full_catalog=tools)


class ExtractionRepairTest(unittest.TestCase):
    def test_literal_unquoted_string_recovery_both_arms(self):
        c=candidate('alpha','ID-101');c.pop('value');c['value_json']='ID-101'
        for control in (False,True):
            a=adapter([[c]],[tool()],control);res=a.add(c['quote'],1)
            self.assertEqual(res['audit']['links'][0]['value_decode_method'],'source_literal_string')
            self.assertEqual(a.retrieve('alpha',2)['patent_lookup']['argument_hints'],{'patent_id':'ID-101'})

    def test_raw_string_must_be_source_literal(self):
        c=candidate('alpha','ID-101');c.pop('value');c['value_json']='ID-999'
        a=adapter([[c]],[tool()]);self.assertEqual(a.add(c['quote'],1)['audit']['validated_count'],0)

    def test_valid_json_wrong_type_not_coerced(self):
        c=candidate('alpha',123);a=adapter([[c]],[tool()])
        self.assertEqual(a.add(c['quote'],1)['audit']['rejected'],['schema_mismatch'])

    def test_wrong_numeric_schema_not_coerced(self):
        t=make_tool('schedule',{'days':{'type':'integer'}})
        c=fact(t.name,'days','7','workshop','workshop lasts 7 days','workshop')
        a=adapter([[c]],[t]);self.assertEqual(a.add(c['quote'],1)['audit']['rejected'],['schema_mismatch'])

    def test_no_repair_of_malformed_container(self):
        t=make_tool('orders',{'items':{'type':'array','items':{'type':'string'}}})
        c=fact(t.name,'items',[], 'cart','cart has A and B','cart');c.pop('value');c['value_json']='[A,B]'
        a=adapter([[c]],[t]);self.assertEqual(a.add(c['quote'],1)['audit']['rejected'],['invalid_value_json'])

    def test_fixed_unit_conversions(self):
        t=make_tool('reserve',{'duration_days':{'type':'integer'},'duration_minutes':{'type':'integer'}})
        d,m=t.fields
        for n,s in [(7,'reserve for the upcoming week'),(7,'reserve for a week'),(14,'reserve for two weeks'),(3,'reserve for three days'),(3,'duration_days: 3.')]:
            with self.subTest(source=s):self.assertTrue(literal_supported(n,s,d))
        self.assertTrue(literal_supported(120,'reserve for two hours',m))
        self.assertTrue(literal_supported(90,'reserve for 1.5 hours',m))

    def test_conversion_rejects_wrong_units_and_ambiguity(self):
        d=make_tool('reserve',{'days':{'type':'integer'}}).fields[0]
        for n,s in [(2,'reserve for two weeks'),(1,'reserve for a week'),(7,'reserve next week'),(7,'reserve for about a week'),(2,'reserve for about 2 weeks'),(3,'reserve for 2 to 3 weeks'),(7,'reserve for a week or two'),(14,'reserve for 2 weeks and 3 days'),(7,'reserve for a week or another week'),(7,'do not reserve for a week'),(14,'if reserved for two weeks')]:
            with self.subTest(source=s):self.assertFalse(literal_supported(n,s,d))

    def test_no_conversion_for_unrelated_field(self):
        f=make_tool('reserve',{'guest_count':{'type':'integer'}}).fields[0]
        self.assertFalse(literal_supported(7,'reserve for a week',f))

    def test_duration_and_location_share_explicit_entity(self):
        t=make_tool('reserve_room',{'location':{'type':'string'},'days':{'type':'integer','minimum':1}})
        msg='Workshop Alpha will be in Denver for two weeks.'
        rows=[fact(t.name,'location','Denver','Workshop Alpha',msg,'Workshop Alpha'),fact(t.name,'days',14,'Workshop Alpha',msg,'Workshop Alpha')]
        a=adapter([rows],[t]);res=a.add(msg,1)
        self.assertEqual(res['audit']['validated_count'],2)
        self.assertEqual(len({l['entity_id'] for l in res['audit']['links']}),1)
        self.assertEqual(a.retrieve('Reserve Workshop Alpha',2)[t.name]['argument_hints'],{'location':'Denver','days':14})

    def test_atomic_identifiers_with_shared_mention_both_arms(self):
        t=make_tool('inspect_sensor',{'sensor_id':{'type':'string'}})
        msg='Sensors with identifiers S-101 and S-202 are installed.'
        rows=[fact(t.name,'sensor_id',x,'sensor '+x,msg,msg) for x in ('S-101','S-202')]
        for control in (False,True):
            a=adapter([rows],[t],control);res=a.add(msg,1);links=res['audit']['links']
            self.assertEqual(len({l['entity_id'] for l in links}),2)
            self.assertEqual([l['ig_action'] for l in links],['Insert','Insert'])
            self.assertTrue(all(l['link_method']=='atomic_identifier' for l in links))
            self.assertEqual(a.retrieve('Inspect S-202',2)[t.name]['argument_hints'],{'sensor_id':'S-202'})
            self.assertEqual(a.retrieve('Inspect S-101',2)[t.name]['argument_hints'],{'sensor_id':'S-101'})
            self.assertEqual(a.retrieve('Inspect a sensor',2)[t.name]['argument_hints'],{})

    def test_distinct_nonliteral_labels_do_not_share_broad_mention(self):
        t=make_tool('inspect_object',{'color':{'type':'string'}});msg='Objects A and B are red and blue.'
        rows=[fact(t.name,'color','red','object A red',msg,msg),fact(t.name,'color','blue','object B blue',msg,msg)]
        a=adapter([rows],[t]);res=a.add(msg,1)
        self.assertEqual(len({l['entity_id'] for l in res['audit']['links']}),2)
        self.assertTrue(all(l['link_method']=='isolated_observation' for l in res['audit']['links']))

    def test_actual_same_entity_conflict_still_quarantines(self):
        t=make_tool('inspect_sensor',{'sensor_id':{'type':'string'}})
        msg='Device Alpha has either ID S-101 or ID S-202.'
        rows=[fact(t.name,'sensor_id',x,'Device Alpha',msg,'Device Alpha',evidence='ambiguous' if i else 'new') for i,x in enumerate(('S-101','S-202'))]
        a=adapter([rows],[t]);res=a.add(msg,1)
        self.assertEqual(len({l['entity_id'] for l in res['audit']['links']}),1)
        self.assertEqual(res['audit']['links'][-1]['fg_action'],'Quarantine')
        self.assertEqual(a.retrieve('Device Alpha',2)[t.name]['argument_hints'],{})

    def test_no_anchor_from_label_alone(self):
        t=make_tool('inspect_sensor',{'sensor_id':{'type':'string'}});msg='The sensor identifier is S-101.'
        c=fact(t.name,'sensor_id','S-202','sensor S-202',msg,msg)
        a=adapter([[c]],[t]);self.assertEqual(a.add(msg,1)['audit']['rejected'],['value_not_source_supported'])

    def test_unknown_entity_ref_not_treated_as_authorized_correction(self):
        c=candidate('alpha','ID-101');c['entity_ref']='unknown';c['evidence']='correction'
        a=adapter([[c]],[tool()]);self.assertEqual(a.add(c['quote'],1)['audit']['rejected'],['unknown_or_unshown_entity_ref'])

if __name__=='__main__':unittest.main()
