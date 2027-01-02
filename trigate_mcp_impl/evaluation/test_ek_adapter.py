"""Offline adapter contract tests with a scripted model; no external services."""
from types import SimpleNamespace as NS
import json
import unittest
from core.models import Tool
from .ek_adapter import EKAdapter, literal_supported, EXTRACTION_FORMAT


def tool(name='patent_lookup'):
    return Tool.from_mcp({'name':name,'description':'Find a patent by ID','inputSchema':{'type':'object','properties':{'patent_id':{'type':'string'}},'required':['patent_id'],'additionalProperties':False}})


def candidate(label,value,quote=None,evidence='new',tool_name='patent_lookup'):
    return {'tool':tool_name,'field':'patent_id','value':value,'entity_label':label,'quote':quote or f'{label} has patent ID {value}',
            'confidence':1.,'entity_confidence':1.,'evidence':evidence,'entity_quote':'','entity_ref':''}


class Scripted:
    def __init__(self,events):
        self.events=iter(events);self.requests=[];self.formats=[]
        self.chat=NS(completions=NS(create=self.chat_create));self.embeddings=NS(create=self.embed)
    def chat_create(self,**kw):
        self.requests.append(json.loads(kw['messages'][1]['content']))
        self.formats.append(kw['response_format'])
        data=[dict(c) for c in next(self.events)]
        for c in data:
            if 'value' in c: c['value_json']=json.dumps(c.pop('value'))
        return NS(choices=[NS(message=NS(content=json.dumps({'intent':'extract','candidates':data})),finish_reason='stop')],usage=NS(prompt_tokens=10,completion_tokens=5))
    def embed(self,**kw):return NS(data=[NS(embedding=[1.,0.])],usage=NS(total_tokens=4))


class AdapterTests(unittest.TestCase):
    def make(self,events,tools=None):
        tools=tools or [tool()]; self.client=Scripted(events)
        # Constant embeddings test mechanics only; use exact-label selection
        # for selection tests, and real embeddings for live experiments.
        return EKAdapter(None,self.client,NS(model='test',embedding_model='test',ig_threshold=.60),tools,'case',full_catalog=tools)
    def test_literal(self):
        self.assertTrue(literal_supported({'sku':'A1','count':3},'A1 quantity 3'))
        self.assertFalse(literal_supported('A-1','A 1'))
        self.assertFalse(literal_supported(3,'30'))
    def test_full_catalog_required(self):
        with self.assertRaises(ValueError):EKAdapter(None,Scripted([]),NS(),[tool()])
    def test_distinct_entities(self):
        a=self.make([[candidate('alpha','US123')],[candidate('beta','US456')]])
        a.add('alpha has patent ID US123',1);a.add('beta has patent ID US456',2)
        self.assertEqual(a.snapshot()['stored_records'],2)
        result=a.retrieve('Look up alpha',3)['patent_lookup']
        self.assertEqual(result['argument_hints'],{'patent_id':'US123'})
        self.assertEqual(a.retrieve('Look up beta',3)['patent_lookup']['argument_hints'],{'patent_id':'US456'})
        self.assertEqual(a.retrieve('Look up the patent',3)['patent_lookup']['entity_status'],'ambiguous')
    def test_duplicate(self):
        c=candidate('alpha','US123');a=self.make([[c],[c]])
        a.add(c['quote'],1);a.add(c['quote'],2)
        self.assertEqual(a.snapshot()['stored_records'],1)
    def test_correction(self):
        c=candidate('alpha','US123');new=candidate('alpha','US456','Actually alpha has patent ID US456','correction');a=self.make([[c],[new]])
        a.add(c['quote'],1);a.add(new['quote'],2)
        self.assertEqual(a.retrieve('alpha',3)['patent_lookup']['argument_hints'],{'patent_id':'US456'})
    def test_conflict(self):
        c=candidate('alpha','US123');new=candidate('alpha','US456');a=self.make([[c],[new]])
        a.add(c['quote'],1);a.add(new['quote'],2)
        self.assertEqual(a.snapshot()['active_resolved_records'],0)
        self.assertEqual(a.retrieve('alpha',3)['patent_lookup']['argument_hints'],{})
    def test_reject_bad_quote(self):
        a=self.make([[candidate('alpha','invented')]])
        info=a.add('alpha has patent ID US123',1)
        self.assertEqual(info['audit']['validated_count'],0);self.assertEqual(a.snapshot()['stored_records'],0)
    def test_reject_bad_type(self):
        c=candidate('alpha',123);a=self.make([[c]])
        self.assertEqual(a.add(c['quote'],1)['audit']['validated_count'],0)
    def test_shortlist_is_hard_admission_boundary(self):
        c=candidate('alpha','US123',tool_name='other_lookup');a=self.make([[c]],[tool(),tool('other_lookup')]);a.set_tools([tool()]);info=a.add(c['quote'],1)
        self.assertEqual(a.snapshot()['stored_records'],0)
        self.assertEqual(info['audit']['rejected'],['tool_not_in_shortlist'])
        self.assertEqual(a.retrieve('alpha',2),{})
        a.set_tools([tool('other_lookup')]);self.assertEqual(a.retrieve('alpha',2),{})

    def test_usage_and_no_gold(self):
        c=candidate('alpha','US123');a=self.make([[c]])
        info=a.add(c['quote'],1)
        self.assertEqual(info['internal_input_tokens'],10)
        self.assertGreater(a.snapshot()['embedding_calls'],0)
        self.assertEqual(set(self.client.requests[0]),{'current_message','known_entities','selected_tools'})

    def test_structured_extraction_enum(self):
        c=candidate('alpha','US123'); a=self.make([[c]])
        a.add(c['quote'],1)
        fmt=self.client.formats[0]
        self.assertTrue(fmt['json_schema']['strict'])
        props=fmt['json_schema']['schema']['properties']['candidates']['items']['properties']
        self.assertEqual(props['evidence']['enum'],['new','correction','ambiguous'])
        self.assertEqual(props['tool']['enum'],['patent_lookup'])
        self.assertEqual(props['field']['enum'],['patent_id'])
        self.assertEqual(a.last_audit['extracted']['candidates'][0]['value_json'],'"US123"')

    def test_invalid_evidence_logged(self):
        c=candidate('alpha','US123',evidence='invalid'); a=self.make([[c]])
        info=a.add(c['quote'],1)
        self.assertEqual(info['audit']['validated_count'],0)
        self.assertIn('invalid',info['audit']['rejected'][0])
        self.assertEqual(a.snapshot()['stored_records'],0)

    def test_malformed_value_json_rejected(self):
        c=candidate('alpha','US123'); c.pop('value'); c['value_json']='not JSON'; a=self.make([[c]])
        self.assertEqual(a.add(c['quote'],1)['audit']['validated_count'],0)
        self.assertEqual(a.snapshot()['stored_records'],0)

    def test_clipped_correction_article_case_regression(self):
        a1=candidate('The Alpha patent','US123456','The Alpha patent has patent ID US123456.')
        b1=candidate('The Beta patent','US789012','The Beta patent has patent ID US789012.')
        a2=candidate('The Alpha patent','US345678','the Alpha patent ID is US345678','correction')
        a=self.make([[a1],[b1],[a2]])
        a.add(a1['quote'],1);a.add(b1['quote'],2)
        before={m['entity_label']:m['entity_id'] for m in a.engine.snapshot(a.ctx)}
        info=a.add('Correction: '+a2['quote']+'.',3)
        self.assertEqual(info['audit']['rejected'],[])
        self.assertEqual(info['audit']['validated_count'],1)
        active={m['entity_id']:m for m in a.engine.snapshot(a.ctx) if m['active'] and not m['unresolved']}
        self.assertEqual(len(active),2)
        self.assertEqual(active[before['Alpha patent']]['value'],'US345678')
        self.assertEqual(active[before['Beta patent']]['value'],'US789012')
        self.assertEqual(active[before['Alpha patent']]['evidence_ref'],
                         f"turn:3:0:{len('Correction: '+a2['quote'])}")

    def test_article_case_identity_stable(self):
        c=candidate('The Alpha patent','US123')
        new=candidate('the Alpha patent','US456','Actually, the Alpha patent has patent ID US456','correction')
        a=self.make([[c],[new]]);a.add(c['quote'],1);a.add(new['quote'],2)
        self.assertEqual(a.snapshot()['active_resolved_records'],1)
        self.assertEqual(a.retrieve('the Alpha patent',3)['patent_lookup']['argument_hints'],{'patent_id':'US456'})

    def test_identifier_case_preserved(self):
        c=candidate('ABC','US123'); d=candidate('abc','US456')
        a=self.make([[c],[d]])
        a.add(c['quote'],1);a.add(d['quote'],2)
        self.assertEqual(a.snapshot()['active_resolved_records'],2)
        self.assertNotEqual(a.entities[('patent_lookup','ABC')],a.entities[('patent_lookup','abc')])

    def test_unrelated_correction_cue_does_not_authorize_update(self):
        c=candidate('The Alpha patent','US123')
        d=candidate('The Alpha patent','US456','the Alpha patent has patent ID US456','correction')
        a=self.make([[c],[d]]);a.add(c['quote'],1)
        info=a.add('Correction: Beta is unrelated. '+d['quote'],2)
        self.assertEqual(info['audit']['validated_count'],1)
        self.assertEqual(a.snapshot()['active_resolved_records'],0)
        self.assertEqual(a.retrieve('The Alpha patent',3)['patent_lookup']['argument_hints'],{})

    def test_case_mismatched_identifier_value_not_grounded(self):
        c=candidate('alpha','US123','alpha has patent ID us123')
        a=self.make([[c]]);self.assertEqual(a.add(c['quote'],1)['audit']['validated_count'],0)

    def test_nonliteral_label_with_supported_value(self):
        c=candidate('canonical descriptive label','US123','the document says US123')
        a=self.make([[c]]);info=a.add(c['quote'],1)
        self.assertEqual(info['audit']['validated_count'],1)
        self.assertEqual(info['audit']['links'][0]['link_method'],'isolated_observation')
        self.assertEqual(info['audit']['links'][0]['admitted'],True)
        self.assertEqual(a.retrieve('Look it up',2)['patent_lookup']['argument_hints'],{'patent_id':'US123'})

    def test_separate_entity_mention_and_value_quote(self):
        c=candidate('canonical descriptive label','US123','ID US123');c['entity_quote']='Alpha record'
        a=self.make([[c]]);info=a.add('Alpha record has ID US123',1)
        self.assertEqual(info['audit']['validated_count'],1)
        self.assertEqual(a.engine.snapshot(a.ctx)[0]['entity_label'],'Alpha record')

    def test_nonliteral_label_does_not_excuse_invented_value(self):
        c=candidate('canonical label','US999','ID US123');a=self.make([[c]])
        self.assertEqual(a.add(c['quote'],1)['audit']['rejected'],['value_not_source_supported'])

    def test_two_explicitly_named_entities_not_merged(self):
        a=self.make([[candidate('alpha','US123')],[candidate('beta','US456')]])
        a.add('alpha has patent ID US123',1);a.add('beta has patent ID US456',2)
        self.assertEqual(a.retrieve('compare alpha and beta',3)['patent_lookup']['argument_hints'],{})

    def test_case_specific_routing_limit_and_payload(self):
        ts=[tool(f'tool_{i}') for i in range(12)]
        c=candidate('alpha','US123',tool_name='tool_0');a=self.make([[c]],ts)
        with self.assertRaises(ValueError):a.set_tools(ts)
        a.set_tools(ts[:10]);a.add(c['quote'],1)
        payload=self.client.requests[0]
        self.assertEqual(len(payload['selected_tools']),10)
        self.assertNotIn('tool_11',json.dumps(payload))
        self.assertNotIn('full_catalog',payload)

    def test_temporary_route_preserves_memory(self):
        ts=[tool(),tool('other_lookup')];c=candidate('alpha','US123');a=self.make([[c],[]],ts)
        a.set_tools(ts[:1]);a.add(c['quote'],1);before=a.snapshot()['stored_records']
        a.set_tools([]);a.add('unrelated',2);self.assertEqual(a.retrieve('alpha',2),{})
        a.set_tools(ts[:1]);self.assertEqual(a.retrieve('alpha',3)['patent_lookup']['argument_hints'],{'patent_id':'US123'})
        self.assertEqual(a.snapshot()['stored_records'],before)

    def test_semantic_key_transfer(self):
        ts=[tool(),tool('other_lookup')];c=candidate('alpha','US123');a=self.make([[c]],ts)
        a.set_tools(ts[:1]);a.add(c['quote'],1);a.set_tools(ts[1:]);result=a.retrieve('alpha',2)
        self.assertEqual(result['other_lookup']['argument_hints'],{'patent_id':'US123'})
        self.assertTrue(any(x['method']=='semantic_match' for x in a.last_audit['gate_audit']['semantic_key_mappings']))

    def test_numeric_normalization(self):
        for n,source in [(5,'five travelers'),(5,'travelers: 5.'),(1200,'1,200.'),(-5,'minus five'),(23,'twenty-three'),(101,'one hundred and one')]:
            with self.subTest(source=source):self.assertTrue(literal_supported(n,source))
        for n,source in [(5,'minus five'),(5,'50'),(5,'5.1'),(123,'ABC123'),(5,'2024-05-01')]:
            with self.subTest(source=source):self.assertFalse(literal_supported(n,source))

    def test_date_normalization_full_date_only(self):
        t=Tool.from_mcp({'name':'calendar','inputSchema':{'type':'object','properties':{'start':{'type':'string','description':'Date in MM/DD/YYYY'}}}})
        f=t.fields[0]
        self.assertTrue(literal_supported('04/15/2024','April 15, 2024',f))
        self.assertTrue(literal_supported('2024-04-15','April 15, 2024',f))
        self.assertFalse(literal_supported('04/15/2024','April 15',f))
        self.assertFalse(literal_supported('04/16/2024','April 15, 2024',f))

    def test_singleton_selection_with_low_similarity(self):
        c=candidate('alpha','US123');a=self.make([[c]])
        a.add(c['quote'],1);a.engine.similarity=lambda x,y:0.51
        a.engine._sim_cache.clear()
        result=a.retrieve('retrieve it',2)['patent_lookup']
        self.assertEqual(result['entity_status'],'resolved')
        self.assertEqual(result['argument_hints'],{'patent_id':'US123'})
        self.assertEqual(a.last_audit['gate_audit']['entity_resolution'][0]['resolution_rule'],'single_compatible_entity')

    def test_structured_control_factory(self):
        import asyncio
        from pathlib import Path
        from .adapters import create
        t=tool();a=asyncio.run(create('Structured-EKV',None,Scripted([]),NS(model='test',embedding_model='test',ig_threshold=.60),[t],Path('unused')))
        self.assertFalse(a.engine.config.enable_IG);self.assertFalse(a.engine.config.enable_FG);self.assertFalse(a.engine.config.enable_OG)

    def test_mapping_different_constraints_and_roles(self):
        from .ek_semantic_keys import SemanticKeys
        def t(n,field,schema):return Tool.from_mcp({'name':n,'inputSchema':{'type':'object','properties':{field:schema}}})
        ts=[t('a','departure_date',{'type':'string'}),t('b','return_date',{'type':'string'}),t('c','departure_date',{'type':'integer'}),t('d','departure_date',{'type':'string','pattern':'^[0-9]+$'})]
        mapped=SemanticKeys(ts,lambda x,y:1.).select([x.name for x in ts])
        self.assertEqual(len({x.fields[0].key for x in mapped}),4)

    def test_mapping_generic_identifier_not_shared(self):
        from .ek_semantic_keys import SemanticKeys
        def t(n,desc):return Tool.from_mcp({'name':n,'inputSchema':{'type':'object','properties':{'id':{'type':'string','description':desc}}}})
        ts=[t('a','customer identifier'),t('b','order identifier')]
        mapped=SemanticKeys(ts,lambda x,y:1.).select(['a','b'])
        self.assertNotEqual(mapped[0].fields[0].key,mapped[1].fields[0].key)

    def test_mapping_ambiguous_match_abstains(self):
        from .ek_semantic_keys import SemanticKeys
        ts=[tool('a'),tool('b'),tool('c')]
        # a and b become separate anchors because their semantic similarity is low.
        sk=SemanticKeys(ts,lambda x,y:.5);sk.select(['a','b']);sk.sim=lambda x,y:1.
        result=sk.select(['c'])[0]
        self.assertEqual(sk.audit[-1]['method'],'isolated')
        self.assertNotIn(result.fields[0].key,{sk.mapped[n].fields[0].key for n in ('a','b')})

    def test_split_excludes_prior_wkey_and_duplicate_history(self):
        from .ek_split import select_cases
        cases=[{'case_id':k,'events':[{'kind':'message','text':m}]} for k,m in [('qa_001','x'),('qa_017','y'),('qa_018','z'),('qa_100','x')]]
        selected,info=select_cases(cases,'heldout')
        self.assertEqual([c['case_id'] for c in selected],['qa_018'])
        self.assertEqual(info['identical_history_exclusions'],['qa_100'])


    def test_registered_factory(self):
        import asyncio
        from .adapters import ARMS, create
        from pathlib import Path
        t=tool(); c=candidate('alpha','US123'); client=Scripted([[c]])
        args=NS(model='test',embedding_model='test',ig_threshold=.60,top_k=10)
        a=asyncio.run(create('TriGate-EK',None,client,args,[t],Path('unused')))
        self.assertIsInstance(a,EKAdapter)
        self.assertIn('TriGate-EK',ARMS)
        self.assertNotIn('TriGate-W-Key',ARMS)
        a.set_tools([t]);a.add(c['quote'],1)
        self.assertIsInstance(a.last_audit,dict)
        self.assertIn('extracted',a.last_audit)
        a.retrieve('alpha',2)
        self.assertIsInstance(a.last_audit,dict)
        self.assertIn('retrieved_context',a.last_audit)

if __name__=='__main__':unittest.main()
