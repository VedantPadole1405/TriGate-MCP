"""Deterministic offline contract tests: real archived engine, scripted LLM/embeddings.
These are synthetic checks, not Mem2ActBench accuracy measurements.
"""
from __future__ import annotations
import asyncio
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS, ModuleType
from unittest import TestCase
from unittest.mock import patch

from core.models import Tool
from trigate_ek.engine import canonical
from .ek_hybrid_v42 import (HybridV42Adapter, normalize_supported, exact_span,
    offline_stage_coverage, history_literal_coverage, merge_query_routes)


def tool(name='lookup',fields=None):
    fields=fields or {'word':{'type':'string'},'language':{'type':'string'}}
    return Tool.from_mcp({'name':name,'description':'Look up '+name,'inputSchema':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}})


def normalize(name,schema,value,quote):
    t=tool('example',{name:schema});return normalize_supported(t,t.fields[0],value,quote,quote)


def candidate(tool_name,field,value,quote,anchor,entity='',sid=1,confidence=1.):
    return dict(tool=tool_name,field=field,value=value,quote=quote,task_anchor=anchor,entity_anchor=entity,source_id=sid,confidence=confidence)


class Scripted:
    def __init__(self,responses):
        self.responses=list(responses);self.prompts=[];self.system_prompts=[];self.embeddings=NS(create=self.embed);self.chat=NS(completions=NS(create=self.chat_create))
    def embed(self,model,input):
        data=[]
        for i,s in enumerate(input):
            v=[.01]*64
            for word in re.findall(r'\w+',s.casefold()):v[int(sha256(word.encode()).hexdigest()[:8],16)%64]+=1.
            data.append(NS(embedding=v,index=i))
        return NS(data=data,usage=NS(total_tokens=len(input)*3))
    def chat_create(self,**kw):
        self.system_prompts.append(kw['messages'][0]['content'])
        self.prompts.append(json.loads(kw['messages'][1]['content']))
        rows=self.responses.pop(0)
        return NS(choices=[NS(message=NS(content=json.dumps({'candidates':rows}),refusal=None),finish_reason='stop')],usage=NS(prompt_tokens=100,completion_tokens=20))


def config(**kw):
    args=dict(model='test',embedding_model='test',ig_threshold=.6,ek_policy='permissive',hybrid_mode='lazy',audit=True,route_k=20,top_k=10)
    args.update(kw);return NS(**args)


class NormalizationTest(TestCase):
    def test_iso_language(self):self.assertEqual(normalize('language',{'type':'string'},'fr','French'),'derived:iso639')
    def test_iso_language_code_field(self):self.assertEqual(normalize('languageCode',{'type':'string'},'fr','French'),'derived:iso639')
    def test_wrong_language(self):self.assertIsNone(normalize('language',{'type':'string'},'de','French'))
    def test_sort(self):self.assertEqual(normalize('orderBy',{'type':'string','enum':['asc','desc']},'desc','descending order'),'derived:sort_direction')
    def test_wrong_sort(self):self.assertIsNone(normalize('orderBy',{'type':'string','enum':['asc','desc']},'asc','descending order'))
    def test_list(self):self.assertEqual(normalize('symbols',{'type':'string'},'TSLA,AAPL,AMZN','Tesla (TSLA), Apple (AAPL), and Amazon (AMZN)'),'derived:joined_list')
    def test_wrong_list_order(self):self.assertIsNone(normalize('symbols',{'type':'string'},'AAPL,TSLA,AMZN','Tesla (TSLA), Apple (AAPL), and Amazon (AMZN)'))
    def test_array(self):self.assertEqual(normalize('symbols',{'type':'array','items':{'type':'string'}},['TSLA','AAPL'],'TSLA and AAPL'),'derived:explicit_list')
    def test_number(self):self.assertEqual(normalize('count',{'type':'integer'},2,'top 2'),'derived:numeric_or_duration')
    def test_word_number(self):self.assertEqual(normalize('count',{'type':'integer'},10,'ten'),'derived:numeric_or_duration')
    def test_identifier_exact(self):self.assertEqual(normalize('record_id',{'type':'string'},'ABC-10','ABC-10'),'literal')
    def test_identifier_partial(self):self.assertIsNone(normalize('record_id',{'type':'string'},'ABC-10','ABC-100'))
    def test_identifier_case(self):self.assertIsNone(normalize('record_id',{'type':'string'},'abc-10','ABC-10'))
    def test_identifier_sentence_final_period(self):self.assertEqual(normalize('playlist_id',{'type':'string'},'PL123','The playlist ID is PL123.'),'literal')
    def test_week_to_days(self):self.assertEqual(normalize('days',{'type':'integer'},7,'for the upcoming week'),'derived:fixed_duration')
    def test_two_weeks_is_not_seven(self):self.assertIsNone(normalize('days',{'type':'integer'},7,'two weeks'))
    def test_name_expansion(self):self.assertIsNone(normalize('race_name',{'type':'string'},'Monaco Grand Prix','Monaco'))
    def test_schema_type(self):self.assertIsNone(normalize('count',{'type':'integer'},'2','2'))
    def test_nonunique_quote(self):self.assertIsNone(exact_span('ABC ABC','ABC'))
    def test_wrong_role(self):self.assertIsNone(normalize('customer_id',{'type':'string'},'fr','French'))


class AdapterTest(TestCase):
    def make(self,rows,tools=None,**kw):
        tools=tools or [tool()];c=Scripted(rows);a=HybridV42Adapter(None,c,config(**kw),tools,'case',full_catalog=tools);return a,c
    def test_early_binding_and_grouping(self):
        msg='Define amour in French.';t=tool();noise=tool('unrelated',{'city':{'type':'string'}})
        a,c=self.make([[candidate(t.name,'word','amour','amour',msg),candidate(t.name,'language','fr','French',msg)]],[t,noise])
        a.set_tools([noise]);a.add(msg,1.);self.assertEqual(c.prompts,[])
        a.set_tools([t]);ctx=a.retrieve('Define it in that language',2.)
        self.assertEqual(ctx[t.name]['argument_hints'],{'word':'amour','language':'fr'})
        self.assertEqual(len(c.prompts),1);self.assertEqual(len(ctx[t.name]['candidate_bundles']),1)
        self.assertEqual(a.last_query_usage['internal_input_tokens'],100)
        self.assertEqual(offline_stage_coverage(a.last_audit,t.name,{'word':'amour','language':'fr'})['reader_pool_same_bundle'],1)
    def test_open_facts_and_usage(self):
        msg='Define amour in French.';rows=[dict(source_id=1,label='language',value='French',quote='French',task_anchor=msg,entity_anchor='')]
        a,c=self.make([rows,[candidate('lookup','language','fr','French',msg)]],hybrid_mode='batch')
        a.add(msg,1);a.retrieve('Which language?',2)
        self.assertNotIn('shortlisted_tools',c.prompts[0]);self.assertEqual(c.prompts[1]['open_facts'][0]['label'],'language');self.assertEqual(a.last_query_usage['internal_model_calls'],2)
        self.assertEqual(a.snapshot()['stored_records'],2)
    def test_batch_calls(self):
        a,c=self.make([[],[],[]],hybrid_mode='batch',hybrid_batch_size=2)
        self.assertEqual(a.add('first',1)['internal_model_calls'],0);self.assertEqual(a.add('second',2)['internal_model_calls'],1)
        a.add('third',3);a.retrieve('question',4);self.assertEqual(len(c.prompts),3)
    def test_distinct_direction_fields(self):
        t=tool('convert',{'fromCurrency':{'type':'string'},'toCurrency':{'type':'string'}});msg='Convert USD to EUR.'
        a,c=self.make([[candidate(t.name,'fromCurrency','USD','USD',msg),candidate(t.name,'toCurrency','EUR','EUR',msg)]],[t]);a.add(msg,1)
        self.assertEqual(a.retrieve('Convert now',2)[t.name]['argument_hints'],{'fromCurrency':'USD','toCurrency':'EUR'})
    def test_separate_entities_and_no_mixing(self):
        t=tool('record',{'record_id':{'type':'string'},'count':{'type':'integer'}});msg='Record A1 has count 2; record B2 has count 3.'
        rows=[candidate(t.name,'record_id','A1','A1','Record A1 has count 2','A1'),candidate(t.name,'count',2,'count 2','Record A1 has count 2','A1'),candidate(t.name,'record_id','B2','B2','record B2 has count 3.','B2'),candidate(t.name,'count',3,'count 3','record B2 has count 3.','B2')]
        a,c=self.make([rows],[t]);a.add(msg,1);ctx=a.retrieve('Look up record',2)
        self.assertEqual(len(ctx[t.name]['candidate_bundles']),2)
        bad={'action':'call','tool':t.name,'arguments':{'record_id':'A1','count':3},'missing_fields':[]}
        self.assertEqual(a.validate_prediction(bad,'Look up record')['action'],'clarify')
        wrong_entity={'action':'call','tool':t.name,'arguments':{'record_id':'B2','count':3},'missing_fields':[]}
        self.assertEqual(a.validate_prediction(wrong_entity,'Look up record A1')['action'],'clarify')
    def test_query_and_schema_default(self):
        t=tool('lookup',{'word':{'type':'string'},'limit':{'type':'integer','default':5}})
        a,c=self.make([[]],[t]);a.add('irrelevant',1);a.retrieve('Find apple',2)
        pred={'action':'call','tool':'lookup','arguments':{'word':'apple','limit':5},'missing_fields':[]};self.assertEqual(a.validate_prediction(pred,'Find apple')['action'],'call')
    def test_hallucinated_quote_rejected(self):
        a,c=self.make([[candidate('lookup','word','apple','invented','Define apple')]]);a.add('Define apple',1)
        self.assertEqual(a.retrieve('Define it',2),{});self.assertEqual(a.last_audit['hybrid_rejections']['invalid_source_span'],1)
    def test_wrong_tool_not_admitted(self):
        a,c=self.make([[candidate('bad','word','apple','apple','Define apple')]]);a.add('Define apple',1)
        self.assertEqual(a.retrieve('Define it',2),{});self.assertEqual(a.last_audit['hybrid_rejections']['invalid_tool_field_source'],1)
    def test_future_source_rejected(self):
        a,c=self.make([[]]);a.add('history',5)
        with self.assertRaises(ValueError):a.retrieve('query',4)
    def test_og_threshold_not_bypassed(self):
        msg='Define amour';rows=[candidate('lookup','word','amour','amour',msg)]
        a,c=self.make([rows]);a.config=replace(a.config,theta_O=1.);a.add(msg,1);self.assertEqual(a.retrieve('Define it',2),{})
        self.assertTrue(any(d['gate']=='OG' and d['action']=='Reject' for d in a.last_audit['gate_audit']['decisions']))
        self.assertTrue(a.last_audit['hybrid_stages']['reconciled_pool']);self.assertNotIn('og_pool',a.last_audit['hybrid_stages'])
    def test_zero_og_and_control(self):
        a,c=self.make([[]],hybrid_og_zero=True);self.assertEqual(a.config.theta_O,0.);self.assertTrue(a.config.enable_OG)
        b,c=self.make([[]],ek_structured_control=True);self.assertFalse(b.config.enable_IG);self.assertFalse(b.config.enable_FG);self.assertFalse(b.config.enable_OG)
    def test_actual_entity_similarity(self):
        msg='Define amour';a,c=self.make([[candidate('lookup','word','amour','amour',msg)]]);a.add(msg,1);a.retrieve('unrelated query',2)
        d=next(d for d in a.last_audit['gate_audit']['decisions'] if d['gate']=='OG');self.assertLess(d['features']['R_E'],1.)
    def test_source_budget(self):
        a,c=self.make([[]],hybrid_source_cap=2,hybrid_source_k=2,hybrid_source_chars=100)
        for i in range(5):a.add('message '+str(i),i+1)
        a.retrieve('message',6);self.assertLessEqual(len(c.prompts[0]['user_messages']),2)
    def test_offline_gold_excluded(self):
        a,c=self.make([[]]);a.add('history',1);a.retrieve('query',2);offline_stage_coverage(a.last_audit,'lookup',{'word':'SECRET_GOLD'})
        self.assertNotIn('SECRET_GOLD',json.dumps(c.prompts))
    def test_explicit_correction(self):
        t=tool('record',{'count':{'type':'integer'}});m1='Record A1 has count 2';m2='Correction: Record A1 has count 3'
        a,c=self.make([[candidate('record','count',2,'count 2',m1,'A1',1),candidate('record','count',3,'count 3',m2,'A1',2)]],[t]);a.add(m1,1);a.add(m2,2)
        self.assertEqual(a.retrieve('Record A1',3)['record']['argument_hints'],{'count':3})
        self.assertTrue(any(d['gate']=='FG' and d['action']=='Replace' for d in a.last_audit['gate_audit']['decisions']))
    def test_duration_recovery_with_source_span(self):
        t=tool('reserve',{'days':{'type':'integer'}});msg='Reserve for two weeks.'
        a,c=self.make([[candidate('reserve','days',14,'two weeks',msg)]],[t]);a.add(msg,1)
        self.assertEqual(a.retrieve('Reserve now',2)['reserve']['argument_hints'],{'days':14})
        self.assertIn('for two weeks',a.last_audit['hybrid_stages']['normalized_pool'][0]['quote'])
    def test_multi_value_one_message_alternatives(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Status of MRT wagons with IDs W123 and W456.'
        rows=[candidate('wagon','wagon_no','W123','W123',msg,'MRT wagons'),candidate('wagon','wagon_no','W456','W456',msg,'MRT wagons')]
        a,c=self.make([rows],[t]);a.add(msg,1);ctx=a.retrieve('Get the second wagon',2)
        self.assertEqual(sorted(x['argument_hints']['wagon_no'] for x in ctx['wagon']['candidate_bundles']),['W123','W456'])
        self.assertFalse(any(d['gate']=='FG' and d['action']=='Quarantine' for d in a.last_audit['gate_audit']['decisions']))
        ok={'action':'call','tool':'wagon','arguments':{'wagon_no':'W456'},'missing_fields':[]}
        self.assertEqual(a.validate_prediction(ok,'Get the second wagon')['action'],'call')
    def test_binder_prompt_has_no_null_template(self):
        t=tool('lookup');msg='Define amour in French';a,c=self.make([[]],[t]);a.add(msg,1);a.retrieve('Define it',2)
        self.assertNotIn('"value":null',c.system_prompts[0]);self.assertIn('Never emit null',c.system_prompts[0])
    def test_history_literal_is_separate(self):
        self.assertEqual(history_literal_coverage(['French and apple'],{'language':'fr','word':'apple'})['history_literal_field_recall'],.5)


class RoutingTest(TestCase):
    def test_shared_history_merge(self):
        trace=[{'shortlist':['a','d'],'candidates':['a','d']},{'shortlist':['b','c'],'candidates':['b','c','a','d']}]
        registry=[{'name':n,'description':n,'inputSchema':{'type':'object'}} for n in 'abcd']
        r=merge_query_routes(trace,['message','query'],registry,2,1)
        self.assertEqual(r[1]['shortlist'],['b','a']);self.assertEqual(trace[1]['shortlist'],['b','c'])
    def test_signature_duplicates_not_collapsed(self):
        trace=[{'shortlist':['a','b'],'candidates':['a','b']}];registry=[{'name':n,'description':'same','inputSchema':{'type':'object'}} for n in 'ab']
        r=merge_query_routes(trace,['query'],registry,2,0);self.assertEqual(r[0]['shortlist'],['a','b']);self.assertEqual(r[0]['identical_schema_signature_groups'],[['a','b']])


class RunnerTest(TestCase):
    def test_mocked_runner_real_engine_accounting(self):
        def stub(name,**kw):m=ModuleType(name);m.__dict__.update(kw);return m
        def reader(client,model,tools,query,context):return {'action':'call','tool':'lookup','arguments':context['lookup']['argument_hints'],'missing_fields':[]},{'input_tokens':20,'output_tokens':5},None
        deps={'trigate':stub('trigate',Tool=Tool),
            'evaluation.phase2.datasets':stub('evaluation.phase2.datasets',load_mem2act=None,load_trigate=None,dump=canonical,validate_case=None,sha=None),
            'evaluation.phase2.provider':stub('evaluation.phase2.provider',REGISTRY=[]),
            'evaluation.phase2.orchestrator':stub('evaluation.phase2.orchestrator',Router=None,build_trace=None,read=reader,PROTOCOL='mock'),
            'evaluation.phase2.tool_index':stub('evaluation.phase2.tool_index',ToolIndex=None,json_text=canonical)}
        spec=importlib.util.spec_from_file_location('evaluation.phase2._hybrid_runner_contract',Path(__file__).with_name('run_hybrid_v42.py'));runner=importlib.util.module_from_spec(spec)
        t=tool();registry=[{'name':t.name,'description':t.description,'inputSchema':t.input_schema}];msg='Define amour in French.'
        case={'dataset':'Mem2ActBench','case_id':'synthetic_hybrid','registry':registry,'events':[{'kind':'message','text':msg},{'kind':'query','text':'Define it','target_tool':'lookup','gold':{'word':'amour','language':'fr'},'expected_action':'call'}]}
        route={'shortlist':['lookup'],'candidates':['lookup'],'routing_ms':2.,'router_input_tokens':3,'router_output_tokens':1,'router_embedding_calls':1,'router_embedding_tokens':2,'router_llm_calls':1,'routing_fallback':False}
        rows=[candidate('lookup','word','amour','amour',msg),candidate('lookup','language','fr','French',msg)]
        with TemporaryDirectory() as tmp,patch.dict(sys.modules,deps):
            spec.loader.exec_module(runner);run=Path(tmp)
            for arm in runner.HYBRID_ARMS:asyncio.run(runner.run_case(case,arm,0,run,None,Scripted([rows]),config(),[route,route]))
            runner.summarize(run);q=[json.loads(x) for x in (run/'queries.jsonl').read_text().splitlines()]
            self.assertEqual([r['parameter_exact_match'] for r in q],[1,1]);self.assertEqual([r['known_total_input_tokens'] for r in q],[126,126]);self.assertEqual([r['reader_pool_same_bundle'] for r in q],[1,1]);self.assertTrue((run/'summary.csv').is_file())


class V42RepairTest(TestCase):
    """Edge cases for the targeted repairs, with the actual archived engine."""
    def make(self, rows, t, **kw):
        c=Scripted([rows]); a=HybridV42Adapter(None,c,config(**kw),[t]); return a,c

    @staticmethod
    def pred(t, **args):
        return {'action':'call','tool':t.name,'arguments':args,'missing_fields':[]}

    @staticmethod
    def wagon_rows(t, msg, sid=1, anchor='MRT wagons'):
        return [candidate(t.name,'wagon_no',v,v,msg,anchor,sid) for v in re.findall(r'\bW\d+\b',msg)]

    def test_stable_identity_reversed_list_order_both_arms(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}})
        m1='Inspect MRT wagons W123 and W456.';m2='Inspect MRT wagons W456 and W123.'
        for control in (False,True):
            with self.subTest(control=control):
                rows=self.wagon_rows(t,m1)+self.wagon_rows(t,m2,2)
                a,c=self.make(rows,t,ek_structured_control=control)
                a.add(m1,1);a.add(m2,2);ctx=a.retrieve('Inspect W456',3)
                bs=ctx[t.name]['candidate_bundles'];self.assertEqual(len(bs),2)
                self.assertEqual(bs[0]['argument_hints']['wagon_no'],'W456')
                self.assertEqual({b['entity'] for b in bs},{'W123','W456'})
                self.assertFalse(any(d['gate']=='FG' and d['action']=='Quarantine' for d in a.last_audit['gate_audit']['decisions']))
                pool=a.last_audit['hybrid_stages']['entity_pool']
                for v in ('W123','W456'):
                    self.assertEqual(len({r['entity_id'] for r in pool if r['value']==v}),1)

    def test_reversed_model_candidate_order_stable(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Inspect MRT wagons W123 and W456.'
        result=[]
        for reverse in (False,True):
            rows=self.wagon_rows(t,msg)
            if reverse:rows.reverse()
            a,c=self.make(rows,t);a.add(msg,1);a.retrieve('Inspect wagon',2)
            result.append({r['value']:r['entity_id'] for r in a.last_audit['hybrid_stages']['entity_pool']})
        self.assertEqual(result[0],result[1])

    def test_later_single_identifier_links_to_list_member(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});m1='Inspect MRT wagons W123 and W456.';m2='Inspect wagon W456.'
        rows=self.wagon_rows(t,m1)+[candidate(t.name,'wagon_no','W456','W456',m2,'W456',2)]
        a,c=self.make(rows,t);a.add(m1,1);a.add(m2,2);a.retrieve('Inspect W456',3)
        self.assertEqual(len({r['entity_id'] for r in a.last_audit['hybrid_stages']['entity_pool'] if r['value']=='W456'}),1)

    def test_later_explicit_attribute_correction_targets_only_member(self):
        t=tool('wagon',{'wagon_no':{'type':'string'},'count':{'type':'integer'}})
        m1='Inspect MRT wagons W123 and W456.';m2='W123 has count 2.';m3='W456 has count 4.';m4='Correction: W456 has count 7.'
        rows=self.wagon_rows(t,m1)+[candidate(t.name,'count',2,'count 2',m2,'W123',2),candidate(t.name,'count',4,'count 4',m3,'W456',3),candidate(t.name,'count',7,'count 7',m4,'W456',4)]
        a,c=self.make(rows,t)
        for i,m in enumerate((m1,m2,m3,m4),1):a.add(m,i)
        ctx=a.retrieve('Inspect W456',5);b={z['entity']:z['argument_hints'] for z in ctx[t.name]['candidate_bundles']}
        self.assertEqual(b,{'W123':{'wagon_no':'W123','count':2},'W456':{'wagon_no':'W456','count':7}})
        self.assertTrue(any(d['gate']=='FG' and d['action']=='Replace' for d in a.last_audit['gate_audit']['decisions']))
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W123',count=2),'Inspect W456')['action'],'clarify')
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W456',count=7),'Inspect W456')['action'],'call')
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W456',count=4),'Inspect W456')['action'],'clarify')

    def test_same_source_explicit_sibling_links_without_copying(self):
        t=tool('wagon',{'wagon_no':{'type':'string'},'count':{'type':'integer'}})
        msg='Inspect MRT wagons W123 and W456; W456 has count 3.';clause='Inspect MRT wagons W123 and W456'
        rows=[candidate(t.name,'count',3,'count 3','W456 has count 3.','W456'),candidate(t.name,'wagon_no','W123','W123',clause,'MRT wagons'),candidate(t.name,'wagon_no','W456','W456',clause,'MRT wagons')]
        # The model's quote "W456" is repeated in the complete source; use a
        # unique containing quote for that proposal, as required by the binder.
        rows[2]['quote']='and W456'
        a,c=self.make(rows,t);a.add(msg,1);ctx=a.retrieve('Inspect W456',2)
        bundles={b['entity']:b['argument_hints'] for b in ctx[t.name]['candidate_bundles']}
        self.assertEqual(bundles['W456'],{'wagon_no':'W456','count':3})
        self.assertEqual(bundles['W123'],{'wagon_no':'W123'})

    def test_unproven_sibling_not_duplicated(self):
        t=tool('wagon',{'wagon_no':{'type':'string'},'count':{'type':'integer'}});msg='Inspect MRT wagons W123 and W456, count 3.'
        rows=self.wagon_rows(t,msg)+[candidate(t.name,'count',3,'count 3',msg,'MRT wagons')]
        a,c=self.make(rows,t);a.add(msg,1);ctx=a.retrieve('Inspect W456',2)
        self.assertEqual(a.last_audit['hybrid_rejections']['unproven_shared_attribute'],1)
        self.assertTrue(all('count' not in b['argument_hints'] for b in ctx[t.name]['candidate_bundles']))
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W456',count=3),'Inspect W456')['action'],'clarify')

    def test_multiple_fields_not_zipped_even_in_control(self):
        t=tool('transport',{'from_id':{'type':'string'},'to_id':{'type':'string'}});msg='Origins A1 and A2, destinations B1 and B2.'
        rows=[candidate(t.name,'from_id',v,v,msg) for v in ('A1','A2')]+[candidate(t.name,'to_id',v,v,msg) for v in ('B1','B2')]
        for control in (False,True):
            a,c=self.make(rows,t,ek_structured_control=control);a.add(msg,1)
            self.assertEqual(a.retrieve('Transport now',2),{})
            self.assertEqual(a.last_audit['hybrid_rejections']['unresolved_multi_field_pairing'],4)

    def test_distinct_explicit_pair_clauses_remain_valid(self):
        t=tool('transport',{'from_id':{'type':'string'},'to_id':{'type':'string'}});msg='Route Alpha from A1 to B1; Route Beta from A2 to B2.'
        rows=[candidate(t.name,f,v,v,clause,e) for e,clause,pair in [('Alpha','Route Alpha from A1 to B1',('A1','B1')),('Beta','Route Beta from A2 to B2.',('A2','B2'))] for f,v in zip(('from_id','to_id'),pair)]
        a,c=self.make(rows,t);a.add(msg,1);ctx=a.retrieve('Route Alpha',2)
        self.assertEqual(len(ctx[t.name]['candidate_bundles']),2)
        self.assertEqual(a.validate_prediction(self.pred(t,from_id='A1',to_id='B2'),'Route Alpha')['action'],'clarify')
        self.assertEqual(a.validate_prediction(self.pred(t,from_id='A1',to_id='B1'),'Route Alpha')['action'],'call')

    def test_guard_rejects_wrong_explicit_id(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Inspect MRT wagons W123 and W456.'
        a,c=self.make(self.wagon_rows(t,msg),t);a.add(msg,1);a.retrieve('Inspect W456.',2)
        r=a.validate_prediction(self.pred(t,wagon_no='W123'),'Inspect W456.')
        self.assertEqual(r['hybrid_guard_reason'],'explicit_entity_mismatch')
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W456'),'Inspect W456.')['action'],'call')

    def test_guard_checks_known_entities_before_bundle_limit(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Inspect MRT wagons W123 and W456.'
        a,c=self.make(self.wagon_rows(t,msg),t,hybrid_max_bundles=1);a.add(msg,1);ctx=a.retrieve('Inspect W456',2)
        self.assertEqual(ctx[t.name]['candidate_bundles'][0]['entity'],'W456')
        # Emulate selected entity becoming unavailable before guard. Guard must
        # not fall through to another known object's previously retrieved data.
        a.last_bundles[t.name]=[]
        r=a.validate_prediction(self.pred(t,wagon_no='W123'),'Inspect W456')
        self.assertEqual(r['hybrid_guard_reason'],'explicit_entity_not_eligible')

    def test_guard_multiple_explicit_single_object_ids_clarifies(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Inspect MRT wagons W123 and W456.'
        a,c=self.make(self.wagon_rows(t,msg),t);a.add(msg,1);a.retrieve('Inspect W123 and W456',2)
        self.assertEqual(a.validate_prediction(self.pred(t,wagon_no='W123'),'Inspect W123 and W456')['hybrid_guard_reason'],'ambiguous_explicit_entity')

    def test_crossed_literal_entity_anchor_rejected(self):
        t=tool('wagon',{'wagon_no':{'type':'string'}});msg='Inspect W123 and W456.'
        a,c=self.make([candidate(t.name,'wagon_no','W456','W456',msg,'W123')],t);a.add(msg,1)
        self.assertEqual(a.retrieve('Inspect W123',2),{})
        self.assertEqual(a.last_audit['hybrid_rejections']['conflicting_explicit_identity'],1)

    def test_named_task_mutable_id_retains_fg_identity(self):
        t=tool('project',{'reference_id':{'type':'string'}})
        m1='Project Alpha has reference ID AB123.';m2='Correction: Project Alpha has reference ID CD456.'
        rows=[candidate(t.name,'reference_id','AB123','AB123',m1,'Project Alpha'),candidate(t.name,'reference_id','CD456','CD456',m2,'Project Alpha',2)]
        a,c=self.make(rows,t);a.add(m1,1);a.add(m2,2)
        self.assertEqual(a.retrieve('Project Alpha',3)[t.name]['argument_hints'],{'reference_id':'CD456'})
        self.assertTrue(any(d['gate']=='FG' and d['action']=='Replace' for d in a.last_audit['gate_audit']['decisions']))

    def test_weather_clipped_upcoming_week_recovered(self):
        t=tool('weather',{'location':{'type':'string'},'days':{'type':'integer'}});msg='Could you check the weather forecast for New York for the upcoming week?'
        rows=[candidate(t.name,'location','New York','New York',msg),candidate(t.name,'days',7,'upcoming week',msg)]
        a,c=self.make(rows,t);a.add(msg,1);ctx=a.retrieve('What will the forecast be?',2)
        self.assertEqual(ctx[t.name]['argument_hints'],{'location':'New York','days':7})
        self.assertEqual(a.validate_prediction(self.pred(t,location='New York',days=7),'What will the forecast be?')['action'],'call')
        row=next(r for r in a.last_audit['hybrid_stages']['normalized_pool'] if r['field']=='days')
        self.assertEqual(row['quote'],'for the upcoming week')

    def test_temporal_negation_dates_and_ranges_rejected(self):
        t=tool('weather',{'days':{'type':'integer'}});f=t.fields[0]
        for text,q in [('Not next week.','next week'),('A week ago.','A week'),('Starting next week.','next week'),('Not for the upcoming week.','upcoming week'),('Starting in 7 days.','7'),('For 7 days or 14 days.','7 days'),('About a week.','a week'),('For the upcoming week or two weeks.','upcoming week'),('7 days ago.','7 days')]:
            with self.subTest(text=text):self.assertIsNone(normalize_supported(t,f,7,q,text))
        self.assertIsNone(normalize('days',{'type':'integer'},7,'next week'))
        self.assertIsNone(normalize('start_day',{'type':'integer'},7,'for the upcoming week'))

    def test_standalone_explicit_numeric_duration(self):
        self.assertEqual(normalize('days',{'type':'integer'},7,'7 days'),'derived:fixed_duration')
        self.assertEqual(normalize('days',{'type':'integer'},14,'two weeks'),'derived:fixed_duration')

    def test_ambiguous_duration_is_rejection_not_case_crash(self):
        t=tool('reserve',{'days':{'type':'integer'}});msg='Book for two weeks. Reserve again for two weeks.'
        a,c=self.make([candidate(t.name,'days',14,'two weeks',msg)],t);a.add(msg,1)
        self.assertEqual(a.retrieve('Reserve now',2),{})
        self.assertEqual(a.last_audit['hybrid_rejections']['invalid_source_span'],1)

    def test_null_schema_rejection_logs_full_candidate(self):
        t=tool('weather',{'location':{'type':'string'}});msg='Weather in New York.'
        row=candidate(t.name,'location',None,'New York',msg)
        a,c=self.make([row],t);a.add(msg,1);self.assertEqual(a.retrieve('Forecast?',2),{})
        self.assertEqual(a.last_audit['hybrid_rejections']['schema_invalid'],1)
        self.assertEqual(a.last_audit['hybrid_rejected_proposals'][0]['proposal'],row)

    def test_playlist_punctuation_regression_through_real_engine(self):
        t=tool('playlist',{'playlist_id':{'type':'string'}});value='PLAbc123XYZ';msg='The playlist ID is '+value+'.'
        a,c=self.make([candidate(t.name,'playlist_id',value,msg,msg)],t);a.add(msg,1)
        self.assertEqual(a.retrieve('Get playlist',2)[t.name]['argument_hints'],{'playlist_id':value})
        self.assertEqual(a.validate_prediction(self.pred(t,playlist_id=value),'Get playlist')['action'],'call')
        for continuation in (value+'-9',value+'.4',value+'..4',value+'X'):
            self.assertIsNone(normalize('playlist_id',{'type':'string'},value,continuation))

    def test_stage_entity_coverage_detects_no_unsafe_pair(self):
        t=tool('transport',{'from_id':{'type':'string'},'to_id':{'type':'string'}});msg='Origins A1 and A2, destinations B1 and B2.'
        rows=[candidate(t.name,'from_id',v,v,msg) for v in ('A1','A2')]+[candidate(t.name,'to_id',v,v,msg) for v in ('B1','B2')]
        a,c=self.make(rows,t);a.add(msg,1);a.retrieve('Transport',2)
        stats=offline_stage_coverage(a.last_audit,t.name,{'from_id':'A1','to_id':'B1'})
        self.assertEqual(stats['normalized_pool_all_values'],1)
        self.assertEqual(stats['entity_pool_all_values'],0)
        self.assertEqual(stats['entity_pool_same_bundle'],0)
