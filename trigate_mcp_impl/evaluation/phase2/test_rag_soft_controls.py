"""Deterministic encoder fixtures + actual recovered gates. No live accuracy claims."""
import asyncio,json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from core.models import Scope,Memory
from .test_slm_backend import FixtureEncoders,flight,calendar
from .slm_rag_control import RagControlBackend, ZERO, CONTEXT_CHARS, CHUNK_CHARS, DENSE_WEIGHT
from .slm_rag_soft import RagSoftBackend, ARMS, attribution_support, lexical_slot
from .slm_adapter import SLMAdapter
from .run_rag_soft_controls import reference_check, encoder_reference, validate_encoder_metadata, pin_encoder_reference, BGE_MODEL,NLI_MODEL,sha
from .run_slm_phase2 import ROUTE_FIELDS
from .compare_rag_soft_controls import common_table, verify_manifests

class Weak(FixtureEncoders):
    def nli(self,text):return {'self':.1,'other':.85,'hyp':.8,'update':.01,'negated':.01}

class BackendTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.bs=[];self.t=1000
    def tearDown(self):
        for b in self.bs:b.close()
        self.tmp.cleanup()
    def make(self,arm,k=10,models=None):
        b=RagSoftBackend(full_catalog=(flight(),calendar()),path=Path(self.tmp.name)/str(len(self.bs)),top_k=k,ig_threshold=.60,arm=arm,models=models or FixtureEncoders());self.bs.append(b);b.set_tools([flight()]);return b
    def add(self,b,msg):self.t+=1;self.assertEqual(b.add(msg,self.t),ZERO)
    def read(self,b,q='Book my flight'):
        self.t+=1;r,u=b.retrieve(q,self.t);self.assertEqual(u,ZERO);return r
    def test_low_nli_no_rejection(self):
        for arm in (ARMS[2],ARMS[3]):
            b=self.make(arm,models=Weak());self.add(b,'Need an evening flight from Paris.');self.assertEqual(self.read(b),['Need an evening flight from Paris.']);self.assertEqual(b.snapshot()['source_records'],1)
    def test_third_party_stored_not_slot(self):
        b=self.make(ARMS[3]);self.add(b,'My travelers is 5.');self.add(b,'My friend wants 9 travelers.');self.assertEqual(b.snapshot()['slot_records'],1);self.assertEqual(len(self.read(b)),2)
    def test_soft_rank_changes_top_k_not_storage(self):
        b=self.make(ARMS[2],k=1);self.add(b,'My travelers is 5.');self.add(b,'My friend travelers is 9.');self.assertEqual(self.read(b,'travelers'),['My travelers is 5.']);self.assertEqual(b.snapshot()['active_records'],2)
        self.assertEqual(b.last_audit['retrieval_budget']['unselected_active_chunks'],1)
    def test_soft_rank_no_effect_when_all_fit(self):
        b=self.make(ARMS[2]);self.add(b,'My travelers is 5.');self.add(b,'My friend travelers is 9.');self.assertEqual(self.read(b),['My travelers is 5.','My friend travelers is 9.'])
    def test_fg_only_no_nli(self):
        for arm in ARMS[:2]:
            b=self.make(arm);self.add(b,'My travelers is 5.');self.add(b,'Actually, change my travelers to 3.');self.assertEqual(self.read(b),['Actually, change my travelers to 3.']);self.assertEqual(b.enc.nli_calls,0);self.assertEqual(b.enc.ner_calls,0)
    def test_full_fg_same_lexical_policy_low_nli(self):
        b=self.make(ARMS[3],models=Weak());self.add(b,'My travelers is 5.');self.add(b,'Actually, change my travelers to 3.');self.assertIn('Replace',[g['action'] for g in b.last_audit['gate_audit']]);self.assertEqual(self.read(b),['Actually, change my travelers to 3.'])
    def test_soft_nli_only_no_fg(self):
        b=self.make(ARMS[2]);self.add(b,'My travelers is 5.');self.add(b,'Actually, change my travelers to 3.');self.assertEqual(len(self.read(b)),2);self.assertEqual(b.snapshot()['slot_records'],0)
    def test_unresolved_conflict_then_correction(self):
        b=self.make(ARMS[3]);self.add(b,'My travelers is 5.');self.add(b,'My travelers is 7.');self.assertEqual(self.read(b),[]);self.add(b,'Actually, change my travelers to 3.');self.assertEqual(self.read(b),['Actually, change my travelers to 3.'])
    def test_exact_retraction(self):
        b=self.make(ARMS[0]);self.add(b,'My destination is Paris.');self.add(b,'My destination is not Paris.');self.assertIn('Delete',[a['action'] for a in b.last_audit['gate_audit']]);self.assertEqual(self.read(b),[])
    def test_separate_entities(self):
        b=self.make(ARMS[3]);self.add(b,'For project Alpha, my destination is Paris.');self.add(b,'For project Beta, my destination is Rome.');self.add(b,'For project Alpha, actually change my destination to Madrid.');r=self.read(b);self.assertEqual(len(r),2);self.assertFalse(any('Paris' in x for x in r));self.assertTrue(any('Rome' in x for x in r));self.assertTrue(any('Madrid' in x for x in r))
    def test_unrecognized_multifact_not_retired(self):
        b=self.make(ARMS[3]);self.add(b,'My destination is Paris and budget is 100.');self.assertEqual(b.snapshot()['slot_records'],0);self.assertEqual(len(self.read(b)),1)
    def test_ig_semantic_floor_removed_but_policy_enforced(self):
        b=self.make(ARMS[1]);b.ig.cfg=replace(b.config,min_field_relevance=0.0);b.enc.similarity=lambda *a:0.0;self.add(b,'An unusual source.');self.assertEqual(b.snapshot()['source_records'],1);self.assertIn('Insert',[g['action'] for g in b.last_audit['gate_audit']]);b.ig.policy=replace(b.policy,can_write=lambda *a:False);self.add(b,'Unauthorized text');self.assertEqual(b.snapshot()['source_records'],1)
    def test_og_hard_disclosure(self):
        b=self.make(ARMS[3]);self.add(b,'My destination is Paris.');b.og.policy=replace(b.policy,can_disclose=lambda *a:False);self.assertEqual(self.read(b),[]);self.assertEqual(b.last_audit['gate_audit'][-1]['action'],'Reject')
    def test_og_no_soft_threshold_rejection(self):
        b=self.make(ARMS[3]);self.add(b,'My destination is Paris.');b.og.cfg=replace(b.og_config,theta_O=1.0);self.assertEqual(self.read(b),['My destination is Paris.']);self.assertEqual(b.last_audit['gate_audit'][-1]['action'],'Admit')
    def test_case_isolation_and_cache(self):
        models=FixtureEncoders();a=self.make(ARMS[3],models=models);b=self.make(ARMS[3],models=models);self.add(a,'Unique private note Paris');self.assertEqual(self.read(b),[]);self.assertNotIn('Unique private note Paris',models.static_vectors)
    def test_context_budget_and_format(self):
        for arm in ARMS:
            b=self.make(arm,k=2);self.add(b,'The garden is beautiful. '*700);self.add(b,'Another source.');r=self.read(b);self.assertTrue(all(isinstance(x,str) for x in r));self.assertLessEqual(len(r),2);self.assertLessEqual(sum(map(len,r)),CONTEXT_CHARS)
    def test_raw_equivalence_without_recognized_slot(self):
        b=self.make(ARMS[0],k=2);a=RagControlBackend(full_catalog=(flight(),calendar()),path=Path(self.tmp.name)/'raw',top_k=2,ig_threshold=.60,models=FixtureEncoders());self.bs.append(a);a.set_tools([flight()])
        for i,text in enumerate(['Find quiet places','A park in Phoenix','Another quiet garden']):a.add(text,1000+i);b.add(text,1000+i)
        self.assertEqual(a.retrieve('quiet garden',1010)[0],b.retrieve('quiet garden',1010)[0])
    def test_adapter_zero_usage(self):
        b=self.make(ARMS[3]);a=SLMAdapter(b,[flight(),calendar()])
        async def go():
            await a.add('My destination is Paris.',1000);self.assertEqual(await a.retrieve('Where?',1001),['My destination is Paris.']);self.assertGreater((await a.snapshot())['stored_records'],0)
        asyncio.run(go())
    def test_support_is_bounded_and_bad_scores_rejected(self):
        p={'self':1.,'other':0.,'hyp':0.,'update':0.,'negated':0.};self.assertEqual(attribution_support('my flight',p),1.);self.assertLessEqual(attribution_support('my friend wants a flight',p),.1);self.assertRaises(ValueError,attribution_support,'x',{**p,'self':float('nan')})
    def test_lexical_evidence_not_nli_authorization(self):
        self.assertIsNone(lexical_slot('My friend travelers is 9.')[0]);self.assertIsNone(lexical_slot('Suppose my travelers is 9.')[0]);self.assertFalse(lexical_slot('My title is update.')[1]['correction']);self.assertTrue(lexical_slot('Change my travelers to 3.')[1]['correction'])

class ProtocolTests(unittest.TestCase):
    def fixture(self,root):
        base=root/'base';ref=root/'ref';here=root/'src';base.mkdir();ref.mkdir();here.mkdir()
        c={'dataset':'Mem2ActBench','case_id':'qa_001','registry':[{'name':'flight'}],'events':[{'kind':'message','text':'Paris'},{'kind':'query','target_tool':'flight','expected_action':'call','gold':{'destination':'Paris'}}]}
        meta={'dataset':'Mem2ActBench','case_id':'qa_001','repeat':0};ids=[dict(meta)]
        trace=[{'shortlist':['flight'],'candidates':['flight'],'routing_ms':1,'router_input_tokens':1,'router_output_tokens':1,'router_llm_calls':1,'router_embedding_calls':1,'router_embedding_tokens':1,'routing_fallback':False} for i in range(2)]
        routes=[{**meta,'event_index':i,'kind':e['kind'],**r} for i,(e,r) in enumerate(zip(c['events'],trace))]
        def wr(path,obj):path.write_text(json.dumps(obj),encoding='utf-8')
        def jl(path,objs):path.write_text(''.join(json.dumps(x)+'\n' for x in objs),encoding='utf-8')
        m={'settings':{'top_k':10,'model':'reader'}};wr(base/'manifest.json',m);jl(base/'routing.jsonl',routes);jl(ref/'routing.jsonl',routes)
        (here/'x.py').write_text('x=1')
        rm={'status':'complete','settings':{'top_k':10,'model':'reader','arms':['RAG-BGE']},'gold_tool_oracle':False,'rag_control_protocol':'source-rag-controls-v1','evaluated_cases':ids,'baseline_manifest_sha256':sha(base/'manifest.json'),'baseline_routing_sha256':sha(base/'routing.jsonl'),'rag_controls_sha256':{'x.py':sha(here/'x.py')},'rag_context':{'chunk_chars':CHUNK_CHARS,'max_context_chars':CONTEXT_CHARS,'top_k':10,'dense_weight':DENSE_WEIGHT}}
        wr(ref/'manifest.json',rm);jl(ref/'cases.jsonl',[{'run_case_id':'id','status':'complete'}]);jl(ref/'queries.jsonl',[{**meta,'event_index':1,'run_case_id':'id','arm':'RAG-BGE','expected_tool':'flight','expected_action':'call','gold_arguments':{'destination':'Paris'},'shortlist':['flight'],'task_success':1}])
        return base,ref,here,m,[(c,0,trace)]
    def test_reference_checks_exact_cohort_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            base,ref,here,m,plan=self.fixture(Path(d));self.assertEqual(reference_check(base,ref,m,plan,here)['status'],'complete');(here/'x.py').write_text('changed');self.assertRaises(RuntimeError,reference_check,base,ref,m,plan,here)
    def test_reference_rejects_oracle_and_route_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            base,ref,here,m,plan=self.fixture(Path(d));rm=json.loads((ref/'manifest.json').read_text());rm['gold_tool_oracle']=True;(ref/'manifest.json').write_text(json.dumps(rm));self.assertRaises(RuntimeError,reference_check,base,ref,m,plan,here);rm['gold_tool_oracle']=False;(ref/'manifest.json').write_text(json.dumps(rm));plan[0][2][0]['routing_ms']=2;self.assertRaises(RuntimeError,reference_check,base,ref,m,plan,here)
    def test_reference_encoder_pins_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'rag_control_metadata.json').write_text(json.dumps({'models':{'models':{BGE_MODEL:'abc',NLI_MODEL:'xyz'},'device':'cuda','bge_precision':'fp16','nli_precision':'fp16'}}));e=encoder_reference(root)
            with patch.dict('os.environ',{},clear=True):
                pin_encoder_reference(e);import os;self.assertEqual(os.environ['TRIGATE_BGE_REVISION'],'abc');self.assertEqual(os.environ['TRIGATE_NLI_REVISION'],'xyz')
            validate_encoder_metadata(e,e,True);validate_encoder_metadata(e,{**e,'nli_precision':None,'models':{BGE_MODEL:'abc'}},False);self.assertRaises(RuntimeError,validate_encoder_metadata,e,{**e,'device':'cpu'},True)
    def test_common_table_labels_and_denominator(self):
        r={'expected_tool':'flight','expected_action':'call','gold_arguments':{'city':'Paris'},'shortlist':['flight'],'task_success':1};g={'raw':{('a',):r,('b',):r},'soft':{('a',):{**r,'task_success':0}}};a=common_table(g);self.assertEqual(a[0]['matched_queries'],1);self.assertEqual(a[0]['available_completed_queries'],2);self.assertEqual(a[1]['task_success'],0);g['soft'][('a',)]['shortlist']=['calendar'];self.assertRaises(ValueError,common_table,g)

if __name__=='__main__':unittest.main()
