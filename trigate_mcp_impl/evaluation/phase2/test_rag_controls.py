"""Offline real-gate tests, deterministic encoder fixtures only."""
import asyncio, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
from .test_slm_backend import FixtureEncoders,flight,calendar
from .slm_rag_control import ARMS, STAGES, ZERO, RagControlBackend, chunks, explicit_slot, CHUNK_CHARS, CONTEXT_CHARS
from .slm_adapter import SLMAdapter
from .run_rag_controls import exact_runner, oracle_trace, sha
from .compare_rag_controls import paired, same_labels

class Controls(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.models=FixtureEncoders();self.bs=[];self.t=1000
    def tearDown(self):
        for b in self.bs:b.close()
        self.tmp.cleanup()
    def make(self,arm=ARMS[0],k=10):
        b=RagControlBackend(full_catalog=(flight(),calendar()),path=Path(self.tmp.name)/str(len(self.bs)),top_k=k,ig_threshold=.60,arm=arm,models=self.models)
        b.set_tools([flight()]);self.bs.append(b);return b
    def add(self,b,s):self.t+=1;self.assertEqual(b.add(s,self.t),ZERO)
    def read(self,b,q='Book my flight'):self.t+=1;c,u=b.retrieve(q,self.t);self.assertEqual(u,ZERO);return c
    def test_plain_rag_no_nli_no_ner(self):
        b=self.make();self.add(b,'My friend wants 9 travelers.');self.add(b,'Paris is beautiful.')
        self.assertEqual(set(self.read(b)),{'My friend wants 9 travelers.','Paris is beautiful.'})
        self.assertEqual(b.enc.nli_calls,0);self.assertEqual(b.enc.ner_calls,0);self.assertEqual(b.last_audit['gate_audit'],[])
    def test_nli_rejects_explicit_third_party(self):
        b=self.make(ARMS[1]);self.add(b,'My travelers is 5.');self.add(b,'My friend wants 9 travelers.')
        self.assertEqual(self.read(b),['My travelers is 5.']);self.assertEqual(b.enc.nli_calls,2)
    def test_ig_real_and_source_not_schema_dependent(self):
        b=self.make(ARMS[2]);b.set_tools([]);self.add(b,'My destination is Paris.')
        self.assertIn('Insert',[a['action'] for a in b.last_audit['gate_audit'] if a['gate']=='IG'])
        b.set_tools([calendar()]);self.assertEqual(self.read(b),['My destination is Paris.'])
    def test_ig_reject_is_not_bypassed(self):
        b=self.make(ARMS[2]);b.ig.cfg=replace(b.config,min_field_relevance=1.0)
        # Original recovered IG includes tool relevance sigmoid (<1).
        self.add(b,'My destination is Paris.');self.assertEqual(self.read(b),[])
    def test_fg_disabled_append_only(self):
        b=self.make(ARMS[2]);self.add(b,'My travelers is 5.');self.add(b,'Actually, change my travelers to 3.')
        self.assertEqual(set(self.read(b)),{'My travelers is 5.','Actually, change my travelers to 3.'})
    def test_fg_original_replaces_stale_link(self):
        b=self.make(ARMS[3]);self.add(b,'My travelers is 5.');self.add(b,'Actually, change my travelers to 3.')
        self.assertIn('Replace',[a['action'] for a in b.last_audit['gate_audit'] if a['gate']=='FG'])
        self.assertEqual(self.read(b),['Actually, change my travelers to 3.'])
    def test_fg_conflicting_assertions_abstain(self):
        b=self.make(ARMS[3]);self.add(b,'My travelers is 5.');self.add(b,'My travelers is 7.')
        self.assertEqual(self.read(b),[])
        self.add(b,'Actually, change my travelers to 3.');self.assertEqual(self.read(b),['Actually, change my travelers to 3.'])
    def test_fg_exact_retraction(self):
        b=self.make(ARMS[3]);self.add(b,'My destination is Paris.');self.add(b,'My destination is not Paris.')
        self.assertIn('Delete',[a['action'] for a in b.last_audit['gate_audit'] if a['gate']=='FG'])
        self.assertEqual(self.read(b),[])
    def test_fg_separate_named_entities(self):
        b=self.make(ARMS[3]);self.add(b,'For project Alpha, my destination is Paris.');self.add(b,'For project Beta, my destination is Rome.')
        self.add(b,'For project Alpha, actually change my destination to Madrid.')
        r=self.read(b);self.assertTrue(any('Rome' in x for x in r));self.assertTrue(any('Madrid' in x for x in r));self.assertFalse(any('Paris' in x for x in r))
    def test_ambiguous_slot_retained_as_source_only(self):
        b=self.make(ARMS[3]);msg='My destination is Paris and budget is 100.';self.add(b,msg)
        self.assertEqual(b.snapshot()['slot_records'],0);self.assertEqual(self.read(b),[msg])
    def test_weighted_original_og(self):
        b=self.make(ARMS[-1]);self.add(b,'My travelers is 5.');self.assertEqual(self.read(b),['My travelers is 5.'])
        self.assertIn('Admit',[a['action'] for a in b.last_audit['gate_audit'] if a['gate']=='OG'])
        b.og.cfg=replace(b.og_config,theta_O=1.0);self.assertEqual(self.read(b),[])
    def test_same_context_format_and_limits(self):
        for arm in ARMS:
            b=self.make(arm,k=2)
            for i in range(4):self.add(b,f'I enjoy quiet places number {i}.')
            r=self.read(b);self.assertIsInstance(r,list);self.assertLessEqual(len(r),2);self.assertTrue(all(isinstance(x,str) for x in r));self.assertLessEqual(sum(map(len,r)),CONTEXT_CHARS)
    def test_chunk_preservation(self):
        msg=('word, punctuation; 3.14\n'*150)+'X'*1300
        r=list(chunks(msg));self.assertTrue(all(len(x)<=CHUNK_CHARS for x in r));self.assertEqual(''.join(''.join(r).split()),''.join(msg.split()))
    def test_case_isolation_and_no_shared_private_cache(self):
        a=self.make();b=self.make();self.add(a,'Unique private note Paris');self.assertEqual(self.read(b),[])
        self.assertNotIn('Unique private note Paris',self.models.static_vectors)
        self.assertEqual(b.snapshot()['stored_records'],0)
    def test_snapshot_includes_sidecar_and_inactive_records(self):
        b=self.make(ARMS[3]);self.add(b,'My travelers is 5.');self.add(b,'Actually change my travelers to 3.')
        s=b.snapshot();self.assertEqual(s['stored_records'],3);self.assertEqual(s['source_records'],2);self.assertEqual(s['slot_records'],1);self.assertGreater(s['serialized_records_bytes'],0)
    def test_adapter_zero_usage(self):
        b=self.make();a=SLMAdapter(b,[flight(),calendar()])
        async def f():
            a.set_tools([flight()]);await a.add('Paris',1);self.assertEqual(await a.retrieve('Where?',2),['Paris']);self.assertGreater((await a.snapshot())['embedding_calls'],0)
        asyncio.run(f())
    def test_closed_and_unknown_tool(self):
        b=self.make();self.assertRaises(ValueError,b.set_tools,[SimpleNamespace(name='unknown')]);b.close();self.assertRaises(RuntimeError,b.add,'x',1)

class Protocol(unittest.TestCase):
    def test_oracle_does_not_mutate_route_or_supply_args(self):
        case={'registry':[{'name':'a'},{'name':'b'}],'events':[{'kind':'message','text':'hello'},{'kind':'query','target_tool':'b','gold':{'secret':1}}]}
        t=[{'shortlist':['a'],'candidates':['a']},{'shortlist':['a'],'candidates':['a']}]
        o=oracle_trace(case,t);self.assertEqual(o[0],t[0]);self.assertEqual(o[1]['shortlist'],['b']);self.assertEqual(t[1]['shortlist'],['a']);self.assertNotIn('gold',o[1]);self.assertNotIn('secret',str(o))
    def test_exact_hash_selection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run_hybrid_v42_all.py';p.write_text('test')
            with patch('evaluation.phase2.run_rag_controls.importlib.import_module',return_value='matched') as mock:
                self.assertEqual(exact_runner({'runner_sha256':sha(p)},d),'matched');mock.assert_called_once_with('evaluation.phase2.run_hybrid_v42_all')
            self.assertRaises(RuntimeError,exact_runner,{'runner_sha256':'wrong'},d)
    def test_paired_win_loss(self):
        row={'expected_tool':'x','expected_action':'call','gold_arguments':{'a':1},'shortlist':['x'],'parameter_f1':0.,'task_success':0}
        a={('a',):row,('b',):{**row,'task_success':1}};b={('a',):{**row,'task_success':1},('b',):row}
        r=paired('raw',a,'gated',b);self.assertEqual(r['matched_queries'],2);self.assertEqual(r['candidate_wins'],1);self.assertEqual(r['candidate_losses'],1);self.assertEqual(r['delta_pp'],0)
        self.assertRaises(ValueError,same_labels,a,{('a',):{**row,'shortlist':['y']}},{('a',)})

if __name__=='__main__':unittest.main()
