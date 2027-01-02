"""Offline checkpoint and continuation tests (no API/service calls)."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from .resume_phase2 import (load_checkpoint, continue_run, read_rows, atomic_rows,
                             validate_trace)

ARGS=NS(arms=['Full-history','Mem0','TriGate-EK'],repeats=1,route_k=10,route_candidates=30,
         seed=42,continue_on_error=True,model='m',embedding_model='e',router_model='r',route_history=3)
CASE={'dataset':'Mem2ActBench','case_id':'qa_synthetic','registry':[{'name':'t'}],
      'events':[{'kind':'message','text':'a'},{'kind':'query','text':'b','target_tool':'t'}]}
KEY=('Mem2ActBench','qa_synthetic',0)
BASE=dict(dataset=KEY[0],case_id=KEY[1],repeat=0)
ROUTE=dict(shortlist=['t'],candidates=['t'],routing_ms=1.,router_input_tokens=3,router_output_tokens=1,
           router_embedding_calls=1,router_embedding_tokens=2,router_llm_calls=1,routing_fallback=False)
ROUTES=[dict(BASE,event_index=i,kind=e['kind'],**ROUTE) for i,e in enumerate(CASE['events'])]
DONE=dict(BASE,arm='Mem0',run_case_id='saved',status='complete',queries=1)
QUERY=dict(BASE,arm='Mem0',run_case_id='saved',event_index=1,parameter_exact_match=1)

class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.run=Path(self.tmp.name)
        atomic_rows(self.run/'cases.jsonl',[DONE]);atomic_rows(self.run/'queries.jsonl',[QUERY]);atomic_rows(self.run/'routing.jsonl',ROUTES)
    def tearDown(self):self.tmp.cleanup()
    def load(self):return load_checkpoint(self.run,[CASE],ARGS)
    def test_preserve_committed_and_archive_partial(self):
        atomic_rows(self.run/'writes.jsonl',[dict(BASE,arm='Mem0',run_case_id='saved'),dict(BASE,arm='TriGate-EK',run_case_id='orphan')])
        terminal,traces,data,rewrite,orphans,checks=self.load()
        self.assertEqual(list(terminal),[KEY+('Mem0',)])
        self.assertEqual(traces[KEY],[ROUTE,ROUTE]);self.assertEqual(orphans['writes.jsonl'],1)
        self.assertEqual(len(data['writes.jsonl']),1);self.assertEqual(len(checks),1)
        self.assertEqual(len(read_rows(self.run/'writes.jsonl')[0]),2) # dry-run nonmutating
    def test_reuses_route_and_skips_completed_arm(self):
        terminal,traces,data,rewrite,orphans,checks=self.load();calls=[]
        def append(path,row):
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        async def run_case(case,arm,rep,run,p1,client,args,trace):
            calls.append((arm,trace));append(run/'cases.jsonl',dict(BASE,arm=arm,status='complete',run_case_id=arm,queries=1))
        r=NS(run_case=run_case,append=append,ms=lambda start:1.,summarize=lambda run:None,
             ToolIndex=Mock(side_effect=AssertionError('Must not rebuild existing route')))
        asyncio.run(continue_run(r,self.run,ARGS,[CASE],None,None,terminal,traces,checks))
        self.assertEqual({x[0] for x in calls},{'Full-history','TriGate-EK'})
        self.assertTrue(all(t==[ROUTE,ROUTE] for _,t in calls));self.assertEqual(len(read_rows(self.run/'cases.jsonl')[0]),3)
    def test_missing_committed_route_refused(self):
        atomic_rows(self.run/'routing.jsonl',ROUTES[:1])
        with self.assertRaisesRegex(RuntimeError,'Cannot recover original route'):self.load()
    def test_partial_unattempted_route_can_rebuild(self):
        atomic_rows(self.run/'cases.jsonl',[]);atomic_rows(self.run/'routing.jsonl',ROUTES[:1])
        terminal,traces,data,rewrite,orphans,checks=self.load()
        self.assertFalse(traces);self.assertEqual(data['routing.jsonl'],[]);self.assertIn('routing.jsonl',rewrite)
    def test_duplicate_attempt_refused(self):
        atomic_rows(self.run/'cases.jsonl',[DONE,DONE])
        with self.assertRaisesRegex(RuntimeError,'Duplicate recorded attempts'):self.load()
    def test_missing_committed_query_refused(self):
        atomic_rows(self.run/'queries.jsonl',[])
        with self.assertRaisesRegex(RuntimeError,'Incomplete committed query'):self.load()
    def test_partial_last_line_recovery(self):
        p=self.run/'writes.jsonl';p.write_bytes(b'{"x":1}\n{"x":')
        self.assertEqual(read_rows(p),([{'x':1}],True))
    def test_corrupt_middle_line_refused(self):
        p=self.run/'writes.jsonl';p.write_bytes(b'{broken}\n{"x":1}\n')
        with self.assertRaisesRegex(RuntimeError,'Corrupt JSONL'):read_rows(p)
    def test_complete_unterminated_line_kept(self):
        p=self.run/'writes.jsonl';p.write_bytes(b'{"x":1}')
        self.assertEqual(read_rows(p),([{'x':1}],True))
    def test_bad_saved_route_refused(self):
        rows=[dict(r,shortlist=['not_registered']) for r in ROUTES]
        with self.assertRaisesRegex(RuntimeError,'invalid tools'):validate_trace(rows,CASE,ARGS)
    def test_failed_attempt_not_retried(self):
        atomic_rows(self.run/'cases.jsonl',[DONE,dict(BASE,arm='Full-history',status='failed',error_type='RuntimeError')])
        terminal,*_=self.load();self.assertEqual(terminal[KEY+('Full-history',)]['status'],'failed')

if __name__=='__main__':unittest.main()
