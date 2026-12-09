"""Nonbillable regression tests. Mock model replies test protocol logic, not model quality."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from jsonschema import Draft202012Validator, ValidationError
from phase1_v2_support import (EmbeddingCache, apply_review, review_indices, reader_schema, normalize_reader,
    valid_current_candidate, EXTRACTION_PROTOCOL)
from phase1_unified_v2 import extract_all, read, score, plan, load_replay, task_payload, task_digest, summarize, paired_efficiency
from phase1_registry import REGISTRY


def candidate(key,value,quote,evidence='new'):
    return {'key':key,'value':value,'quote':quote,'evidence':evidence,'source_label':'current_user_message','confidence':1.0}

class SchemaTool:
    def __init__(self,s):
        self.name=s['name'];self.description=s['description'];self.input_schema=s['inputSchema']
        self.all_fields=[NS(name=k,key=s.get('keys',{}).get(k,k),description=v.get('description',''),schema=v) for k,v in self.input_schema['properties'].items()]
    def argument_errors(self,args):return list(Draft202012Validator(self.input_schema).iter_errors(args))

class Tests(unittest.TestCase):
    def setUp(self):
        self.tools=[SchemaTool(s) for s in REGISTRY[:5]]; self.byname={t.name:t for t in self.tools}
        self.gold={'destination':'Rome','travelers':3,'cabin_class':'economy'}
        self.event={'target_tool':'find_flights','gold':self.gold,'expected_action':'call','stale_values':{'travelers':[5]}}
    def test_explicit_updates_reviewed(self):
        for msg,key,val,old in [('Actually, change my trip destination to Toronto.','destination','Toronto','Helsinki'),('Actually change the hotel guest count to 3; the flight party is unchanged.','hotel_guests',3,7)]:
            c=candidate(key,val,msg);idx=review_indices([c],msg,{key:old});self.assertEqual(idx,[0]);out,audit=apply_review([c],idx,{'decisions':[{'index':0,'verdict':'correction','quote':msg}]},msg)
            self.assertEqual(out[0]['evidence'],'correction');self.assertEqual(audit[0]['original_evidence'],'new')
    def test_plain_first_assertion_no_review(self):
        msg='My trip is to Madrid.';self.assertEqual(review_indices([candidate('destination','Madrid',msg)],msg,{}),[])
    def test_conflicting_value_review_without_cue(self):
        msg='My trip is to Madrid.';self.assertEqual(review_indices([candidate('destination','Madrid',msg)],msg,{'destination':'Rome'}),[0])
    def test_ambiguous_not_promoted(self):
        msg='Maybe switch to Athens.';c=candidate('destination','Athens',msg)
        out,_=apply_review([c],[0],{'decisions':[{'index':0,'verdict':'ambiguous','quote':msg}]},msg);self.assertEqual(out[0]['evidence'],'ambiguous')
    def test_other_person_dropped(self):
        msg='My friend is going to Seoul.';c=candidate('destination','Seoul',msg)
        out,_=apply_review([c],[0],{'decisions':[{'index':0,'verdict':'drop','quote':''}]},msg);self.assertEqual(out,[])
    def test_old_quote_rejected(self):
        self.assertFalse(valid_current_candidate(candidate('travelers',4,'There are 4 travelers.'),'The flight party is unchanged.',{'travelers'}))
    def test_review_quote_rejected(self):
        msg='Actually change my destination to Dublin.';out,_=apply_review([candidate('destination','Dublin',msg)],[0],{'decisions':[{'index':0,'verdict':'correction','quote':'old message'}]},msg);self.assertEqual(out,[])
    def test_duplicate_review_indices_fail(self):
        msg='Change it to Dublin.';d={'index':0,'verdict':'correction','quote':msg}
        with self.assertRaises(ValueError):apply_review([candidate('destination','Dublin',msg)],[0],{'decisions':[d,d]},msg)
    def test_extraction_end_to_end_mock(self):
        msg='Actually change the hotel guest count to 3; the flight party is unchanged.'
        first={'intent':'update hotel','candidates':[candidate('hotel_guests',3,'Actually change the hotel guest count to 3'),candidate('travelers',4,'There are 4 travelers.')]}
        review={'decisions':[{'index':0,'verdict':'correction','quote':'Actually change the hotel guest count to 3'}]}
        u={'input_tokens':100,'output_tokens':20}
        with patch('phase1_unified_v2.json_completion',side_effect=[(first,u,4),(review,u,5)]) as mock:
            x=extract_all(None,'model',self.tools,['There are 4 travelers.','There are 7 hotel guests.'],msg,{'hotel_guests':7,'travelers':4})
        self.assertEqual(mock.call_count,2);self.assertEqual(x['internal_model_calls'],2);self.assertEqual(x['usage']['input_tokens'],200)
        self.assertEqual(x['extraction_ms'],9);self.assertEqual(len(x['rejected_candidates']),1)
        self.assertEqual([c['evidence'] for c in x['extracted']['candidates']],['correction'])
        self.assertNotIn('gold',mock.call_args_list[1].args[3])
    def test_strict_reader_mock(self):
        raw={'action':'call','tool':'find_flights','arguments':[{'name':k,'value':v} for k,v in self.gold.items()],'missing_fields':[]}
        with patch('phase1_unified_v2.json_completion',return_value=(raw,{'input_tokens':1,'output_tokens':2},3)) as mock:
            result,_,_,original=read(None,'model',self.tools,'Find flights',[])
        self.assertTrue(mock.call_args.kwargs['response_format']['json_schema']['strict']);self.assertEqual(original,raw)
        self.assertEqual(score(result,self.event,self.byname)['task_success'],1)
    def test_reader_requires_missing_fields(self):
        with self.assertRaises(ValidationError): normalize_reader({'action':'call','tool':'find_flights','arguments':[]})
    def test_reader_duplicates_scored_malformed(self):
        raw={'action':'call','tool':'find_flights','arguments':[{'name':k,'value':v} for k,v in self.gold.items()]+[{'name':'travelers','value':5}],'missing_fields':[]}
        self.assertTrue(score(normalize_reader(raw),self.event,self.byname)['malformed_response'])
    def test_strict_clarification_separate(self):
        e=dict(self.event,expected_action='clarify',gold={'destination':'Rome','travelers':3})
        r=score({'action':'clarify','tool':'find_flights','arguments':e['gold'],'missing_fields':['cabin_class']},e,self.byname)
        self.assertEqual(r['strict_task_success'],1)
        r=score({'action':'clarify','tool':'find_flights','arguments':e['gold'],'missing_fields':['destination']},e,self.byname)
        self.assertEqual(r['task_success'],1);self.assertEqual(r['strict_task_success'],0)
    def test_cache_counts_and_isolation(self):
        calls=[]
        def create(**kwargs):calls.append(kwargs);return NS(data=[NS(embedding=[1.,2.])],usage=NS(total_tokens=7))
        client=NS(embeddings=NS(create=create));c=EmbeddingCache(client,'emb',max_entries=2)
        for s in ('a','b','a','c','b'):c(s)
        r=c.snapshot();self.assertEqual(r['embedding_calls'],4);self.assertEqual(r['embedding_cache_hits'],1);self.assertEqual(r['embedding_tokens'],28);self.assertEqual(r['embedding_cache_entries'],2)
        other=EmbeddingCache(client,'emb');other('a');self.assertEqual(other.snapshot()['embedding_cache_hits'],0)
        c.clear();self.assertEqual(c.snapshot()['embedding_cache_payload_bytes'],0)
    def test_cache_disabled(self):
        c=EmbeddingCache(NS(embeddings=NS(create=lambda **k:NS(data=[NS(embedding=[1.])],usage=NS(total_tokens=2)))),'emb',0)
        c('a');c('a');self.assertEqual(c.snapshot()['embedding_calls'],2);self.assertEqual(c.snapshot()['embedding_cache_entries'],0)
    def test_plans(self):
        self.assertEqual(len(plan('smoke',42,[1,5,10,20])),5);self.assertEqual(len(plan('all',42,[1,5,10,20])),130)
        tasks=plan('stress',42,[1,5,10,20]);self.assertEqual(len(tasks),8)
        for _,case,registry in tasks:
            self.assertEqual(sum(e['kind']=='message' for e in case['events']),case['history_messages'])
            for e in case['events']:
                if e['kind']=='query':self.assertFalse(self.byname[e['target_tool']].argument_errors(e['gold']))
    def test_paired_memory_not_confounded_by_failed_tasks(self):
        rows=[]
        for i,(x,y,ok) in enumerate([(50,100,1),(1,100,0)]):
            rows.extend([{'task_id':'a','query_index':i,'arm':'TriGate-W-Key','reader_memory_context_bytes':x,'strict_task_success':ok},
                         {'task_id':'a','query_index':i,'arm':'Mem0','reader_memory_context_bytes':y,'strict_task_success':1}])
        pairs=[r for r in paired_efficiency(rows) if r['arm']=='TriGate-W-Key' and r['baseline']=='Mem0']
        self.assertEqual(pairs[0]['matched_checkpoints'],2);self.assertEqual(pairs[1]['matched_checkpoints'],1)
        self.assertAlmostEqual(pairs[1]['reader_memory_context_bytes_reduction_pct'],50.)
    def test_replay_matches_and_rejects_mismatch(self):
        tasks=plan('smoke',42,[1,5,10,20])[:1];group,case,registry=tasks[0]
        args=NS(model='mock',repeats=1,verify_all_mapped=False)
        events={i:{'input':e['text'],'raw_extracted':{},'review_audit':[],'internal_model_calls':1,'review_model_calls':0,'usage':{},'extraction_ms':0} for i,e in enumerate(case['events']) if e['kind']=='message'}
        with TemporaryDirectory() as folder:
            p=Path(folder);m={'status':'complete','extraction_protocol':EXTRACTION_PROTOCOL,'task_digest':task_digest(tasks),'tasks':task_payload(tasks),'settings':vars(args)}
            (p/'manifest.json').write_text(json.dumps(m),encoding='utf-8');(p/'extractions.jsonl').write_text(json.dumps({'group':group,'case_id':case['case_id'],'tool_count':len(registry),'repeat':0,'events':events}),encoding='utf-8')
            result,_,sha=load_replay(p,args,tasks);self.assertEqual(len(result),1);self.assertEqual(len(sha),64)
            args.model='different'
            with self.assertRaises(ValueError):load_replay(p,args,tasks)

if __name__=='__main__':unittest.main()
