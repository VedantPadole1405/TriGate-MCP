"""Offline regression tests. No external services or OpenAI credentials used."""
from __future__ import annotations
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from .tool_index import ToolIndex
from .orchestrator import Router, build_trace, read
from .adapters import ARMS, Adapter, FullRegistryForgetGate, WKey, KV
from .run_phase2 import score, run_case, summarize
from .provider import REGISTRY
from jsonschema import Draft202012Validator


class FakeTool:
    def __init__(self, raw):
        self.name=raw['name'];self.description=raw.get('description','');self.input_schema=raw['inputSchema']
        self.fields=tuple(NS(name=k,key=k,schema=v) for k,v in self.input_schema.get('properties',{}).items())
        self.all_fields=self.fields
    @classmethod
    def from_mcp(cls,raw,keys=None):return cls(raw)
    def argument_errors(self,args):return list(Draft202012Validator(self.input_schema).iter_errors(args))
    def accepts(self,f,v):return Draft202012Validator(f.schema).is_valid(v)


class FakeClient:
    def __init__(self, response=None):
        self.response=response;self.embeddings=NS(create=self.embed);self.chat=NS(completions=NS(create=self.complete))
        self.embedding_inputs=[];self.chat_inputs=[]
    def embed(self,model,input):
        self.embedding_inputs.append(list(input))
        def vec(s):
            s=s.lower();return [1.0+2*('trip' in s or 'travel' in s),1.0+2*('payment' in s),1.0+2*('event' in s or 'calendar' in s)]
        return NS(data=[NS(index=i,embedding=vec(t)) for i,t in reversed(list(enumerate(input)))],usage=NS(total_tokens=7))
    def complete(self,**kwargs):
        self.chat_inputs.append(kwargs)
        payload=json.loads(kwargs['messages'][-1]['content'])
        content=self.response if self.response is not None else {'tools':[payload['candidate_tools'][0]['name']]}
        return NS(choices=[NS(message=NS(content=json.dumps(content)))],usage=NS(prompt_tokens=12,completion_tokens=3))


class RouterTests(unittest.TestCase):
    def test_index_batches(self):
        c=FakeClient();idx=ToolIndex(c,'embed',REGISTRY)
        self.assertEqual(len(c.embedding_inputs),1)
        self.assertEqual(len(c.embedding_inputs[0]),len(REGISTRY))
        self.assertEqual(idx.stats['index_embedding_tokens'],7)

    def test_route_budget_and_valid_names(self):
        c=FakeClient();idx=ToolIndex(c,'embed',REGISTRY)
        r=Router(c,idx,'model','embed',3,2).route('Book a trip',[])
        self.assertEqual(len(r['shortlist']),2)
        self.assertTrue(set(r['shortlist'])<=set(r['candidates']))
        self.assertEqual(r['router_input_tokens'],12)
        self.assertEqual(r['router_embedding_calls'],1)
        self.assertFalse(r['routing_fallback'])

    def test_invalid_model_name_falls_back(self):
        c=FakeClient({'tools':['unknown']});idx=ToolIndex(c,'embed',REGISTRY)
        r=Router(c,idx,'model','embed',3,1).route('payment',[])
        self.assertTrue(r['routing_fallback']);self.assertEqual(r['shortlist'],r['candidates'][:1])

    def test_no_future_or_gold(self):
        class R:
            def __init__(self):self.calls=[]
            def route(self,msg,prior):self.calls.append((msg,list(prior)));return {}
        r=R();build_trace(r,[{'kind':'message','text':'first'},{'kind':'message','text':'second'},{'kind':'query','text':'future'}])
        self.assertEqual(r.calls,[('first',[]),('second',['first']),('future',['first','second'])])
        with self.assertRaises(ValueError):build_trace(r,[{'kind':'query','text':'x','gold':{}}])

    def test_full_registry_fg_delegation(self):
        class F:
            def decide(self,m,x,tools,*a,**kw):return tools
        full=['a','b'];f=FullRegistryForgetGate(F(),full)
        self.assertEqual(f.decide(None,None,['a']),tuple(full))

    def test_wkey_keeps_all_gates_and_switches_tools(self):
        full=[FakeTool(x) for x in REGISTRY]
        class FG:
            def decide(self,*a):return a[2]
        class Arm:
            def __init__(self,*a,**kw):
                self.tools=a[4];self.engine=NS(fg=FG(),config=NS(enable_IG=True,enable_FG=True,enable_OG=True,novelty_mode='key_scope',rules_only=False,no_memory=False))
            def retrieve(self,q,now):return {'tools':[t.name for t in self.tools]},{'gate_decisions':[{'gate':'OG'}]}
        w=WKey(NS(TriArm=Arm),None,NS(embedding_model='e',ig_threshold=.6),full,'c')
        w.set_tools(full[:1]);self.assertEqual(w.inner.tools,full[:1])
        self.assertEqual(w.inner.engine.fg.decide(None,None,full[:1]),tuple(full))
        self.assertEqual(w.retrieve('q',0),{'tools':[full[0].name]});self.assertIn('gate_audit',w.last_audit)

    def test_common_nested_reader(self):
        pred={'action':'call','tool':'nested','arguments':{'items':[{'x':1}]},'missing_fields':[]}
        c=FakeClient(pred);out,u,_=read(c,'model',[FakeTool({'name':'nested','inputSchema':{'type':'object'}})],'q',[])
        self.assertEqual(out,pred);self.assertEqual(u['input_tokens'],12)

    def test_outside_shortlist_not_scored_or_executed(self):
        t=REGISTRY[0];tools={t['name']:FakeTool(t)}
        g={'target_tool':t['name'],'gold':{'destination':'Paris','travelers':2,'cabin_class':'economy'},'expected_action':'call'}
        p={'action':'call','tool':t['name'],'arguments':g['gold'],'missing_fields':[]}
        r=score(p,g,tools,{'different'})
        self.assertEqual(r['grounding_success'],0);self.assertFalse(r['eligible_to_execute'])

    def test_two_arms_share_route_and_accounting(self):
        tool=REGISTRY[0];name=tool['name'];gold={'destination':'Paris','travelers':2,'cabin_class':'economy'}
        pred={'action':'call','tool':name,'arguments':gold,'missing_fields':[]}
        c=FakeClient(pred)
        case={'dataset':'Mem2ActBench','case_id':'fixture','registry':REGISTRY,'events':[{'kind':'message','text':'trip'},{'kind':'query','text':'book it','target_tool':name,'gold':gold,'expected_action':'call'}]}
        route={'shortlist':[name],'candidates':[name],'routing_ms':10.,'router_input_tokens':5,'router_output_tokens':2,'router_llm_calls':1,'router_embedding_calls':1,'router_embedding_tokens':7,'routing_fallback':False}
        args=NS(model='m',audit=False)
        # Two real adapter paths, no native services: Full History and Structured KV.
        p1=NS(extract_all=lambda *a,**kw: {'extracted':{'candidates':[]},'usage':{'input_tokens':1,'output_tokens':1}})
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'trigate':NS(Tool=FakeTool)}):
            run=Path(tmp)
            for arm in ['Full-history','Structured-KV']:
                asyncio.run(run_case(case,arm,0,run,p1,c,args,[route,route]))
            summarize(run)
            rows=[json.loads(x) for x in (run/'queries.jsonl').read_text().splitlines()]
            self.assertEqual([r['shortlist'] for r in rows],[[name],[name]])
            self.assertEqual([r['known_total_input_tokens'] for r in rows],[22,23])
            self.assertTrue(all(r['router_shortlist_hit']==1 and r['task_success']==1 for r in rows))
            self.assertTrue(all(r['write_plus_query_ms']>=20 for r in rows))
            self.assertEqual(len(c.chat_inputs),2)
            self.assertEqual([len(json.loads(x['messages'][-1]['content'])['tools']) for x in c.chat_inputs],[1,1])

if __name__=='__main__':unittest.main()
