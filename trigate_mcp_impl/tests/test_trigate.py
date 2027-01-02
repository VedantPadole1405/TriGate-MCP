"""Deterministic unit tests. Constant embeddings isolate gate logic, not performance."""
import asyncio
import unittest
from dataclasses import replace
from trigate import *
from mcp_adapter import Extraction, run_turn

T=1_800_000_000.
CTX=Context('test-user','demo-account','s1','t1')
PERSIST=Scope(CTX.user,CTX.account,'persistent')
TASK=Scope(CTX.user,CTX.account,'task',CTX.task)
POLICY=Policy(
    can_write=lambda m,c:c.matches(m.scope) and m.source in {'user','provider'},
    can_read=lambda m,c:c.owns(m.scope),
    can_delete=lambda identity,c:c.owns(identity[1]),
    trusted=lambda m,f,c:m.source in f.sources,
    revoked=lambda m,c:False,
    can_disclose=lambda m,t,f,c:c.matches(m.scope),
)

def embed(_): return [1.,0.]  # not a real embedding model

def tool(name='find_flights', maximum=9):
    return Tool.from_mcp({'name':name,'description':'Search flights for travelers',
        'inputSchema':{'type':'object','properties':{'travelers':{'type':'integer','minimum':1,'maximum':maximum}},'required':['travelers'],'additionalProperties':False}})

def candidate(value,scope=PERSIST,when=T,source='user',evidence='new',expires_at=float('inf'),key='travelers',durable=True):
    return Candidate(Memory(key,value,scope,when,1.,source,expires_at=expires_at),evidence,durable)

class GateTests(unittest.TestCase):
    def setUp(self): self.e=TriGateEngine(embed,POLICY);self.t=tool()
    def run_step(self,*candidates,now=T,**kwargs):
        return self.e.process('search flights for travelers',candidates,[self.t],CTX,now=now,**kwargs)
    def test_equation_and_admission(self):
        out=self.run_step(candidate(2)); d=next(d for d in out.decisions if d.gate=='IG')
        expected=sigmoid(1.2+2*sigmoid((1-.5)/.15)+.8+.8-2.5)
        assert d.score is not None
        self.assertAlmostEqual(d.score,expected);self.assertEqual(d.action,'Insert')
        self.assertEqual(self.e.ground(out,self.t,{},now=T).arguments,{'travelers':2})
    def test_hard_validation(self):
        out=self.run_step(candidate(99));self.assertEqual(out.memory_count,0)
        self.assertFalse(self.e.ground(out,self.t,{},now=T).ready)
    def test_correction_bypasses_novelty(self):
        self.run_step(candidate(2));out=self.run_step(candidate(3,when=T+1,evidence='correction'),now=T+1)
        self.assertTrue(any(d.action=='Reconcile' for d in out.decisions));self.assertTrue(any(d.action=='Replace' for d in out.decisions))
        self.assertEqual(self.e.ground(out,self.t,{},now=T+1).arguments,{'travelers':3})
    def test_unresolved_conflict(self):
        self.run_step(candidate(2));out=self.run_step(candidate(3,when=T+1,evidence='ambiguous'),now=T+1)
        self.assertTrue(any(d.reason=='unresolved conflict' for d in out.decisions));self.assertFalse(self.e.ground(out,self.t,{},now=T+1).ready)
    def test_verified_refresh(self):
        self.run_step(candidate(2));out=self.run_step(candidate(2,when=T+1,evidence='verified'),now=T+1)
        self.assertTrue(any(d.action=='Refresh' for d in out.decisions))
    def test_scope_override_then_expire(self):
        self.run_step(candidate(2));out=self.run_step(candidate(5,scope=TASK,durable=False))
        self.assertEqual(self.e.ground(out,self.t,{},now=T).arguments,{'travelers':5})
        out=self.run_step(now=T+1,ended_scopes=[TASK]);self.assertEqual(self.e.ground(out,self.t,{},now=T+1).arguments,{'travelers':2})
    def test_delete_precedence(self):
        self.run_step(candidate(2));out=self.run_step(candidate(3,evidence='correction'),delete_keys=[('travelers',PERSIST)])
        self.assertEqual(out.memory_count,0);self.assertFalse(self.e.ground(out,self.t,{},now=T).ready)
    def test_expiry(self):
        self.run_step(candidate(2,expires_at=T+5));out=self.run_step(now=T+5)
        self.assertFalse(self.e.ground(out,self.t,{},now=T+5).ready)
    def test_cross_account(self):
        self.run_step(candidate(2));other=replace(CTX,account='other')
        out=self.e.process('flight',[],[self.t],other,now=T);self.assertEqual(out.memory_count,0)
        self.assertFalse(self.e.ground(out,self.t,{},now=T).ready)
    def test_unknown_durable_intent(self):
        out=self.run_step(candidate(2,durable=False));self.assertEqual(out.memory_count,0)
    def test_invalid_explicit_no_fallback(self):
        out=self.run_step(candidate(2));g=self.e.ground(out,self.t,{'travelers':0},now=T)
        self.assertFalse(g.ready);self.assertIn('travelers',g.invalid);self.assertNotIn('travelers',g.arguments)
        self.assertEqual(self.e.ground(out,self.t,{'travelers':4},now=T).arguments,{'travelers':4})
    def test_soft_forget(self):
        cfg=replace(GateConfig(),beta=(0.,5.,0.,0.),bias_F=-2.,theta_F=.7,default_half_life=10)
        self.e=TriGateEngine(embed,POLICY,cfg);self.run_step(candidate(2));out=self.run_step(now=T+100)
        self.assertTrue(any(d.reason=='soft forgetting' for d in out.decisions));self.assertFalse(self.e.ground(out,self.t,{},now=T+100).ready)
    def test_missing_registry_not_incompatibility(self):
        self.run_step(candidate(2));out=self.e.process('other',[],[],CTX,now=T)
        f=next(d for d in out.decisions if d.gate=='FG');self.assertEqual(f.features['D_S'],0.)
    def test_registry_change(self):
        self.run_step(candidate(8));self.t=tool(maximum=4);out=self.run_step(now=T+1)
        f=next(d for d in out.decisions if d.gate=='FG');self.assertEqual(f.features['D_S'],1.)
        self.assertFalse(self.e.ground(out,self.t,{},now=T+1).ready)
    def test_baseline(self):
        self.e=TriGateEngine(embed,POLICY,GateConfig.baseline());self.run_step(candidate('noise',key='irrelevant'))
        self.run_step(candidate(2));out=self.run_step(candidate(3,when=T+1,evidence='ambiguous'),now=T+1)
        self.assertEqual(out.memory_count,2);self.assertEqual(self.e.ground(out,self.t,{},now=T+1).arguments,{'travelers':3})
        self.assertTrue(all(d.score is None for d in out.decisions))
    def test_no_memory(self):
        self.e=TriGateEngine(embed,POLICY,GateConfig(no_memory=True));out=self.run_step(candidate(2))
        self.assertEqual(out.memory_count,0);self.assertFalse(self.e.ground(out,self.t,{},now=T).ready)
    def test_eligibility_not_transmitted(self):
        member=Field('tier','tier','verified account membership',{'enum':['Gold','Platinum']},frozenset({'provider'}),True)
        self.t=replace(self.t,context_fields=(member,),eligibility=lambda z:None if 'tier' not in z else z['tier']=='Gold')
        out=self.run_step(candidate('Gold',source='provider',key='tier'),candidate(2))
        self.assertEqual(out.late_context[self.t.name]['eligibility'],'Eligible')
        self.assertEqual(self.e.ground(out,self.t,{},now=T).arguments,{'travelers':2})
        self.assertNotIn('tier',out.tool_views[0]['inputSchema']['properties'])
    def test_context_threshold_distinct(self):
        self.e=TriGateEngine(embed,POLICY,replace(GateConfig(),theta_P=1.0))
        f=Field('tier','tier','membership',{'type':'string'},frozenset({'provider'}),True)
        self.t=replace(self.t,context_fields=(f,),eligibility=lambda z: True if 'tier' in z else None)
        out=self.run_step(candidate('Gold',source='provider',key='tier'),candidate(2))
        self.assertEqual(out.late_context[self.t.name]['eligibility'],'Eligible');self.assertFalse(self.e.ground(out,self.t,{},now=T).ready)
    def test_canonical_schema_refs(self):
        t=Tool.from_mcp({'name':'r','description':'ref','inputSchema':{'type':'object','$defs':{'positive':{'type':'integer','minimum':1}},'properties':{'x':{'$ref':'#/$defs/positive'}},'required':['x']}})
        self.assertTrue(t.accepts(t.fields[0],1));self.assertFalse(t.accepts(t.fields[0],0))
    def test_stale_view(self):
        old=self.run_step(candidate(2));self.run_step(candidate(3,when=T+1,evidence='correction'),now=T+1)
        with self.assertRaises(RuntimeError):self.e.ground(old,self.t,{},now=T+1)
    def test_hard_cross_field_constraint(self):
        t=Tool.from_mcp({'name':'conditional','inputSchema':{'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'integer'}},'if':{'properties':{'a':{'const':True}},'required':['a']},'then':{'required':['b']},'required':['a']}})
        out=self.e.process('conditional',[],[t],CTX,now=T)
        self.assertFalse(self.e.ground(out,t,{'a':True},now=T).ready)
    def test_adapter(self):
        class Client:
            async def list_tools(self): return [{'name':'find_flights','description':'flight search','inputSchema':{'type':'object','properties':{'travelers':{'type':'integer','minimum':1}},'required':['travelers']}}]
            async def call_tool(self,name,arguments): return {'isError':False,'count':arguments['travelers']}
        import time
        result=asyncio.run(run_turn(Client(),self.e,'two travelers',[],CTX,
            extract=lambda *a: Extraction('flight search',[candidate(2,when=time.time())]),
            select=lambda *a:'find_flights',authorize=lambda *a:True,verify_result=lambda r,t,a:r['count']==a['travelers']))
        self.assertEqual(result['status'],'success');self.assertEqual(result['metrics']['tool_calls'],1)

if __name__=='__main__': unittest.main(verbosity=2)
