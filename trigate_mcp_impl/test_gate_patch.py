"""Offline regression tests; run from project root after replacing two gates."""
import unittest
from dataclasses import dataclass, replace
from core.models import Scope, Context, Memory, Candidate, Policy, Tool, MISSING
from core.config import GateConfig
from core.orchestrator import TriGateEngine
from gates.input_gate import InputGate
from gates.output_gate import OutputGate

T = 1800000000.
CTX = Context('alice', 'account', 'session', 'task')
SCOPE = Scope('alice', 'account', 'task', 'task')
PERSIST = Scope('alice', 'account', 'persistent')
POLICY = Policy(can_write=lambda m,c:c.matches(m.scope),
                can_read=lambda m,c:c.owns(m.scope),
                can_delete=lambda i,c:c.owns(i[1]),
                trusted=lambda m,f,c:m.source in f.sources,
                revoked=lambda m,c:False,
                can_disclose=lambda m,t,f,c:c.matches(m.scope))
TOOL = Tool.from_mcp({'name':'flight', 'description':'Book a flight', 'inputSchema':{
    'type':'object','properties':{
        'destination':{'type':'string','description':'Destination city'},
        'travelers':{'type':'integer','minimum':1,'description':'Passenger count'},
        'options':{'type':'object','properties':{'direct':{'type':'boolean'}},'required':['direct']},
    },'required':['destination','travelers']}})
FIELDS = {f.key:f for f in TOOL.fields}

# Works against both the historical config and the later novelty-mode config.
if 'novelty_mode' in GateConfig.__dataclass_fields__:
    Config = GateConfig
else:
    @dataclass(frozen=True)
    class Config(GateConfig):
        novelty_mode: str = 'key_scope'

def cfg(**kw):
    return replace(Config(theta_I=.60, novelty_mode='key_scope'), **kw)

def memory(k='destination', v='London', scope=SCOPE, timestamp=T, **kw):
    return Memory(k,v,scope,timestamp,1.,'user',**kw)

class Spy:
    def __init__(self, score=1.): self.pairs=[]; self.score=score
    def __call__(self,a,b): self.pairs.append((a,b)); return self.score

class GateTests(unittest.TestCase):
    def ig(self,m,records=(),config=None,evidence='new',durable=False,policy=POLICY,sim=None):
        return InputGate(config or cfg(),policy).decide(Candidate(m,evidence,durable),
            'book a flight',(TOOL,),records,CTX,T+10,sim or Spy(),set())
    def og(self,records=(),key='destination',config=None,conflicts=(),policy=POLICY,sim=None):
        audit=[]
        result=OutputGate(config or cfg(),policy).resolve(TOOL,FIELDS[key],records,
                    'book a flight',CTX,T+10,sim or Spy(),set(conflicts),audit)
        return result,audit
    def test_new(self): self.assertEqual(self.ig(memory()).action,'Insert')
    def test_key_novelty(self):
        self.assertEqual(self.ig(memory('travelers',3),[memory()]).features['N'],1.)
    def test_scope_novelty(self):
        self.assertEqual(self.ig(memory('travelers',3),[memory()],cfg(novelty_mode='scope')).features['N'],0.)
    def test_invalid_type_no_embedding(self):
        spy=Spy(); self.assertEqual(self.ig(memory('travelers','3'),sim=spy).action,'Ignore'); self.assertFalse(spy.pairs)
    def test_matched_field_only(self):
        spy=Spy(); self.ig(memory(),sim=spy)
        self.assertNotIn(FIELDS['travelers'].semantic_text,[b for a,b in spy.pairs])
        self.assertNotIn(TOOL.semantic_text,[b for a,b in spy.pairs])
    def test_duplicate_novelty(self):
        m=memory(); spy=Spy(); d=self.ig(replace(m,timestamp=T+1),[m],sim=spy)
        self.assertEqual(d.action,'Reconcile'); self.assertEqual(d.features['N'],0.)
        self.assertNotIn((m.semantic_text,m.semantic_text),spy.pairs)
    def test_older_conflict_ignored(self):
        self.assertEqual(self.ig(memory(),[memory(v='Paris',timestamp=T+1)]).action,'Ignore')
    def test_new_ambiguous_rejected(self): self.assertEqual(self.ig(memory(),evidence='ambiguous').action,'Ignore')
    def test_existing_conflict_routes(self): self.assertEqual(self.ig(memory(v='Paris'),[memory()]).action,'Reconcile')
    def test_persistent_requires_durable(self):
        self.assertEqual(self.ig(memory(scope=PERSIST)).action,'Ignore')
        self.assertEqual(self.ig(memory(scope=PERSIST),durable=True).action,'Insert')
    def test_wrong_scope(self): self.assertEqual(self.ig(memory(scope=Scope('bob','account','task','task'))).action,'Ignore')
    def test_nested_value(self): self.assertEqual(self.ig(memory('options',{'direct':True})).action,'Insert')
    def test_og_matching_field_only(self):
        spy=Spy(); (v,_),audit=self.og([memory()],sim=spy)
        self.assertEqual(v,'London'); self.assertEqual(len(audit),1)
        self.assertNotIn(FIELDS['travelers'].semantic_text,[b for a,b in spy.pairs])
    def test_og_conflict(self): self.assertIs(self.og([memory(scope=PERSIST)],conflicts=[memory().identity])[0][0],MISSING)
    def test_og_expired(self): self.assertIs(self.og([memory(expires_at=T+1)])[0][0],MISSING)
    def test_og_inactive(self): self.assertIs(self.og([memory(active=False)])[0][0],MISSING)
    def test_og_disclosure(self): self.assertIs(self.og([memory()],policy=replace(POLICY,can_disclose=lambda *a:False))[0][0],MISSING)
    def test_og_scope_precedence(self): self.assertEqual(self.og([memory(),memory(v='Paris',scope=PERSIST)])[0][0],'London')
    def test_og_no_fallback_on_threshold(self):
        self.assertIs(self.og([memory(),memory(v='Paris',scope=PERSIST)],config=cfg(theta_P=1.))[0][0],MISSING)
    def test_og_ambiguity(self):
        a=memory(); b=memory(v='Paris',scope=Scope('alice',None,'task','task'))
        self.assertIs(self.og([a,b])[0][0],MISSING)
    def test_no_memory(self):
        c=cfg(no_memory=True); self.assertEqual(self.ig(memory(),config=c).action,'Ignore'); self.assertIs(self.og([memory()],config=c)[0][0],MISSING)
    def test_og_disabled(self): self.assertEqual(self.og([memory()],config=cfg(enable_OG=False,theta_P=1.))[0][0],'London')
    def test_rules_only(self):
        c=cfg(rules_only=True,theta_I=1.,theta_P=1.); spy=Spy()
        self.assertEqual(self.ig(memory(),config=c,sim=spy).action,'Insert')
        self.assertEqual(self.og([memory()],config=c,sim=spy)[0][0],'London'); self.assertFalse(spy.pairs)
    def test_engine_roundtrip_and_correction(self):
        engine=TriGateEngine(lambda _: [1.,0.],POLICY,cfg())
        engine.process('flight',[Candidate(memory()),Candidate(memory('travelers',5))],[TOOL],CTX,now=T)
        turn=engine.process('change travelers',[Candidate(memory('travelers',3,timestamp=T+1),'correction')],[TOOL],CTX,now=T+1)
        self.assertEqual(turn.late_context['flight']['argument_hints'],{'destination':'London','travelers':3})
        grounded=engine.ground(turn,TOOL,{},now=T+1)
        self.assertTrue(grounded.ready)
    def test_engine_existing_identity_limitation(self):
        engine=TriGateEngine(lambda _: [1.,0.],POLICY,cfg())
        engine.process('flight',[Candidate(memory())],[TOOL],CTX,now=T)
        turn=engine.process('another trip',[Candidate(memory(v='Paris',timestamp=T+1))],[TOOL],CTX,now=T+1)
        # This documents the remaining limitation, NOT a solution for entities.
        self.assertNotIn('destination',turn.late_context.get('flight',{}).get('argument_hints',{}))

if __name__=='__main__': unittest.main(verbosity=2)
