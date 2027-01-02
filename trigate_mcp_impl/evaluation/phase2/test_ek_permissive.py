"""Offline strict/permissive comparison; no benchmark-specific labels or network."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from .ek_adapter import EKAdapter, effective_ek_config, direct_user_assertion
from .test_ek_adapter import Scripted, candidate, tool
from .run_entity_phase2 import CLOCK, candidate as fact, context, policy_for_tests, tools_for_suite
from trigate_ek import TriGateEK

class PermissiveTests(unittest.TestCase):
    def adapter(self,events,profile='permissive',control=False):
        t=tool()
        return EKAdapter(None,Scripted(events),NS(model='test',embedding_model='test',ig_threshold=.60,ek_policy=profile,ek_structured_control=control),[t],full_catalog=[t])
    def test_strict_default_and_control_unchanged(self):
        self.assertEqual(effective_ek_config(NS(ig_threshold=.6)).theta_O,.70)
        self.assertFalse(effective_ek_config(NS(ig_threshold=.6)).allow_asserted_updates)
        for p in ('strict','permissive'):
            c=effective_ek_config(NS(ig_threshold=.6,ek_policy=p),True)
            self.assertEqual(c.theta_O,.70);self.assertFalse(c.allow_asserted_updates)
            self.assertFalse(c.enable_IG or c.enable_FG or c.enable_OG)
    def test_direct_assertion_updates_named_entity_only(self):
        a,b,c=candidate('alpha','ID101'),candidate('beta','ID202'),candidate('alpha','ID303')
        for profile in ('strict','permissive'):
            x=self.adapter([[a],[b],[c]],profile)
            for i,v in enumerate((a,b,c),1):result=x.add(v['quote'],i)
            self.assertEqual(result['audit']['links'][0]['fg_action'],'Replace' if profile=='permissive' else 'Quarantine')
            self.assertEqual(x.retrieve('alpha',4)['patent_lookup']['argument_hints'],{'patent_id':'ID303'} if profile=='permissive' else {})
            self.assertEqual(x.retrieve('beta',4)['patent_lookup']['argument_hints'],{'patent_id':'ID202'})
            if profile=='permissive':self.assertIn('permissive heuristic',result['audit']['links'][0]['fg_reason'])
    def test_surface_guard(self):
        self.assertTrue(direct_user_assertion('alpha has ID 3.','alpha has ID 3.','alpha'))
        for msg in ('If alpha has ID 3.','alpha had ID 3.','Does alpha have ID 3?','alpha does not have ID 3.',"alpha doesn't have ID 3.",'I doubt alpha has ID 3.','Someone said alpha has ID 3.','alpha has ID 3 or 4.','alpha might have ID 3.','alpha has ID 3; beta has ID 4.','alpha has ID 3. Another message.'):
            with self.subTest(msg=msg):self.assertFalse(direct_user_assertion(msg,msg,'alpha'))
        self.assertFalse(direct_user_assertion('If alpha has ID 3.','alpha has ID 3.','alpha'))
    def test_ambiguous_and_weak_link_still_quarantine(self):
        for evidence,conf,link in [('ambiguous',1.,1.),('new',.85,1.),('new',1.,.85)]:
            a=candidate('alpha','ID101');b=candidate('alpha','ID202',evidence=evidence);b.update(confidence=conf,entity_confidence=link)
            x=self.adapter([[a],[b]]);x.add(a['quote'],1);res=x.add(b['quote'],2)
            self.assertEqual(res['audit']['links'][0]['fg_action'],'Quarantine')
            self.assertEqual(x.retrieve('alpha',3)['patent_lookup']['argument_hints'],{})
    def test_unresolved_slot_requires_verified_correction(self):
        a,b,c,d=candidate('alpha','ID101'),candidate('alpha','ID202',evidence='ambiguous'),candidate('alpha','ID303'),candidate('alpha','ID404','Actually alpha has patent ID ID404','correction')
        x=self.adapter([[a],[b],[c],[d]])
        for i,v in enumerate((a,b,c),1):res=x.add(v['quote'],i)
        self.assertEqual(res['audit']['links'][0]['fg_action'],'Quarantine')
        self.assertEqual(x.retrieve('alpha',3.5)['patent_lookup']['argument_hints'],{})
        x.add(d['quote'],4);self.assertEqual(x.retrieve('alpha',5)['patent_lookup']['argument_hints'],{'patent_id':'ID404'})
    def test_out_of_order_assertions_do_not_replace(self):
        a,b=candidate('alpha','ID101'),candidate('alpha','ID202')
        x=self.adapter([[a],[b]]);x.add(a['quote'],2);res=x.add(b['quote'],1)
        # future prior cannot be linked through eligible profiles, and no older
        # assertion can replace the current resolved slot.
        self.assertIn('ID101',[m['value'] for m in x.engine.snapshot(x.ctx)])
    def test_engine_rejects_older_and_equal_time_for_same_identity(self):
        t=tools_for_suite();ctx=context();e=TriGateEK(policy_for_tests(),effective_ek_config(NS(ig_threshold=.60,ek_policy='permissive')))
        a=fact('trip-a','family','trip.travelers',5,3);e.ingest('family travelers',[a],t,ctx,now=CLOCK+3)
        b=replace(fact('trip-a','family','trip.travelers',3,2),direct_assertion=True)
        ds=e.ingest('family travelers',[b],t,ctx,now=CLOCK+4);self.assertEqual(ds[-1].action,'Retain')
        b=replace(fact('trip-a','family','trip.travelers',3,3),direct_assertion=True)
        ds=e.ingest('family travelers',[b],t,ctx,now=CLOCK+4);self.assertEqual(ds[-1].action,'Quarantine')
    def test_lower_og_threshold_retains_separate_bundles(self):
        t=tools_for_suite();ctx=context()
        for profile in ('strict','permissive'):
            e=TriGateEK(policy_for_tests(),effective_ek_config(NS(ig_threshold=.60,ek_policy=profile)),similarity=lambda a,b:0.)
            xs=[fact('a','alpha','trip.travelers',3,1,confidence=.60),fact('b','beta','trip.travelers',5,2,confidence=.60)]
            e.ingest('unrelated',xs,t,ctx,now=CLOCK+2)
            view,audit=e.output_gate('unrelated',t[0],ctx,now=CLOCK+3)
            self.assertEqual(view['entity_status'],'ambiguous');self.assertEqual(view['argument_hints'],{})
            self.assertEqual({d.action for d in audit},{'Reject'} if profile=='strict' else {'Admit'})
            if profile=='permissive':self.assertEqual({b['argument_hints']['travelers'] for b in view['entity_bundles']},{3,5})
    def test_wrong_value_still_rejected(self):
        a,b=candidate('alpha','ID101'),candidate('alpha','ID202','alpha has patent ID ID999')
        x=self.adapter([[a],[b]]);x.add(a['quote'],1);res=x.add(b['quote'],2)
        self.assertEqual(res['audit']['rejected'],['value_not_source_supported'])
        self.assertEqual(x.retrieve('alpha',3)['patent_lookup']['argument_hints'],{'patent_id':'ID101'})
    def test_multiple_same_turn_conflicting_values_no_asserted_update(self):
        a=candidate('alpha','ID101');msg='alpha has patent IDs ID202 and ID303';b=candidate('alpha','ID202',msg);c=candidate('alpha','ID303',msg)
        x=self.adapter([[a],[b,c]]);x.add(a['quote'],1);res=x.add(msg,2)
        self.assertTrue(all(not l['direct_assertion'] for l in res['audit']['links']))
        self.assertEqual(x.retrieve('alpha',3)['patent_lookup']['argument_hints'],{})

if __name__=='__main__':unittest.main()
