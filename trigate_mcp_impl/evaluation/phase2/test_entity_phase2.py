"""Offline behavioral regression tests for the proposed gates."""
import unittest
from dataclasses import replace
from core.models import Scope, Context
from trigate_ek import TriGateEK, EKConfig
from evaluation.phase2.run_entity_phase2 import (CLOCK, make_cases, run_controlled_case,
            tools_for_suite, context, policy_for_tests, candidate)

class EntityGatesTest(unittest.TestCase):
    def setUp(self):
        self.tools=tools_for_suite();self.trip=self.tools[0];self.patent=self.tools[1]
        self.ctx=context();self.eng=TriGateEK(policy_for_tests())
    def c(self,e,k,v,t=1,**kw):return candidate(e,e,k,v,t,**kw)
    def add(self,*xs,eng=None,catalog=None):
        eng=eng or self.eng
        return [d for x in xs for d in eng.ingest(x.memory.semantic_text,[x],self.tools if catalog is None else catalog,self.ctx,now=x.memory.timestamp)]
    def view(self,q='book trip-a',tool=None,eng=None,entity=None,now=CLOCK+100):
        return (eng or self.eng).output_gate(q,tool or self.trip,self.ctx,now=now,entity_id=entity)[0]
    def fill(self):self.add(self.c('trip-a','trip.destination','London'),self.c('trip-a','trip.travelers',5,2))
    def test_controlled_families(self):
        for case in make_cases(2):
            with self.subTest(case=case['case_id']):self.assertEqual(run_controlled_case(case)['task_success'],1)
    def test_distinct_entity_coexistence(self):
        self.add(self.c('alpha','patent.id','US1'),self.c('beta','patent.id','US2',2))
        self.assertEqual(len(self.eng.snapshot(self.ctx)),2)
        self.assertEqual(self.view('retrieve alpha',self.patent)['argument_hints'],{'patent_id':'US1'})
    def test_novel_key(self):
        self.fill();self.assertEqual(self.view()['argument_hints'],{'destination':'London','travelers':5})
    def test_duplicate_zero_similarity(self):
        self.fill();before=self.eng.sim_requests;rev=self.eng.revision
        self.assertEqual(self.add(self.c('trip-a','trip.travelers',5,3))[0].action,'Ignore')
        self.assertEqual(self.eng.sim_requests,before);self.assertEqual(self.eng.revision,rev)
    def test_correction_only_same_identity(self):
        self.fill();self.add(self.c('trip-b','trip.travelers',8,3),self.c('trip-a','trip.travelers',3,4,evidence='correction'))
        self.assertEqual(self.view()['argument_hints']['travelers'],3)
        self.assertEqual(self.view('book trip-b')['argument_hints']['travelers'],8)
    def test_same_entity_ambiguous_quarantine(self):
        self.fill();ds=self.add(self.c('trip-a','trip.travelers',3,3))
        self.assertEqual(ds[-1].action,'Quarantine');v=self.view();self.assertNotIn('travelers',v['argument_hints'])
        self.assertIn('travelers',v['ambiguous_fields']);self.assertFalse(self.eng.ground(v,self.trip,{})['ready'])
    def test_verified_resolution(self):
        self.fill();self.add(self.c('trip-a','trip.travelers',3,3),self.c('trip-a','trip.travelers',3,4,evidence='verified'))
        self.assertEqual(self.view()['argument_hints']['travelers'],3)
    def test_stale_update_not_overwrite(self):
        self.fill();self.add(self.c('trip-a','trip.travelers',3,1,evidence='correction'))
        self.assertEqual(self.view()['argument_hints']['travelers'],5)
    def test_wrong_type_rejected(self):
        self.assertEqual(self.add(self.c('trip-a','trip.travelers',True))[0].action,'Reject')
        self.assertEqual(self.add(self.c('trip-a','trip.travelers','5'))[0].action,'Reject')
    def test_low_entity_confidence_rejected(self):
        self.assertEqual(self.add(self.c('trip-a','trip.travelers',5,entity_confidence=.3))[0].action,'Reject')
    def test_unknown_semantic_key_rejected(self):
        self.assertEqual(self.add(self.c('trip-a','other.travelers',5))[0].action,'Reject')
    def test_scope_isolation(self):
        self.fill();self.assertEqual(self.add(self.c('trip-a','trip.destination','Paris',3,user='other'))[0].action,'Reject')
        self.assertEqual(self.view()['argument_hints']['destination'],'London')
        other=Context('other','account_a','session_a','task_a')
        self.assertEqual(self.eng.output_gate('book trip-a',self.trip,other,now=CLOCK+100)[0]['argument_hints'],{})
    def test_disclosure_denied(self):
        p=replace(policy_for_tests(),can_disclose=lambda m,t,f,c:False);e=TriGateEK(p)
        self.add(self.c('trip-a','trip.destination','London'),eng=e)
        self.assertEqual(self.view(eng=e)['entity_bundles'],[])
    def test_no_cross_entity_merge(self):
        self.add(self.c('trip-a','trip.destination','London'),self.c('trip-b','trip.travelers',5,2))
        v=self.view();self.assertEqual(v['argument_hints'],{'destination':'London'});self.assertFalse(self.eng.ground(v,self.trip,{})['ready'])
    def test_unresolved_entity_no_auto_pick(self):
        self.add(self.c('alpha','patent.id','US1'),self.c('beta','patent.id','US2',2))
        v=self.view('retrieve the patent',self.patent);self.assertEqual(v['entity_status'],'ambiguous');self.assertEqual(v['argument_hints'],{})
    def test_explicit_entity_unknown_no_fallback(self):
        self.fill();self.assertEqual(self.view(entity='nonexistent')['argument_hints'],{})
    def test_expiry(self):
        self.add(self.c('trip-a','trip.destination','London',expires_at=CLOCK+2))
        self.assertEqual(self.view()['argument_hints'],{})
    def test_more_specific_conflict_no_fallback(self):
        self.add(self.c('trip-a','trip.travelers',9,1,level='persistent'),self.c('trip-a','trip.travelers',5,2),self.c('trip-a','trip.travelers',3,3))
        self.assertNotIn('travelers',self.view()['argument_hints'])
    def test_explicit_override_invalid_no_fallback(self):
        self.fill();v=self.view();g=self.eng.ground(v,self.trip,{'travelers':'bad'})
        self.assertFalse(g['ready']);self.assertNotIn('travelers',g['arguments'])
    def test_read_does_not_mutate(self):
        self.fill();s=self.eng.snapshot(self.ctx);r=self.eng.revision;self.view();self.assertEqual(self.eng.snapshot(self.ctx),s);self.assertEqual(self.eng.revision,r)
    def test_stale_view_blocked(self):
        self.fill();v=self.view();self.add(self.c('trip-a','trip.travelers',2,3,evidence='correction'))
        with self.assertRaises(RuntimeError):self.eng.ground(v,self.trip,{})
    def test_no_catalog_match_does_not_forget(self):
        self.fill();self.eng.sweep([self.patent],self.ctx,now=CLOCK+10)
        self.assertEqual(self.view()['argument_hints']['travelers'],5)
    def test_soft_forgetting_requires_opt_in(self):
        e=TriGateEK(policy_for_tests(),EKConfig(theta_F=0.,soft_forgetting=True));self.add(self.c('trip-a','trip.destination','London'),eng=e)
        e.sweep(self.tools,self.ctx,now=CLOCK+2);self.assertTrue(e.snapshot(self.ctx)[0]['active'])
        e.sweep(self.tools,self.ctx,now=CLOCK+2,allow_soft=True);self.assertFalse(e.snapshot(self.ctx)[0]['active'])
    def test_end_scope(self):
        self.fill();self.eng.end_scope(Scope('user_a','account_a','task','task_a'),self.ctx);self.assertEqual(self.view()['argument_hints'],{})
    def test_delete_requires_entity_authorization(self):
        self.fill();ident=self.c('trip-a','trip.destination','London').memory.identity
        with self.assertRaises(PermissionError):self.eng.delete(ident,self.ctx,authorize_entity=lambda i,c:False)
        self.eng.delete(ident,self.ctx,authorize_entity=lambda i,c:True);self.assertNotIn('destination',self.view()['argument_hints'])
    def test_reader_context_no_duplicate_bundles(self):
        self.fill();d=self.eng.render_reader_context(self.view())
        self.assertEqual(d['argument_hints'],{'destination':'London','travelers':5})
        self.assertNotIn('entity_bundles',d);self.assertNotIn('revision',d)
    def test_restricted_field_no_withheld_existence(self):
        p=replace(policy_for_tests(),can_disclose=lambda m,t,f,c:f.name!='travelers');e=TriGateEK(p)
        self.add(self.c('trip-a','trip.destination','London'),self.c('trip-a','trip.travelers',5,2),eng=e)
        v=self.view(eng=e);self.assertNotIn('travelers',v['entity_bundles'][0]['withheld_fields'])
        self.assertNotIn('travelers',v['argument_hints'])
    def test_input_threshold_ablation(self):
        e=TriGateEK(policy_for_tests(),EKConfig(theta_I=1.));d=self.add(self.c('trip-a','trip.destination','London'),eng=e)
        self.assertEqual(d[0].action,'Reject')
        e=TriGateEK(policy_for_tests(),EKConfig(theta_I=1.,enable_IG=False));d=self.add(self.c('trip-a','trip.destination','London'),eng=e)
        self.assertEqual(d[0].action,'Insert')
    def test_output_threshold_ablation(self):
        e=TriGateEK(policy_for_tests(),EKConfig(theta_O=1.));self.add(self.c('trip-a','trip.destination','London'),eng=e)
        self.assertEqual(self.view(eng=e)['argument_hints'],{})
        e=TriGateEK(policy_for_tests(),EKConfig(theta_O=1.,enable_OG=False));self.add(self.c('trip-a','trip.destination','London'),eng=e)
        self.assertEqual(self.view(eng=e)['argument_hints'],{'destination':'London'})
    def test_only_verified_reuse(self):
        self.fill();ident=self.c('trip-a','trip.destination','London').memory.identity
        with self.assertRaises(ValueError):self.eng.mark_validated_reuse([ident],self.ctx,now=CLOCK+3,provider_verified=False)
        self.eng.mark_validated_reuse([ident],self.ctx,now=CLOCK+3,provider_verified=True);self.assertEqual(len(self.eng.reuse[ident]),1)

if __name__=='__main__':unittest.main()
