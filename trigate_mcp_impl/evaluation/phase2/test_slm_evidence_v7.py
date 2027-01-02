"""Evidence-only v7 development tests; no model calls or dataset labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from .slm_backend_v7 import TriGateSLMBackend, ZERO
from .slm_backend import TriGateSLMBackend as V6Backend
from .slm_extractor_v7 import classify_attribution, source_only_status
from .test_slm_backend import FixtureEncoders, flight, calendar


class WeakEncoders(FixtureEncoders):
    def nli(self, text):
        if text.startswith('Find a cabin near'):
            return dict(other=.38,hyp=.39,update=.10,self=.40,negated=.10)
        if text.startswith('Quiet lodge near'):
            return dict(other=.73,hyp=.62,update=.10,self=.79,negated=.10)
        return super().nli(text)


class EvidenceTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.f=flight();self.c=calendar();self.n=1000
        self.b=self.make(TriGateSLMBackend,'v7')
    def make(self,cls,name):
        b=cls(full_catalog=[self.f,self.c],path=Path(self.tmp.name)/name,top_k=10,ig_threshold=.60,models=WeakEncoders())
        b.binder.tags.update(flight=('travel',),calendar=('calendar',));b.set_tools([self.f]);return b
    def tearDown(self):self.b.close();self.tmp.cleanup()
    def add(self,s):
        self.n+=1;self.assertEqual(self.b.add(s,self.n),ZERO)
    def read(self,q='Book my flight'):
        self.n+=1;r,u=self.b.retrieve(q,self.n);self.assertEqual(u,ZERO);return r
    def test_weak_request_is_evidence_not_validated_argument(self):
        self.add('Find a cabin near Denver.')
        a=self.b.last_audit['slm_attribution'][0]
        self.assertEqual(a['decision'],'source_only');self.assertEqual(a['proposals'],[])
        self.assertFalse(a['attribution_policy']['accepted'])
        r=self.read('Find a cabin near Denver')
        self.assertNotIn('flight',r);s=json.dumps(r);self.assertIn('Denver',s)
        self.assertIn('ownership_uncertain',s);self.assertIn('supporting_text_not_validated_arguments',s)
    def test_unanchored_uncertainty_is_not_promoted_to_structured_fact(self):
        self.add('Quiet lodge near Denver.')
        a=self.b.last_audit['slm_attribution'][0];self.assertEqual(a['decision'],'source_only')
        r=self.read('Find a lodge near Denver');self.assertNotIn('flight',r);self.assertIn('Denver',json.dumps(r))
    def test_explicit_other_hypothetical_and_negative_not_recovered(self):
        p=dict(other=.40,hyp=.40,update=.1,self=.40,negated=.1)
        for s in ['My friend wants a flight','Suppose I want Denver','I do not want Denver','Actually change to Denver']:
            a=classify_attribution(s,p)
            self.assertIsNone(source_only_status(s,a,p),s)
    def test_strong_competing_ownership_not_recovered(self):
        p=dict(other=.98,hyp=.20,update=.1,self=.40,negated=.1)
        s='Find a cabin near Denver';a=classify_attribution(s,p)
        self.assertIsNone(source_only_status(s,a,p))
    def test_very_low_self_support_not_recovered(self):
        p=dict(other=.20,hyp=.20,update=.1,self=.10,negated=.1)
        s='Find a cabin near Denver';a=classify_attribution(s,p)
        self.assertIsNone(source_only_status(s,a,p))
    def test_accepted_unbound_clause_below_old_threshold(self):
        p=dict(other=.1,hyp=.1,update=.1,self=.60,negated=.1)
        with patch.object(self.b.enc.models,'nli',return_value=p),patch.object(self.b.binder,'bind',return_value=([],[{'reason':'ambiguous field binding','quote':'Denver'}])):
            self.add('I prefer Denver.')
        r=self.read('Find Denver');self.assertNotIn('flight',r);self.assertIn('Denver',json.dumps(r))
    def test_partial_binding_keeps_full_clause_but_only_accepted_hint(self):
        original=self.b.binder.bind
        def partial(*args,**kwargs):
            bs,rs=original(*args,**kwargs)
            return bs,rs+[{'quote':'quiet garden','reason':'ambiguous field binding'}]
        with patch.object(self.b.binder,'bind',side_effect=partial):
            self.add('My travelers is 5 near a quiet garden.')
        r=self.read();self.assertEqual(r['flight']['argument_hints'],{'travelers':5})
        self.assertIn('quiet garden',json.dumps(r));self.assertIn('partial_binding',json.dumps(r))
    def test_conflicting_values_are_not_reintroduced_via_partial_link(self):
        original=self.b.binder.bind
        def partial(*args,**kwargs):
            bs,rs=original(*args,**kwargs)
            return bs,rs+[{'reason':'multiple values in clause','key':'travel::@default::destination'}]
        with patch.object(self.b.binder,'bind',side_effect=partial):
            self.add('My travelers is 5 near a quiet garden.')
        r=self.read();self.assertEqual(r['flight']['argument_hints']['travelers'],5)
        self.assertNotIn('quiet garden',json.dumps(r))
    def test_rejected_structured_binding_not_recovered_via_source_lane(self):
        with patch.object(self.b.memory,'_apply',return_value=False):
            self.add('My travelers is 5.')
        self.assertEqual(self.read(),{})
    def test_correction_purges_uncertain_source(self):
        self.add('My travelers is 5.');self.add('Find a cabin near Denver.');self.add('Actually travelers is 3.')
        r=self.read();self.assertEqual(r['flight']['argument_hints']['travelers'],3)
        self.assertNotIn('Denver',json.dumps(r));self.assertNotIn('travelers: 5',json.dumps(r))
    def test_original_v6_factory_unchanged(self):
        old=self.make(V6Backend,'v6')
        try:
            old.add('Find a cabin near Denver.',1001);r,_=old.retrieve('Find Denver',1002);self.assertEqual(r,{})
        finally:old.close()
    def test_evidence_bytes_and_case_isolation(self):
        self.add('Find a cabin near Denver.');self.assertGreater(self.b.snapshot()['serialized_records_bytes'],100)
        self.assertEqual(self.b.snapshot()['source_only_records'],1)
        other=self.make(TriGateSLMBackend,'another_case')
        try:
            r,_=other.retrieve('Find Denver',1002);self.assertEqual(r,{})
        finally:other.close()

if __name__=='__main__':main()
