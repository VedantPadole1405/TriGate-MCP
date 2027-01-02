"""Offline contract tests with recovered original gate code and deterministic encoders."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from .slm_backend import TriGateSLMBackend, ZERO
from .test_slm_backend import FixtureEncoders, flight, calendar
from .slm_extractor import classify_attribution
from .test_slm_attribution_v4 import SCORES

class RecallTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.f=flight();self.c=calendar();self.n=1000
        self.b=TriGateSLMBackend(full_catalog=[self.f,self.c],path=Path(self.tmp.name)/'a',top_k=10,ig_threshold=.60,models=FixtureEncoders())
        self.b.binder.tags.update(flight=('travel',),calendar=('calendar',));self.b.set_tools([self.f])
    def tearDown(self):self.b.close();self.tmp.cleanup()
    def add(self,s):
        self.n+=1;self.assertEqual(self.b.add(s,self.n),ZERO)
    def read(self,q='Book my flight'):
        self.n+=1;r,u=self.b.retrieve(q,self.n);self.assertEqual(u,ZERO);return r
    def test_request_cue_preserves_anchored_user_task(self):
        p=dict(SCORES[0]); self.assertTrue(classify_attribution('Find a flight to Denver',p)['accepted'])
        self.assertFalse(classify_attribution('Find a flight for my friend',p)['accepted'])
        self.assertFalse(classify_attribution('Find a flight if I were a tourist',p)['accepted'])
    def test_full_linked_clause_not_just_scalar(self):
        self.add('My travelers is 5.')
        r=self.read();self.assertEqual(r['flight']['argument_hints']['travelers'],5)
        self.assertTrue(any('My travelers is 5' in x['text'] for x in r['__supporting_source_excerpts__']))
        self.assertEqual(self.b.snapshot()['linked_source_records'],1)
    def test_no_binding_source_only_is_not_argument(self):
        with patch.object(self.b.binder,'bind',return_value=([],[{'quote':'Denver','reason':'ambiguous field binding'}])):
            self.add('I would prefer a quiet place near Denver.')
        r=self.read('Find a quiet place near Denver')
        self.assertNotIn('flight',r)
        self.assertIn('Denver',json.dumps(r));self.assertEqual(self.b.snapshot()['source_only_records'],1)
    def test_source_only_cross_route(self):
        self.add('I prefer a quiet outdoor location.')
        self.b.set_tools([self.c]);r=self.read('Schedule a quiet outdoor meeting')
        self.assertIn('quiet outdoor',json.dumps(r))
        self.assertNotIn('calendar',r)
    def test_correction_does_not_restore_old_raw_clause(self):
        self.add('My travelers is 5.');self.add('Actually travelers is 3.')
        r=self.read();self.assertEqual(r['flight']['argument_hints']['travelers'],3)
        self.assertNotIn('My travelers is 5',json.dumps(r));self.assertEqual(self.b.snapshot()['linked_source_records'],0)
    def test_conflict_suppresses_raw_and_unbound(self):
        self.add('My travelers is 5.');self.add('I prefer a quiet garden.');self.add('My travelers is 7.')
        r=self.read();self.assertNotIn('travelers',json.dumps(r));self.assertNotIn('quiet garden',json.dumps(r))
        self.assertEqual(self.b.snapshot()['source_only_records'],0)
    def test_negation_invalidates_raw_source(self):
        self.add('My cabin is economy.');self.add('I do not want economy.')
        self.assertNotIn('economy',json.dumps(self.read()))
    def test_third_party_never_becomes_evidence(self):
        self.add('My friend wants 9 travelers on his flight.');self.add('Suppose I want 7 travelers instead.')
        self.assertEqual(self.read(),{})
    def test_case_isolation(self):
        self.add('My travelers is 5.')
        b=TriGateSLMBackend(full_catalog=[self.f],path=Path(self.tmp.name)/'other',top_k=10,ig_threshold=.60,models=self.b.enc.models)
        try:
            b.set_tools([self.f]);r,_=b.retrieve('Book my flight',self.n+1);self.assertEqual(r,{})
        finally:b.close()
    def test_explicit_entity_filter(self):
        self.add('For project Alpha, destination is Paris.');self.add('For project Beta, destination is Rome.')
        r=self.read('Book project Alpha');self.assertIn('Paris',json.dumps(r));self.assertNotIn('Rome',json.dumps(r))
    def test_source_bytes_accounted(self):
        self.add('My travelers is 5.');s=self.b.snapshot();self.assertGreater(s['linked_source_records'],0)
        old=s['serialized_records_bytes'];self.b.memory.sources.clear();self.assertLess(self.b.snapshot()['serialized_records_bytes'],old)

if __name__=='__main__':main()
