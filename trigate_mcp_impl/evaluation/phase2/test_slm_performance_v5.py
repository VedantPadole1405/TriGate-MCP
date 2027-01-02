"""Offline caching/isolation checks; not a GPU speed or precision test."""
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .slm_encoders import EncoderSession
from .slm_schema_binding import SchemaBinder
from .slm_backend import TriGateSLMBackend
from .test_slm_backend import FixtureEncoders, flight, calendar

class CountingEncoders(FixtureEncoders):
    def __init__(self):
        super().__init__(); self.static_vectors=OrderedDict(); self.static_domain_tags=OrderedDict(); self.batches=[]
    def vectors(self,texts):
        self.batches.append(tuple(texts)); return super().vectors(texts)

class PerformanceTests(unittest.TestCase):
    def test_lazy_schema_and_cached_tags(self):
        models=CountingEncoders(); cat=[flight(),calendar()]
        e=EncoderSession(models); b=SchemaBinder(cat,e)
        self.assertIn(cat[0].semantic_text,e.static)
        self.assertNotIn(cat[0].semantic_text,models.static_vectors)
        before=len(models.batches)
        e2=EncoderSession(models); b2=SchemaBinder(cat,e2)
        self.assertEqual(before,len(models.batches)); self.assertEqual(b.tags,b2.tags)
        b.tags['flight']=('travel',)
        self.assertNotEqual(b.tags,b2.tags)
        e.vector(cat[0].semantic_text)
        self.assertIn(cat[0].semantic_text,models.static_vectors)
        before=len(models.batches); e2.vector(cat[0].semantic_text)
        self.assertEqual(before,len(models.batches))
    def test_dynamic_embedding_never_shared(self):
        m=CountingEncoders();a=EncoderSession(m);b=EncoderSession(m)
        a.vector('case-private preference'); self.assertNotIn('case-private preference',m.static_vectors)
        before=len(m.batches);b.vector('case-private preference');self.assertEqual(len(m.batches),before+1)
    def test_scoped_case_state_and_cached_registry(self):
        m=CountingEncoders();t=flight()
        with TemporaryDirectory() as d:
            def make(n):
                b=TriGateSLMBackend(full_catalog=[t],path=Path(d)/n,top_k=10,ig_threshold=.60,models=m)
                b.binder.tags[t.name]=('travel',);b.set_tools([t]);return b
            a=make('a')
            try:
                a.add('My travelers is 5.',1000)
                r,_=a.retrieve('Book my flight',1001)
                self.assertEqual(r['flight']['argument_hints']['travelers'],5)
                before=len(m.batches); b=make('b')
                try:
                    self.assertEqual(before,len(m.batches))
                    self.assertEqual(b.snapshot()['stored_records'],0)
                    r,_=b.retrieve('Book my flight',1001);self.assertEqual(r,{})
                finally:b.close()
            finally:a.close()

if __name__=='__main__':unittest.main()
