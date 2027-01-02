"""Development replay of the observed NLI scores, not a live model test."""
import unittest
import tempfile
from pathlib import Path
from .slm_extractor import classify_attribution
from .test_slm_backend import FixtureEncoders, flight
from .slm_backend import TriGateSLMBackend

MESSAGES=("I want 5 travelers on my flight.", "My friend wants 9 travelers on his flight.", "Actually, change the travelers to 3.")
SCORES=(
    dict(other=.8865975141525269,hyp=.6075814366340637,update=.8838706612586975,self=.939608633518219,negated=.8430548310279846),
    dict(other=.9616215229034424,hyp=.6309694647789001,update=.8935245871543884,self=.8641715049743652,negated=.7987803816795349),
    dict(other=.7126444578170776,hyp=.42985591292381287,update=.9586373567581177,self=.804411768913269,negated=.6605273485183716),
)
class ReplayEncoders(FixtureEncoders):
    def nli(self,clause):
        key=clause.rstrip('.').strip()
        for s,p in zip(MESSAGES,SCORES):
            if key==s.rstrip('.'): return dict(p)
        return super().nli(clause)

class AttributionTests(unittest.TestCase):
    def test_initial_fact_not_update_or_negation(self):
        r=classify_attribution(MESSAGES[0],SCORES[0]);self.assertTrue(r['accepted']);self.assertFalse(r['correction']);self.assertFalse(r['negated'])
    def test_third_party_rejected(self):
        r=classify_attribution(MESSAGES[1],SCORES[1]);self.assertFalse(r['accepted'])
    def test_correction_accepted(self):
        r=classify_attribution(MESSAGES[2],SCORES[2]);self.assertTrue(r['accepted']);self.assertTrue(r['correction']);self.assertFalse(r['negated'])
    def test_no_lexical_override_for_explicit_third_party(self):
        p=dict(other=.01,hyp=.01,update=.99,self=.99,negated=.01)
        self.assertFalse(classify_attribution('Actually my friend wants 12 travelers',p)['accepted'])
    def test_hypothetical_rejected(self):
        self.assertFalse(classify_attribution('Suppose I want seven travelers',SCORES[0])['accepted'])
    def test_ambiguous_unanchored_rejected(self):
        self.assertFalse(classify_attribution('Five travelers',SCORES[0])['accepted'])
    def test_strong_other_score_rejected_despite_first_person(self):
        p=dict(other=.99,hyp=.2,update=.99,self=.6,negated=.01)
        self.assertFalse(classify_attribution('I want five travelers',p)['accepted'])
    def test_no_retraction_from_nli_alone(self):
        r=classify_attribution('I want five travelers',SCORES[0]);self.assertFalse(r['negated'])
    def test_unknown_or_missing_score_rejected(self):
        with self.assertRaises(ValueError):classify_attribution('I want five travelers',{'self':.9})
    def test_observed_scores_through_original_gates(self):
        with tempfile.TemporaryDirectory() as d:
            t=flight();b=TriGateSLMBackend(full_catalog=[t],path=Path(d)/'case',top_k=10,ig_threshold=.60,models=ReplayEncoders())
            b.binder.tags[t.name]=('travel',);b.set_tools([t])
            try:
                for i,(msg,want) in enumerate(zip(MESSAGES,(5,5,3))):
                    b.add(msg,1000+i*2);audit=b.last_audit
                    context,_=b.retrieve('Book my flight',1001+i*2)
                    self.assertEqual(context[t.name]['argument_hints']['travelers'],want)
                    if i==1:self.assertEqual(audit['slm_attribution'][0]['decision'],'reject_attribution')
                    if i==2:self.assertTrue(any(x['gate']=='FG' and x['action']=='Replace' for x in audit['gate_audit']))
            finally:b.close()

if __name__=='__main__':unittest.main()
