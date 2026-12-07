"""All 2^3 ablation arms: test configuration AND distinct observable behavior."""
import itertools
import unittest
from dataclasses import replace
from experiment import GATE_MODES, config_for, make_engine
from trigate import GateConfig
from tests.phase1_fixtures import CTX,NOW,POLICY,INTENT,PERSIST,candidate,tool,embed

# Independent expected truth table; do not derive the expected flags from code under test.
EXPECTED={
    'ungated':(False,False,False), 'IG_only':(True,False,False),
    'FG_only':(False,True,False), 'OG_only':(False,False,True),
    'without_OG':(True,True,False), 'without_FG':(True,False,True),
    'without_IG':(False,True,True), 'gated':(True,True,True),
}

class GateCombinationTests(unittest.TestCase):
    def test_exact_full_factorial_matrix(self):
        self.assertEqual(GATE_MODES,EXPECTED)
        self.assertEqual(set(GATE_MODES.values()),set(itertools.product([False,True],repeat=3)))

    def test_mode_mapping_and_preserved_tuning(self):
        base=replace(GateConfig(),theta_I=.123,rules_only=True,no_memory=True)
        for mode,flags in EXPECTED.items():
            with self.subTest(mode=mode):
                cfg=config_for(mode,base=base)
                self.assertEqual((cfg.enable_IG,cfg.enable_FG,cfg.enable_OG),flags)
                self.assertFalse(cfg.rules_only); self.assertFalse(cfg.no_memory)
                self.assertEqual(cfg.theta_I,.123)
        self.assertTrue(base.rules_only); self.assertTrue(base.no_memory)

    def test_special_modes_and_unknown(self):
        self.assertTrue(config_for('rules_only').rules_only)
        self.assertTrue(config_for('no_memory').no_memory)
        with self.assertRaises(ValueError): config_for('invalid-mode')

    def test_engines_use_independent_memory(self):
        a=make_engine('gated',embed,POLICY); b=make_engine('gated',embed,POLICY)
        a.process(INTENT,[candidate(3)],[tool()],CTX,now=NOW)
        self.assertIsNot(a.store,b.store)
        self.assertEqual(len(b.store.snapshot(CTX,POLICY)),0)


def mode_test(mode,flags):
    """Separate named test per mode, suitable for an auditable CSV."""
    ig,fg,og=flags
    def check(self):
        # IG: admission vs conventional unfiltered storage of irrelevant content.
        t=tool(); e=make_engine(mode,embed,POLICY)
        turn=e.process(INTENT,[candidate(3),candidate('movie',key='irrelevant')],[t],CTX,now=NOW)
        self.assertEqual(turn.memory_count,1 if ig else 2)
        self.assertEqual(e.ground(turn,t,{},now=NOW).arguments,{'travelers':3})
        # FG: verified update, and ambiguous change vs latest-value baseline.
        turn=e.process(INTENT,[candidate(4,when=NOW+1,evidence='correction')],[t],CTX,now=NOW+1)
        self.assertEqual(e.ground(turn,t,{},now=NOW+1).arguments,{'travelers':4})
        turn=e.process(INTENT,[candidate(5,when=NOW+2,evidence='ambiguous')],[t],CTX,now=NOW+2)
        out=e.ground(turn,t,{},now=NOW+2)
        self.assertEqual(out.ready,not fg)
        if not fg: self.assertEqual(out.arguments,{'travelers':5})
        # OG: threshold changes retrieval only when OG is enabled.
        e=make_engine(mode,embed,POLICY,base=replace(GateConfig(),theta_P=1.))
        turn=e.process(INTENT,[candidate(3)],[t],CTX,now=NOW)
        self.assertEqual(e.ground(turn,t,{},now=NOW).ready,not og)
        # Mandatory final validation: no fallback for invalid explicit arguments.
        invalid=e.ground(turn,t,{'travelers':0},now=NOW)
        self.assertFalse(invalid.ready); self.assertNotIn('travelers',invalid.arguments)
        # Explicit valid arguments are honored even when memory retrieval abstains.
        self.assertEqual(e.ground(turn,t,{'travelers':2},now=NOW).arguments,{'travelers':2})
        # No cross-account read, no write from an untrusted source.
        other=replace(CTX,account='another-account')
        view=e.process(INTENT,[],[t],other,now=NOW)
        self.assertEqual(view.memory_count,0)
        self.assertFalse(e.ground(view,t,{},now=NOW).ready)
        view=e.process(INTENT,[candidate(9,source='untrusted',when=NOW+1,evidence='correction')],[t],CTX,now=NOW+1)
        self.assertEqual(e.store.snapshot(CTX,POLICY)[0].value,3)
        # Expiry and authorized deletion still apply with FG disabled.
        e=make_engine(mode,embed,POLICY)
        e.process(INTENT,[candidate(3,expires_at=NOW+1)],[t],CTX,now=NOW)
        view=e.process(INTENT,[],[t],CTX,now=NOW+1)
        self.assertFalse(e.ground(view,t,{},now=NOW+1).ready)
        view=e.process(INTENT,[],[t],CTX,now=NOW+1,delete_keys=[('travelers',PERSIST)])
        self.assertEqual(view.memory_count,0)
    check.__name__='test_mode_'+mode
    check.__doc__=f'{mode}: IG={int(ig)} FG={int(fg)} OG={int(og)}'
    return check

for name,flags in EXPECTED.items():
    setattr(GateCombinationTests,'test_mode_'+name,mode_test(name,flags))
