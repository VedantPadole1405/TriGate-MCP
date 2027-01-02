"""Offline tests for the combined runner; dataset/LLM services are stubbed."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest import TestCase
from unittest.mock import patch
from hashlib import sha256


def stub(name, **kw):
    m = ModuleType(name)
    m.__dict__.update(kw)
    return m


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class All372RunnerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [dict(dataset='Mem2ActBench', case_id=f'qa_{i:03}', events=[dict(kind='message', text=f'History {i}'), dict(kind='query', text='query')]) for i in range(1, 373)]
        cls.cases[99]['events'][0]['text'] = cls.cases[0]['events'][0]['text']
        def load(*args):
            return cls.cases, {'usable':372, 'source_rows':400, 'rejected':[{}]*28}
        deps = {
            'evaluation.phase2.datasets':stub('evaluation.phase2.datasets',load_mem2act=load,load_trigate=None,dump=json.dumps,validate_case=None,sha=file_sha),
            'evaluation.phase2.provider':stub('evaluation.phase2.provider',REGISTRY=[]),
            'evaluation.phase2.orchestrator':stub('evaluation.phase2.orchestrator',Router=None,build_trace=None,read=None,PROTOCOL='offline-test'),
            'evaluation.phase2.tool_index':stub('evaluation.phase2.tool_index',ToolIndex=None,json_text=json.dumps),
        }
        spec = importlib.util.spec_from_file_location('evaluation.phase2._all372_contract',Path(__file__).with_name('run_hybrid_v42_all.py'))
        cls.runner = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,deps):
            spec.loader.exec_module(cls.runner)

    def test_all_includes_exposed_and_duplicates(self):
        chosen,meta = self.runner.select_cases(self.cases,'all',['qa_300'])
        self.assertEqual(chosen,self.cases)
        self.assertEqual(meta['selected_count'],372)
        self.assertTrue({'qa_001','qa_096','qa_100','qa_300'} <= set(meta['known_exposed_or_duplicate_ids']))
        self.assertEqual(meta['known_exposed_or_duplicate_count']+meta['not_flagged_by_known_exposure_count'],372)
        self.assertNotIn('qa_300',meta['not_flagged_by_known_exposure_ids'])
        self.assertIn('not certified',meta['note'])

    def test_original_splits_unchanged(self):
        for split in ('development','heldout'):
            self.assertEqual(self.runner.select_cases(self.cases,split,['qa_300']),self.runner.select_original_cases(self.cases,split,['qa_300']))

    def test_seven_arm_dry_run(self):
        argv=['runner','--mem2act-root','dummy','--split','all','--expected-cases','372','--allow-rejected','--route-candidates','50','--route-k','20']
        out=io.StringIO()
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(out):
            self.runner.main()
        self.assertIn('372 cases × 7 arms × 1 repeats = 2604 method-case runs',out.getvalue())
        self.assertIn('Dry run: no model calls',out.getvalue())
        self.assertEqual(len(self.runner.DEFAULT_ARMS),7)
        self.assertTrue(set(self.runner.DEFAULT_ARMS) <= set(self.runner.ARMS))

    def test_mismatched_count_aborts(self):
        argv=['runner','--mem2act-root','dummy','--split','all','--expected-cases','371','--allow-rejected','--execute']
        out=io.StringIO();err=io.StringIO()
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err),self.assertRaises(SystemExit) as raised:
            self.runner.main()
        self.assertEqual(raised.exception.code,2)
        self.assertIn('Expected 371 cases, selected 372; no model calls made',err.getvalue())

    def test_optional_five_case_pilot(self):
        argv=['runner','--mem2act-root','dummy','--split','all','--expected-cases','5','--limit-per-dataset','5','--allow-rejected']
        out=io.StringIO()
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(out):
            self.runner.main()
        self.assertIn('5 cases × 7 arms × 1 repeats = 35 method-case runs',out.getvalue())
