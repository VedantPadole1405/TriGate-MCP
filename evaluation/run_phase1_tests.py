"""Run offline Phase 1 correctness tests and write auditable reports.

Run from the project root: python -m evaluation.run_phase1_tests
No LLM, network, external server or API credentials are used.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import platform
import subprocess
import sys
import unittest
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

EXPECTED_MODES = {
    'ungated':(0,0,0),'IG_only':(1,0,0),'FG_only':(0,1,0),'OG_only':(0,0,1),
    'without_OG':(1,1,0),'without_FG':(1,0,1),'without_IG':(0,1,1),'gated':(1,1,1),
}

class RecordedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rows=[]; self.current=None

    def startTest(self,test):
        super().startTest(test)
        self.current={'test_id':test.id(),'status':'NOT_RECORDED','seconds':0.0}
        self.started=perf_counter()

    def _set(self,status):
        if self.current is not None:
            self.current['status']=status

    def addSuccess(self,test):
        super().addSuccess(test); self._set('PASS')
    def addFailure(self,test,err):
        super().addFailure(test,err); self._set('FAIL')
    def addError(self,test,err):
        super().addError(test,err); self._set('ERROR')
        # Some discovery/class setup errors do not call startTest.
        if self.current is None:
            self.rows.append({'test_id':test.id(),'status':'ERROR','seconds':0.0})
    def addSkip(self,test,reason):
        super().addSkip(test,reason); self._set('SKIP')
    def addExpectedFailure(self,test,err):
        super().addExpectedFailure(test,err); self._set('EXPECTED_FAILURE')
    def addUnexpectedSuccess(self,test):
        super().addUnexpectedSuccess(test); self._set('UNEXPECTED_SUCCESS')
    def addSubTest(self,test,subtest,err):
        super().addSubTest(test,subtest,err)
        if err is not None:
            status='FAIL' if issubclass(err[0],test.failureException) else 'ERROR'
            if self.current is not None and self.current['status']!='ERROR': self._set(status)
    def stopTest(self,test):
        if self.current is not None:
            self.current['seconds']=round(perf_counter()-self.started,6)
            self.rows.append(self.current)
        self.current=None
        super().stopTest(test)


def csv_write(path,columns,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows(rows)


def git_info(root):
    def git(*args):
        try:
            r=subprocess.run(['git','-C',str(root),*args],capture_output=True,text=True,check=True)
            return r.stdout.strip()
        except (OSError,subprocess.CalledProcessError):
            return None
    state=git('status','--porcelain')
    return {'commit':git('rev-parse','HEAD'),'branch':git('branch','--show-current'),
            'working_tree_dirty_before_run':None if state is None else bool(state)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/phase1',help='Report directory')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    metadata={'started_utc':datetime.now(timezone.utc).isoformat(),
              'python':platform.python_version(),'platform':platform.platform(),
              'jsonschema':version('jsonschema'),**git_info(root),
              'test_type':'deterministic offline correctness; not a performance benchmark'}
    suite=unittest.defaultTestLoader.discover(str(root),pattern='test*.py',top_level_dir=str(root))
    log=io.StringIO()
    result=unittest.TextTestRunner(stream=log,verbosity=2,resultclass=RecordedResult).run(suite)
    report=log.getvalue()
    rows=result.rows
    counts=Counter(r['status'] for r in rows)
    modes=[]
    for name,(ig,fg,og) in EXPECTED_MODES.items():
        matches=[r for r in rows if r['test_id'].endswith('.test_mode_'+name)]
        status=matches[0]['status'] if len(matches)==1 else 'MISSING_OR_DUPLICATE'
        modes.append({'mode':name,'IG':ig,'FG':fg,'OG':og,'status':status})
    ref=[r for r in rows if r['test_id'].startswith('test_trigate.')]
    independent={prefix:sum(r['test_id'].startswith(prefix) for r in rows) for prefix in (
        'tests.test_input_gate.','tests.test_forget_gate.','tests.test_output_gate.')}
    # Prevent empty/missing suites from generating a misleading green report.
    complete=(len(ref)>=22 and all(r['status']=='PASS' for r in ref)
              and all(n>0 for n in independent.values())
              and all(r['status']=='PASS' for r in modes)
              and result.testsRun>0 and len(rows)==result.testsRun
              and counts['PASS']==result.testsRun and result.wasSuccessful())
    summary={'tests_run':result.testsRun,'passed':counts['PASS'],'failed':counts['FAIL'],
             'errors':counts['ERROR'],'skipped':counts['SKIP'],
             'other':sum(v for k,v in counts.items() if k not in {'PASS','FAIL','ERROR','SKIP'}),
             'reference_tests':len(ref),'modes_passed':sum(r['status']=='PASS' for r in modes),
             'modes_expected':8,'phase1_suite_pass':complete}
    metadata['independent_test_counts']=independent
    metadata['finished_utc']=datetime.now(timezone.utc).isoformat()
    csv_write(out/'unit_tests.csv',['test_id','status','seconds'],rows)
    csv_write(out/'gate_modes.csv',['mode','IG','FG','OG','status'],modes)
    csv_write(out/'summary.csv',list(summary),[summary])
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    tail='\nPhase 1 suite status: '+('PASS' if complete else 'FAIL (see missing suites, modes or test errors)')+'\n'
    (out/'test_results.txt').write_text(report+tail,encoding='utf-8')
    print(report+tail)
    print(json.dumps(summary,indent=2))
    print('Reports:',out)
    return 0 if complete else 1

if __name__=='__main__':
    sys.exit(main())
