"""Strict coverage check before combining archived Phase 2 summary rows with SLM."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from .run_slm_phase2 import read_json, read_rows, key, sha
from .slm_adapter import ARM


def successful_queries(run):
    cases = read_rows(run/'cases.jsonl')
    done = {r['run_case_id'] for r in cases if r['status'] == 'complete'}
    groups = defaultdict(dict)
    for row in read_rows(run/'queries.jsonl'):
        if row['dataset'] != 'Mem2ActBench' or row['run_case_id'] not in done:
            continue
        k = (*key(row), row['event_index'])
        group = groups[row['arm']]
        if k in group:
            raise ValueError(f'Duplicate completed query: {row["arm"]} {k}')
        group[k] = row
    return groups


def summary(run):
    with (run/'summary.csv').open(encoding='utf-8-sig', newline='') as f:
        return [r for r in csv.DictReader(f) if r['dataset'] == 'Mem2ActBench']


def compare(base, slm, output):
    m = read_json(slm/'manifest.json')
    if m['status'] != 'complete' or m.get('smoke_only'):
        raise ValueError('SLM run incomplete or smoke-only')
    if m.get('baseline_manifest_sha256') != sha(base/'manifest.json') or m.get('baseline_routing_sha256') != sha(base/'routing.jsonl'):
        raise ValueError('Wrong baseline run or changed baseline files')
    bm = read_json(base/'manifest.json')
    for f in ('model','embedding_model','router_model','route_candidates','route_k','route_history','seed','repeats','top_k','ig_threshold'):
        if bm['settings'].get(f) != m['settings'].get(f):
            raise ValueError(f'Settings mismatch: {f}')
    old = successful_queries(base)
    new = successful_queries(slm)
    target = new.get(ARM)
    if not target:
        raise ValueError('No completed SLM queries')
    if set(target) != {(*key(r), r['event_index']) for r in read_rows(base/'routing.jsonl') if r['dataset']=='Mem2ActBench' and r['kind']=='query'}:
        raise ValueError('SLM coverage differs from baseline planned routes')
    selected = []
    for row in summary(base):
        arm = row['arm']
        if arm == ARM:
            continue
        group = old.get(arm, {})
        if set(group) != set(target):
            print(f'EXCLUDED {arm}: coverage mismatch, {len(group)} vs {len(target)} complete queries')
            continue
        for k, old_query in group.items():
            for field in ('shortlist','expected_tool','expected_action','gold_arguments'):
                if old_query[field] != target[k][field]:
                    raise ValueError(f'Query mismatch for {arm}, {k}: {field}')
        selected.append(row)
    if not selected:
        raise ValueError('No existing baseline has identical completed-query coverage')
    slm_rows = [r for r in summary(slm) if r['arm'] == ARM]
    if len(slm_rows) != 1:
        raise ValueError('Expected exactly one SLM summary row')
    selected += slm_rows
    fields = list(dict.fromkeys(k for r in selected for k in r))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(selected)
    print(f'{len(selected)} matched arms, {len(target)} queries each -> {output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run', type=Path, required=True)
    p.add_argument('--slm-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    compare(a.baseline_run, a.slm_run, a.output)

if __name__ == '__main__':
    main()
