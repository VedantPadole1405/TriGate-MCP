"""Resume an interrupted phase1_unified_v2.py run, preserving completed tasks.
Place beside phase1_unified_v2.py in evaluation/. Dry run unless --execute.
Stop all other writers to the run directory before using this script.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from getpass import getpass
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import shutil
from types import SimpleNamespace
from uuid import uuid4

import phase1_unified_v2 as v2

LOGS = ('queries.jsonl', 'audit.jsonl', 'native_storage.jsonl', 'extractions.jsonl')
EXPORTS = ('queries.csv', 'summary.csv', 'paired_efficiency.csv')


def load_lines(path):
    if not path.exists():
        return []
    # Fail closed on a corrupt JSON record rather than silently lose evidence.
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def atomic_text(path, content):
    tmp = path.with_name(path.name + '.resume_tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_lines(path, rows):
    atomic_text(path, ''.join(json.dumps(row, ensure_ascii=False, default=str) + '\n' for row in rows))


def save_manifest(run, manifest):
    atomic_text(run / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2, default=str))


def load_plan(run):
    m = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if (m.get('protocol') != 'phase1_unified_v2' or m.get('extraction_protocol') != v2.EXTRACTION_PROTOCOL
            or m.get('reader_protocol') != v2.READER_PROTOCOL or m.get('arms') != v2.ARM_NAMES):
        raise ValueError('Not a matching V2 evaluation protocol; refusing to mix versions.')
    args = SimpleNamespace(**m['settings'])
    if not args.execute:
        raise ValueError('Manifest is not an executed run.')
    if args.replay_extractions:
        raise ValueError('This recovery script is for original (non-replay) V2 runs only.')
    tasks = [(t['group'], t['case'], t['registry']) for t in m['tasks']]
    if v2.task_digest(tasks) != m['task_digest']:
        raise ValueError('Manifest task digest mismatch.')
    custom = json.loads(Path(args.registry_json).read_text(encoding='utf-8')) if args.registry_json else None
    local = v2.plan(args.suite, args.seed, sorted(set(args.tool_counts)), custom)
    if args.limit is not None:
        local = local[:args.limit]
    if v2.task_payload(local) != m['tasks']:
        raise ValueError('Local workload differs from saved workload. Restore the original fixture and runner versions.')
    return m, args, tasks


def task_key(group, case, registry, repeat):
    return f"{group}__{case['case_id']}__n{len(registry)}__r{repeat}"


def enumerate_tasks(tasks, repeats):
    return [(repeat, j, group, case, registry, task_key(group, case, registry, repeat))
            for repeat in range(repeats) for j, (group, case, registry) in enumerate(tasks)]


def trace_key(row):
    return f"{row['group']}__{row['case_id']}__n{row['tool_count']}__r{row['repeat']}"


def inspect(run, args, tasks):
    todo = enumerate_tasks(tasks, args.repeats)
    planned = {t[-1]: t for t in todo}
    if len(planned) != len(todo):
        raise ValueError('Duplicate task identities in manifest.')
    logs = {name: load_lines(run / name) for name in LOGS}
    by = {name: defaultdict(list) for name in LOGS}
    for name, rows in logs.items():
        for r in rows:
            k = trace_key(r) if name == 'extractions.jsonl' else r['task_id']
            if k not in planned:
                raise ValueError(f'Unplanned task in {name}: {k}')
            if name != 'extractions.jsonl' and r['arm'] not in v2.ARM_NAMES:
                raise ValueError(f'Unplanned arm in {name}: {r["arm"]}')
            by[name][k].append(r)
    traces, complete = {}, set()
    for repeat, j, group, case, registry, k in todo:
        trace_rows = by['extractions.jsonl'][k]
        msgs = {i: e['text'] for i, e in enumerate(case['events']) if e['kind'] == 'message'}
        checkpoints = [e for e in case['events'] if e['kind'] == 'query']
        if len(trace_rows) > 1:
            raise ValueError(f'Duplicate extraction traces: {k}')
        if trace_rows:
            rec = trace_rows[0]
            events = {int(i): v for i, v in rec['events'].items()}
            if (set(events) != set(msgs) or any(events[i]['input'] != msg for i, msg in msgs.items())
                    or any(not all(f in e for f in ('raw_extracted','review_audit','internal_model_calls',
                                    'review_model_calls','usage','extraction_ms')) for e in events.values())):
                raise ValueError(f'Incomplete/mismatched extraction trace: {k}')
            traces[k] = events
        rows = by['queries.jsonl'][k]
        expected = Counter((arm, i) for arm in v2.ARM_NAMES for i in range(1, len(checkpoints)+1))
        observed = Counter((r['arm'], r['query_index']) for r in rows)
        for r in rows:
            i = r['query_index']
            if not 1 <= i <= len(checkpoints):
                raise ValueError(f'Unplanned query index: {k}, {i}')
            e = checkpoints[i-1]
            if (r['query'] != e['text'] or r['gold_arguments'] != e['gold'] or r['expected_tool'] != e['target_tool']
                    or r['expected_action'] != e['expected_action'] or 'strict_task_success' not in r):
                raise ValueError(f'Mismatched query record: {k}, {i}')
        audit_ok = True
        if args.audit:
            required_audit = Counter((arm, i, e['kind']) for arm in v2.ARM_NAMES for i,e in enumerate(case['events']))
            audit_ok = Counter((r['arm'], r['event_index'], r['kind']) for r in by['audit.jsonl'][k]) == required_audit
        native_ok = Counter(r['arm'] for r in by['native_storage.jsonl'][k]) == Counter({'Mem0':1})
        if k in traces and observed == expected and audit_ok and native_ok:
            complete.add(k)
    return todo, logs, traces, complete


def refresh_exports(run, args, tasks):
    _, logs, _, complete = inspect(run, args, tasks)
    # Exports include only configurations with all six arms and complete logs.
    rows = [r for r in logs['queries.jsonl'] if r['task_id'] in complete]
    if rows:
        v2.write_results(run, rows)
    else:
        for name in EXPORTS:
            atomic_text(run / name, '')
    return complete, len(rows)


def resume(run, execute):
    m, args, tasks = load_plan(run)
    todo, logs, traces, complete = inspect(run, args, tasks)
    remaining = [t for t in todo if t[-1] not in complete]
    retained = sum(r['task_id'] in complete for r in logs['queries.jsonl'])
    print(f'Run: {run}')
    print(f'Complete configurations: {len(complete)}/{len(todo)}; preserved reader rows: {retained}')
    print(f'Remaining configurations: {len(remaining)}; reader calls: {sum(t[3]["query_count"] for t in remaining)*len(v2.ARM_NAMES)}')
    print(f'Complete extraction traces available for {sum(t[-1] in traces for t in remaining)} unfinished configurations.')
    if remaining:
        print(f'First incomplete: {remaining[0][1]+1}/{len(tasks)} {remaining[0][-1]}')
    if not execute:
        print('Dry run only: no API calls or file changes. Add --execute to resume.')
        return
    if m.get('status') == 'complete':
        if remaining:
            raise ValueError('Manifest claims completion but checkpoints are incomplete; inspect manually.')
        print('Run already complete. Nothing to do.')
        return
    if version('mem0ai') != m['mem0_version']:
        raise ValueError('Mem0 package version changed. Restore the original environment before resuming.')
    from openai import OpenAI
    from trigate import Tool
    if remaining and not os.getenv('OPENAI_API_KEY'):
        os.environ['OPENAI_API_KEY'] = getpass('OpenAI API key (hidden): ').strip()
    if remaining and not os.getenv('OPENAI_API_KEY'):
        raise ValueError('OpenAI API key required.')
    client = OpenAI() if remaining else None
    # Preserve all original logs before altering anything. Keep backup outside the run.
    backup = run.parent.parent / '_resume_backups' / (run.name+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    backup.mkdir(parents=True)
    for name in ('manifest.json', *LOGS, *EXPORTS):
        if (run / name).is_file():
            shutil.copy2(run / name, backup / name)
    print(f'Backup: {backup}', flush=True)
    # Discard no complete configuration. Re-run a partial configuration from a fresh
    # native state, with its original shared extraction trace when available.
    for _, _, _, _, _, k in remaining:
        src = run / 'native_state' / k
        if src.exists():
            dest = backup / 'native_state' / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
    for name in LOGS[:3]:
        if (run / name).exists():
            write_lines(run / name, [r for r in logs[name] if r['task_id'] in complete])
    m.setdefault('resume_history', []).append({'started_utc': datetime.now(timezone.utc).isoformat(),
        'backup': str(backup), 'preserved_configurations': len(complete), 'preserved_reader_rows': retained,
        'policy': 'retry incomplete configurations from clean native state; reuse complete extraction traces'})
    m['status'] = 'running'; m.pop('error_type', None)
    save_manifest(run, m)
    try:
        for repeat, j, group, case, registry, k in remaining:
            print(f'[{repeat+1}/{args.repeats} {j+1}/{len(tasks)}] {group} {case["case_id"]} tools={len(registry)}', flush=True)
            tools = [Tool.from_mcp({key:value for key,value in s.items() if key!='keys'}, keys=s.get('keys')) for s in registry]
            if k in traces:
                events = deepcopy(traces[k]); print('  Reusing saved extraction trace', flush=True)
            else:
                prior, previous, events = [], {}, {}
                for i,e in enumerate(case['events']):
                    if e['kind'] == 'message':
                        extracted = v2.extract_all(client,args.model,tools,prior,e['text'],previous,args.verify_all_mapped)
                        events[i] = extracted; prior.append(e['text'])
                        for c in extracted['extracted']['candidates']:
                            if c['key'] != v2.UNMAPPED and c['evidence'] != 'ambiguous':
                                previous[c['key']] = c['value']
                v2.append_jsonl(run/'extractions.jsonl', {'group':group,'case_id':case['case_id'],'tool_count':len(tools),'repeat':repeat,'events':events})
            arms = list(v2.ARM_NAMES); random.Random(args.seed+repeat*100_003+j).shuffle(arms)
            for arm in arms:
                print('  '+arm, flush=True)
                v2.run_arm(client,args,run,group,case,registry,tools,events,arm,repeat)
            complete, count = refresh_exports(run,args,tasks)
            if k not in complete:
                raise RuntimeError(f'Configuration did not produce complete checkpoint logs: {k}')
        complete, count = refresh_exports(run,args,tasks)
        if len(complete) != len(todo):
            raise RuntimeError('Cannot mark run complete: incomplete configurations remain.')
        m['status'] = 'complete'; m['resume_history'][-1]['finished_utc'] = datetime.now(timezone.utc).isoformat()
        print(f'Complete: {len(complete)} configurations, {count} scored responses.', flush=True)
    except BaseException as exc:
        m['status'] = 'failed'; m['error_type'] = type(exc).__name__
        try:
            refresh_exports(run,args,tasks)
        except Exception as recovery_error:
            print(f'Could not refresh exports: {recovery_error}. Raw logs and backup remain intact.', flush=True)
        raise
    finally:
        save_manifest(run,m); print(f'Results: {run}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='Exact interrupted run directory')
    parser.add_argument('--execute', action='store_true', help='Make billable API calls to finish incomplete configurations')
    args = parser.parse_args()
    resume(args.run.resolve(),args.execute)


if __name__ == '__main__':
    main()
