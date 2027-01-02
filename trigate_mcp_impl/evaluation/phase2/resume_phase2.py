"""Resume the duration-evidence Phase 2 Mem2ActBench runner without changing its method.

Default is read-only dry run. --execute appends to the SAME run directory after
backing up logs and the original manifest. Never run concurrently with the original
runner. Completed/failed recorded attempts are not retried; an interrupted arm
starts with fresh memory and the original shared route trace.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib
import json
import os
import platform
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter


LOGS = ('cases.jsonl', 'queries.jsonl', 'writes.jsonl', 'gate_audit.jsonl',
        'routing.jsonl', 'routing_checks.jsonl', 'routing_index.jsonl', 'method_wall.jsonl')
META = ('dataset', 'case_id', 'repeat')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def case_key(row):
    return tuple(row[k] for k in META)


def arm_key(row):
    return case_key(row) + (row['arm'],)


def read_rows(path):
    """Only a malformed, unterminated final line may be recovered, from backup."""
    if not path.exists():
        return [], False
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows = []
    fix = bool(lines and not lines[-1].endswith((b'\n', b'\r')))
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode('utf-8-sig'))
        except (UnicodeError, ValueError) as exc:
            if i == len(lines)-1 and fix:
                break
            raise RuntimeError(f'Corrupt JSONL: {path.name}, line {i+1}') from exc
        require(isinstance(row, dict), f'Expected JSON object in {path.name}')
        rows.append(row)
    return rows, fix


def atomic_rows(path, rows):
    tmp = path.with_name(path.name + '.resume.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.resume.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    os.replace(tmp, path)


def validate_trace(rows, case, args):
    """Return complete, ordered saved routes; None for missing/partial trace."""
    if len(rows) != len(case['events']):
        return None
    order = sorted(rows, key=lambda r: r['event_index'])
    registry = {t['name'] for t in case['registry']}
    for i, (row, event) in enumerate(zip(order, case['events'])):
        require(row['event_index'] == i and row['kind'] == event['kind'], 'Saved routing event mismatch')
        s, c = row['shortlist'], row['candidates']
        require(isinstance(s, list) and isinstance(c, list) and len(s) <= args.route_k and len(c) <= args.route_candidates, 'Saved route size mismatch')
        require(len(set(s)) == len(s) and len(set(c)) == len(c) and set(s) <= set(c) <= registry, 'Saved route contains invalid tools')
        for k in ('routing_ms','router_input_tokens','router_output_tokens','router_embedding_calls','router_embedding_tokens','router_llm_calls','routing_fallback'):
            require(k in row, f'Saved route missing {k}')
    return [{k:v for k,v in row.items() if k not in (*META,'event_index','kind')} for row in order]


def load_checkpoint(run, cases, args):
    """Keep only committed attempts in active metric logs. Archive orphan rows later."""
    data, rewrite = {}, set()
    for name in LOGS:
        data[name], fix = read_rows(run/name)
        if fix:
            rewrite.add(name)
    expected = {(c['dataset'],c['case_id'],rep):c for rep in range(args.repeats) for c in cases}
    terminal = {}
    ids = set()
    for row in data['cases.jsonl']:
        key = arm_key(row)
        require(key[:3] in expected and key[3] in args.arms, 'Unexpected recorded case or arm')
        require(key not in terminal, 'Duplicate recorded attempts: refusing automatic merge')
        require(row['status'] in ('complete','failed'), 'Unknown recorded status')
        terminal[key] = row
        if row['status'] == 'complete':
            ident = row['run_case_id']
            require(ident not in ids, 'Duplicate committed run_case_id')
            ids.add(ident)
    qby = defaultdict(list)
    for row in data['queries.jsonl']:
        if row.get('run_case_id') in ids:
            qby[row['run_case_id']].append(row)
    for key,row in terminal.items():
        if row['status'] == 'complete':
            query_events = [i for i,e in enumerate(expected[key[:3]]['events']) if e['kind']=='query']
            queries = qby[row['run_case_id']]
            require(row['queries'] == len(query_events) == len(queries), f'Incomplete committed query log for {key}')
            require(sorted(q['event_index'] for q in queries)==query_events and all(arm_key(q)==key for q in queries), f'Committed query mismatch for {key}')
    orphan_counts = {}
    # Original summarize excludes orphan run_case_id records but queries.csv and
    # budget helpers may include them. Archive and remove these rows from active logs.
    for name in ('queries.jsonl','writes.jsonl','gate_audit.jsonl'):
        old = data[name]
        kept = [r for r in old if r.get('run_case_id') in ids]
        if len(kept)!=len(old):
            orphan_counts[name]=len(old)-len(kept)
            data[name]=kept;rewrite.add(name)
    old = data['method_wall.jsonl']
    kept = [r for r in old if arm_key(r) in terminal]
    if len(kept)!=len(old):
        data['method_wall.jsonl']=kept;rewrite.add('method_wall.jsonl')
        orphan_counts['method_wall.jsonl']=len(old)-len(kept)
    grouped = defaultdict(list)
    for row in data['routing.jsonl']:
        key = case_key(row)
        require(key in expected, 'Saved route outside original split')
        grouped[key].append(row)
    traces = {}
    attempted = {k[:3] for k in terminal}
    incomplete_routes = set()
    for key,case in expected.items():
        trace = validate_trace(grouped.get(key,[]),case,args)
        if trace is None:
            require(key not in attempted, f'Cannot recover original route for attempted case {key}; stop')
            if grouped.get(key):incomplete_routes.add(key)
        else:traces[key]=trace
    if incomplete_routes:
        data['routing.jsonl']=[r for r in data['routing.jsonl'] if case_key(r) not in incomplete_routes]
        rewrite.add('routing.jsonl')
    # Reconstruct query-only routing diagnostics from complete saved traces,
    # avoiding duplicate records after a crash between the two original writes.
    checks=[]
    for key,trace in traces.items():
        for i,(e,r) in enumerate(zip(expected[key]['events'],trace)):
            if e['kind']=='query':
                checks.append(dict(zip(META,key),event_index=i,kind='query',expected_tool=e['target_tool'],candidate_hit=int(e['target_tool'] in r['candidates']),shortlist_hit=int(e['target_tool'] in r['shortlist'])))
    data['routing_checks.jsonl']=checks;rewrite.add('routing_checks.jsonl')
    return terminal,traces,data,rewrite,orphan_counts,checks


def routing_summary(run,checks):
    groups=defaultdict(list)
    for r in checks:groups[r['dataset']].append(r)
    tmp=run/'routing_summary.csv.resume.tmp'
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['dataset','queries','candidate_recall','shortlist_recall']);writer.writeheader()
        for d,g in sorted(groups.items()):
            writer.writerow({'dataset':d,'queries':len(g),'candidate_recall':mean(r['candidate_hit'] for r in g),'shortlist_recall':mean(r['shortlist_hit'] for r in g)})
    os.replace(tmp,run/'routing_summary.csv')


def load_original(run):
    from . import run_phase2 as runner
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8-sig'))
    args=argparse.Namespace(**manifest['settings'])
    require(args.mem2act_root and not args.trigate_dataset and not args.smoke and not args.route_only, 'Only the original Mem2ActBench memory benchmark is supported')
    require(args.split=='heldout' and args.limit_per_dataset is None, 'Expected an unlimited held-out run')
    require(len(args.arms)==len(set(args.arms)) and args.repeats>=1, 'Invalid original arm/repeat settings')
    require(all(a in runner.ARMS for a in args.arms), 'Original arms unavailable')
    base=Path(runner.__file__).resolve().parent
    require(Path.cwd().resolve()==base.parents[1], 'Run from trigate_mcp_impl (original working directory)')
    for k in ('mem2act_root','mem2act_registry','trigate_dataset','output'):
        if getattr(args,k,None) is not None:setattr(args,k,Path(getattr(args,k)))
    sys.path.insert(0,str(base.parent))
    p1=importlib.import_module(args.phase1_module)
    hash_paths={'runner_sha256':Path(runner.__file__),'adapters_sha256':base/'adapters.py',
                'router_sha256':base/'orchestrator.py','index_sha256':base/'tool_index.py',
                'phase1_module_sha256':Path(p1.__file__), 'ek_engine_sha256':base.parents[1]/'trigate_ek'/'engine.py',
                'ek_adapter_sha256':base/'ek_adapter.py','ek_semantic_keys_sha256':base/'ek_semantic_keys.py','split_code_sha256':base/'ek_split.py'}
    for key,path in hash_paths.items():
        require(manifest.get(key) and runner.sha(path)==manifest[key], f'Source hash differs/missing: {key}; restore the original source before resuming')
    require(manifest['router_protocol']==runner.PROTOCOL, 'Router protocol mismatch')
    require(manifest['versions']==runner.installed_versions(), 'Recorded package versions differ; restore original environment')
    require(manifest['python']==platform.python_version(), 'Python version differs')
    cs,audit=runner.load_mem2act(args.mem2act_root,args.mem2act_registry)
    cases,split_info=runner.select_cases(cs,args.split,args.exclude_case_id)
    audit['evaluation_split']=split_info
    require(json.loads(json.dumps([audit],default=str))==manifest['datasets'], 'Dataset hashes, registry metadata or split changed')
    require([{'dataset':c['dataset'],'case_id':c['case_id']} for c in cases]==manifest['evaluated_cases'], 'Ordered case IDs changed')
    from dataclasses import asdict
    from .ek_adapter import effective_ek_config
    # JSON-normalize tuples before comparing to on-disk manifest.
    norm=lambda obj:json.loads(json.dumps(obj,default=str))
    require(norm(asdict(effective_ek_config(args)))==manifest['ek_config'], 'EK settings changed')
    if 'Structured-EKV' in args.arms:
        require(norm(asdict(effective_ek_config(args,True)))==manifest['structured_ekv_config'], 'EKV settings changed')
    return runner,manifest,args,cases,p1


async def continue_run(runner,run,args,cases,p1,client,terminal,traces,checks):
    indexes={}
    for rep in range(args.repeats):
        for idx,case in enumerate(cases):
            key=(case['dataset'],case['case_id'],rep)
            order=list(args.arms);random.Random(args.seed+rep*100003+idx).shuffle(order)
            remaining=[arm for arm in order if key+(arm,) not in terminal]
            if not remaining:continue
            trace=traces.get(key)
            if trace is None:
                digest=hashlib.sha256(runner.json_text(sorted(case['registry'],key=lambda t:t['name'])).encode('utf-8')).hexdigest()
                if digest not in indexes:
                    indexes[digest]=runner.ToolIndex(client,args.embedding_model,case['registry'])
                    runner.append(run/'routing_index.jsonl',indexes[digest].stats)
                router=runner.Router(client,indexes[digest],args.router_model,args.embedding_model,args.route_candidates,args.route_k,args.route_history)
                print(f'Routing {rep+1}/{args.repeats} {idx+1}/{len(cases)} {case["case_id"]}',flush=True)
                trace=runner.build_trace(router,[{'kind':e['kind'],'text':e['text']} for e in case['events']])
                require(len(trace)==len(case['events']), 'Router returned incomplete trace')
                for i,(e,r) in enumerate(zip(case['events'],trace)):
                    base=dict(zip(META,key),event_index=i,kind=e['kind'])
                    runner.append(run/'routing.jsonl',{**base,**r})
                    if e['kind']=='query':
                        check={**base,'expected_tool':e['target_tool'],'candidate_hit':int(e['target_tool'] in r['candidates']),'shortlist_hit':int(e['target_tool'] in r['shortlist'])}
                        checks.append(check);runner.append(run/'routing_checks.jsonl',check)
                traces[key]=trace
                routing_summary(run,checks)
            else:
                print(f'Reusing saved routing {rep+1}/{args.repeats} {idx+1}/{len(cases)} {case["case_id"]}',flush=True)
            for arm in remaining:
                print(f'{rep+1}/{args.repeats} {idx+1}/{len(cases)} {case["dataset"]} {case["case_id"]} {arm}',flush=True)
                start=perf_counter()
                try:
                    await runner.run_case(case,arm,rep,run,p1,client,args,trace)
                    terminal[key+(arm,)]= {'status':'complete'}
                except Exception as exc:
                    row=dict(zip(META,key),arm=arm,status='failed',error_type=type(exc).__name__)
                    runner.append(run/'cases.jsonl',row);terminal[key+(arm,)]=row
                    print(f'FAILED {arm}: {type(exc).__name__}',flush=True)
                    if not args.continue_on_error:raise
                finally:
                    runner.append(run/'method_wall.jsonl',dict(zip(META,key),arm=arm,wall_ms=runner.ms(start)))
                    try:runner.summarize(run)
                    except PermissionError as exc:print(f'WARNING: Summary export temporarily blocked: {exc}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--execute',action='store_true')
    cli=p.parse_args();run=cli.run.resolve()
    runner,manifest,args,cases,p1=load_original(run)
    terminal,traces,data,rewrite,orphans,checks=load_checkpoint(run,cases,args)
    total=len(cases)*len(args.arms)*args.repeats
    completed=sum(r['status']=='complete' for r in terminal.values());failed=len(terminal)-completed
    remaining=total-len(terminal)
    print(f'Original run: {run}\nCompleted: {completed} | Recorded failures: {failed} | Remaining: {remaining} / {total}\nSaved full routing traces: {len(traces)}\nUncommitted rows to archive: {orphans}',flush=True)
    if not cli.execute:
        print('Dry run: no writes, model calls or service calls. Add --execute to resume.',flush=True);return
    require(os.getenv('OPENAI_API_KEY','').startswith('sk-') and len(os.getenv('OPENAI_API_KEY',''))>=20,'Restore OPENAI_API_KEY in this PowerShell session')
    for k in (('NEO4J_URI','NEO4J_USER','NEO4J_PASSWORD') if 'Graphiti' in args.arms else ()) + (('MEMOS_URL',) if 'MemOS' in args.arms else ()):
        require(bool(os.getenv(k)),f'Missing service environment variable: {k}')
    from openai import OpenAI
    lock=run/'resume.lock'
    try:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    except FileExistsError:
        raise RuntimeError('resume.lock exists. Verify no resume process is running before manually removing this stale lock.')
    try:
        with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
        # Re-read under lock; original runner does not honor this lock. Operator
        # MUST confirm that original process has exited before starting.
        terminal,traces,data,rewrite,orphans,checks=load_checkpoint(run,cases,args)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=run/'resume_backups'/stamp;backup.mkdir(parents=True)
        for name in (*LOGS,'manifest.json','summary.csv','queries.csv','routing_summary.csv'):
            if (run/name).exists():shutil.copy2(run/name,backup/name)
        print(f'Original logs backed up: {backup}',flush=True)
        # Archived files preserve aborted work and costs for later audit.
        for name in rewrite:atomic_rows(run/name,data[name])
        routing_summary(run,checks)
        session={'started_utc':stamp,'backup':str(backup),'completed_before':sum(r['status']=='complete' for r in terminal.values()),'failed_before':sum(r['status']=='failed' for r in terminal.values()),'orphan_rows_archived':orphans,'resume_module_sha256':runner.sha(__file__),'original_config_unchanged':True,'note':'Interrupted arm restarts with fresh isolated memory. Recorded attempts (including failures) are not rerun. Complete saved routes are replayed. Registry index may be rebuilt after restart; aborted API costs are not included in successful-case summary.'}
        manifest.setdefault('resume_sessions',[]).append(session);manifest['status']='running';manifest.pop('error_type',None);atomic_json(run/'manifest.json',manifest)
        try:
            with OpenAI() as client:
                asyncio.run(continue_run(runner,run,args,cases,p1,client,terminal,traces,checks))
            rows,_=read_rows(run/'cases.jsonl')
            n=sum(r['status']=='failed' for r in rows)
            require(len(rows)==total and len({arm_key(r) for r in rows})==total,'Missing or duplicate terminal attempts after resume')
            manifest['failures']=n;manifest['status']='complete' if n==0 else 'incomplete'
            try:runner.summarize(run)
            except PermissionError as exc:print(f'WARNING: final CSV export blocked: {exc}; raw logs preserved',flush=True)
        except BaseException as exc:
            manifest['status']='failed';manifest['error_type']=type(exc).__name__;raise
        finally:
            session['ended_utc']=datetime.now(timezone.utc).isoformat();atomic_json(run/'manifest.json',manifest)
            print(f'Results: {run}',flush=True)
    finally:
        lock.unlink(missing_ok=True)
    if manifest['status']!='complete':sys.exit(2)


if __name__=='__main__':main()
