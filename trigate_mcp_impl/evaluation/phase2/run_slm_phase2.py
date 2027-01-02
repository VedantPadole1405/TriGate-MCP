"""Replay an archived Phase 2 run for TriGate-SLM only, using its original scorer.
Requires an actual v3 bridge factory. Dry run unless --execute is supplied.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import importlib
import inspect
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from .slm_adapter import ARM, create_slm, load_factory

KEY = ('dataset', 'case_id', 'repeat')
META = (*KEY, 'event_index', 'kind')
ROUTE_FIELDS = ('shortlist', 'candidates', 'routing_ms', 'router_input_tokens',
                'router_output_tokens', 'router_llm_calls', 'router_embedding_calls',
                'router_embedding_tokens', 'routing_fallback')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def key(row):
    return tuple(row[k] for k in KEY)


def build_plan(cases, routes):
    by_case = {}
    for case in cases:
        ck = (case['dataset'], case['case_id'])
        if ck in by_case:
            raise ValueError(f'Duplicate loaded case: {ck}')
        by_case[ck] = case
    groups = defaultdict(list)
    for row in routes:
        if row['dataset'] == 'Mem2ActBench':
            groups[key(row)].append(row)
    if not groups:
        raise ValueError('No Mem2ActBench routing traces')
    plan = []
    for k, rows in groups.items():
        case = by_case.get(k[:2])
        if case is None:
            raise ValueError(f'Baseline case not found in loaded dataset: {k}')
        rows.sort(key=lambda x: x['event_index'])
        if [r['event_index'] for r in rows] != list(range(len(case['events']))):
            raise ValueError(f'Missing/duplicate events: {k}')
        catalog = {t['name'] for t in case['registry']}
        trace = []
        for event, row in zip(case['events'], rows):
            if event['kind'] != row['kind'] or any(f not in row for f in ROUTE_FIELDS):
                raise ValueError(f'Incompatible routing trace: {k}')
            if not set(row['shortlist']) <= catalog or not set(row['candidates']) <= catalog:
                raise ValueError(f'Unknown tools in saved trace: {k}')
            if len(set(row['shortlist'])) != len(row['shortlist']):
                raise ValueError(f'Duplicate shortlist entries: {k}')
            # Strip dataset metadata and anything outside original router fields.
            trace.append({f: row[f] for f in ROUTE_FIELDS})
        plan.append((case, k[2], trace))
    return plan


def validate_gold(plan, old_queries):
    """Offline integrity check only; old predictions/gold never reach backend."""
    expected = {}
    for case, rep, trace in plan:
        for i, event in enumerate(case['events']):
            if event['kind'] == 'query':
                expected[(case['dataset'], case['case_id'], rep, i)] = (
                    event['target_tool'], event['expected_action'], event['gold'])
    seen = set()
    for row in old_queries:
        k = (*key(row), row['event_index'])
        if k not in expected:
            continue
        actual = (row['expected_tool'], row['expected_action'], row['gold_arguments'])
        if actual != expected[k]:
            raise ValueError(f'Baseline query labels differ: {k}')
        seen.add(k)
    if seen != set(expected):
        raise ValueError(f'Baseline query coverage missing for {len(set(expected)-seen)} queries')


def verify_code(manifest, runner, p1):
    folder = Path(runner.__file__).resolve().parent
    required = {'runner_sha256': runner.__file__, 'adapters_sha256': folder/'adapters.py',
                'router_sha256': folder/'orchestrator.py', 'index_sha256': folder/'tool_index.py',
                'phase1_module_sha256': p1.__file__}
    for field, path in required.items():
        if not manifest.get(field) or sha(path) != manifest[field]:
            raise RuntimeError(f'{field} missing or changed. Use archived baseline source: {path}')


def reader_error_details(error):
    body = error.body if isinstance(error.body, dict) else {}
    message = body.get('message')
    if isinstance(message, str):
        message = re.sub(r'sk-[A-Za-z0-9_*-]+', '[redacted]', message)
        message = ' '.join(message.split())[:500]
    else:
        message = None
    return {
        'http_status': error.status_code,
        'reader_host': error.request.url.host,
        'request_path': error.request.url.path,
        'client_request_id': error.request.headers.get('x-client-request-id'),
        'request_id': error.request_id,
        'api_error_type': error.type,
        'api_error_code': error.code,
        'api_error_param': error.param,
        'api_error_message': message,
        'response_content_type': error.response.headers.get('content-type'),
        'response_content_length': error.response.headers.get('content-length'),
        'response_server': error.response.headers.get('server'),
        'cloudflare_ray': error.response.headers.get('cf-ray'),
        'request_bytes': len(error.request.content),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run', type=Path, required=True)
    p.add_argument('--mem2act-root', type=Path, required=True)
    p.add_argument('--mem2act-registry', type=Path)
    p.add_argument('--backend', help='Actual v3 bridge: package.module:factory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, help='Development smoke only; first N baseline case/repeats')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--check-reader', action='store_true',
                      help='Check model access and send one small request with the archived reader')
    p.add_argument('--reader-model', default=None,
                   help='Override archived reader model only')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    base = args.baseline_run.resolve()
    manifest = read_json(base/'manifest.json')
    settings = dict(manifest['settings'])
    if args.reader_model:
        settings['model'] = args.reader_model
    # Locate the exact archived baseline runner.
    expected_hash = manifest.get("runner_sha256")

    if not expected_hash:
        raise RuntimeError("Baseline runner hash missing")

    folder = Path(__file__).resolve().parent

    matches = [
        f for f in sorted(folder.glob("*.py"))
        if f.stem.isidentifier()
        and f.resolve() != Path(__file__).resolve()
        and sha(f) == expected_hash
    ]

    if not matches:
        print("Expected runner SHA256:", expected_hash)
        for f in sorted(folder.glob("run*.py")):
            print(f.name, sha(f))
        raise RuntimeError("Exact baseline runner not found")

    runner = importlib.import_module(
        f"{__package__}.{matches[0].stem}"
    )

    print("Matched baseline runner:", runner.__file__)

    from .datasets import load_mem2act
    # Same loader, registry and source paths as the saved run. An explicit
    # registry is mandatory if the original run used a non-default registry.
    if settings.get('mem2act_registry') and args.mem2act_registry is None:
        p.error('Original run used --mem2act-registry; supply its frozen copy')
    cases, audit = load_mem2act(args.mem2act_root, args.mem2act_registry)
    old_audits = [x for x in manifest['datasets'] if x.get('dataset') == 'Mem2ActBench']
    if len(old_audits) != 1:
        raise RuntimeError('Missing unique Mem2ActBench baseline dataset audit')
    for field in ('source_rows', 'history_rows', 'usable', 'rejected', 'registry_source', 'sha256'):
        if field in old_audits[0] and audit.get(field) != old_audits[0][field]:
            raise RuntimeError(f'Dataset audit mismatch: {field}')
    routes = read_rows(base/'routing.jsonl')
    plan = build_plan(cases, routes)
    if args.limit is not None:
        plan = plan[:args.limit]
    validate_gold(plan, read_rows(base/'queries.jsonl'))
    # Verify the common reader/scorer and router code before reporting a valid dry run.
    sys.path.insert(0, str(Path(runner.__file__).resolve().parents[1]))
    p1 = importlib.import_module(settings['phase1_module'])
    verify_code(manifest, runner, p1)
    if tuple(inspect.signature(runner.run_case).parameters) != ('case','arm','rep','run','p1','client','args','trace'):
        raise RuntimeError('Unsupported archived run_case signature')
    print(f'Plan: {len(plan)} case/repeats × 1 arm ({ARM})')
    print('Reader:', settings.get('model'), '| routing: saved baseline traces; no new router calls')
    if not (args.execute or args.check_reader):
        print('Dry run: no models or services called.')
        return
    from openai import APIStatusError, OpenAI
    if args.check_reader:
        with OpenAI(timeout=30.0, max_retries=0) as reader_client:
            model_client = reader_client.with_options(default_headers={'X-Client-Request-Id': uuid4().hex})
            try:
                model = model_client.models.retrieve(settings['model'])
                print(f'Model lookup accepted: {model.id}', flush=True)
            except APIStatusError as exc:
                print(f'Model lookup failed: {json.dumps(reader_error_details(exc))}', flush=True)
            completion_client = reader_client.with_options(default_headers={'X-Client-Request-Id': uuid4().hex})
            try:
                runner.read(completion_client, settings['model'], (), 'Return a JSON clarification.', {})
            except APIStatusError as exc:
                p.exit(1, f'Reader request failed: {json.dumps(reader_error_details(exc))}\n')
        print(f'Reader accepted a test request with {settings["model"]} and the archived JSON mode.')
        return
    if not args.backend:
        p.error('--execute requires --backend with your real v3 bridge')
    if args.output.resolve() == base or base in args.output.resolve().parents:
        p.error('Use a separate output directory, not the baseline run')
    factory = load_factory(args.backend)
    reader_client = OpenAI()
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    opts = SimpleNamespace(**settings)
    opts.arms = [ARM]
    opts.output = run
    opts.mem2act_root = args.mem2act_root
    opts.mem2act_registry = args.mem2act_registry
    opts.audit = True
    new_manifest = {**manifest, 'status': 'running', 'settings': vars(opts),
                    'baseline_run': str(base), 'baseline_manifest_sha256': sha(base/'manifest.json'),
                    'baseline_routing_sha256': sha(base/'routing.jsonl'),
                    'slm_factory': args.backend, 'slm_factory_sha256': sha(inspect.getfile(factory)),
                    'slm_adapter_sha256': sha(Path(__file__).with_name('slm_adapter.py')),
                    'slm_replay_sha256': sha(__file__), 'routing_replayed': True,
                    'evaluated_cases': [{'dataset': c['dataset'], 'case_id': c['case_id'], 'repeat': r} for c,r,_ in plan],
                    'smoke_only': args.limit is not None,
                    'notes': [*manifest.get('notes', []), 'SLM-only replay; original shared route costs attributed, not incurred again. Mem2ActBench offline scoring.']}
    write_json(run/'manifest.json', new_manifest)
    original_create = runner.create
    async def create(arm, p1, client, args, tools, path):
        if arm != ARM:
            raise ValueError('SLM-only launcher refuses other arms')
        return await create_slm(factory, args, tools, path)
    runner.create = create
    failures = 0
    async def execute():
        nonlocal failures
        for i, (case, rep, trace) in enumerate(plan, 1):
            print(f'{i}/{len(plan)} {case["case_id"]} {ARM}', flush=True)
            for j, (event, row) in enumerate(zip(case['events'], trace)):
                runner.append(run/'routing.jsonl', {'dataset': case['dataset'], 'case_id': case['case_id'], 'repeat': rep,
                              'event_index': j, 'kind': event['kind'], **row})
            try:
                await runner.run_case(case, ARM, rep, run, p1, reader_client, opts, trace)
            except Exception as exc:
                failures += 1
                details = reader_error_details(exc) if isinstance(exc, APIStatusError) else {}
                runner.append(run/'cases.jsonl', {'dataset': case['dataset'], 'case_id': case['case_id'], 'repeat': rep,
                              'arm': ARM, 'status': 'failed', 'error_type': type(exc).__name__, **details})
                error_summary = json.dumps(details) if details else str(exc)
                print(f'FAILED {case["case_id"]}: {type(exc).__name__}: {error_summary}', flush=True)
                # Do not spend hundreds of reader calls if the adapter is broken.
                raise
            finally:
                runner.summarize(run)
    try:
        asyncio.run(execute())
        new_manifest['status'] = 'complete'
    except APIStatusError:
        new_manifest['status'] = 'incomplete'
        raise SystemExit(1) from None
    except BaseException:
        new_manifest['status'] = 'incomplete'
        raise
    finally:
        runner.create = original_create
        new_manifest['failures'] = failures
        write_json(run/'manifest.json', new_manifest)
        reader_client.close()
        print('Results:', run)


if __name__ == '__main__':
    main()
