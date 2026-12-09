"""Phase 1A: audit released benchmark files and optionally smoke-test Mem0 OSS.

This is not a comparative benchmark. No benchmark answer labels are used to
construct memory or prompts. Only synthetic text is sent to the API in --mem0.
"""
import argparse
from datetime import datetime, timezone
from getpass import getpass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from uuid import uuid4


def structure(value, depth=0):
    if depth >= 3:
        return type(value).__name__
    if isinstance(value, dict):
        return {k: structure(v, depth + 1) for k, v in list(value.items())[:40]}
    if isinstance(value, list):
        return [structure(value[0], depth + 1)] if value else []
    return type(value).__name__


def inspect_jsonl(path):
    digest = hashlib.sha256()
    count = 0
    first = None
    with path.open('rb') as source:
        for line_number, raw in enumerate(source, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'Invalid JSONL at {path}:{line_number}; check clone/LFS files') from exc
            if count == 0:
                first = structure(row)
            count += 1
    if not count:
        raise ValueError(f'Empty dataset: {path}')
    return {'path': str(path), 'records': count, 'sha256': digest.hexdigest(),
            'first_record_structure': first}


def audit(repo):
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    folder = repo / 'Mem2ACTBench_small'
    return {'repository_revision': revision, 'subset': folder.name,
            'files': {name: inspect_jsonl(folder / name) for name in
                      ('Mem2ACT_conversation.jsonl', 'qa_dataset.jsonl')}}


def smoke(run_dir, llm_model, embedding_model):
    from mem0 import Memory
    if not os.getenv('OPENAI_API_KEY'):
        key = getpass('OpenAI API key (hidden): ').strip()
        if not key:
            raise ValueError('An OpenAI API key is required for this smoke test.')
        os.environ['OPENAI_API_KEY'] = key
    config = {
        'llm': {'provider': 'openai', 'config': {'model': llm_model}},
        'embedder': {'provider': 'openai', 'config': {'model': embedding_model}},
        'vector_store': {'provider': 'qdrant', 'config': {
            'collection_name': 'trigate_preflight', 'path': str(run_dir / 'qdrant')}},
        'history_db_path': str(run_dir / 'history.db'),
    }
    mem = Memory.from_config(config)
    uid = f'preflight_{uuid4().hex}'
    statements = ['I am planning a trip to Paris.', 'There are five travelers.',
                  'Actually, make it three travelers.', 'I prefer economy class.',
                  'I watched a movie yesterday.']
    writes = []
    try:
        for msg in statements:
            start = perf_counter()
            result = mem.add([{'role': 'user', 'content': msg}], user_id=uid)
            writes.append({'input': msg, 'latency_ms': (perf_counter() - start)*1000,
                           'response': result})
        query = 'Find flights for my upcoming trip.'
        start = perf_counter()
        result = mem.search(query, filters={'user_id': uid}, top_k=10)
        retrieval = {'query': query, 'latency_ms': (perf_counter() - start)*1000,
                     'response': result}
        return {'mem0ai_version': version('mem0ai'), 'config': config,
                'synthetic_user_id': uid, 'writes': writes, 'retrieval': retrieval}
    finally:
        close = getattr(mem, 'close', None)
        if callable(close):
            close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True, help='Cloned Mem2ActBench repository')
    p.add_argument('--mem0', action='store_true', help='Run optional billable synthetic Mem0 smoke test')
    p.add_argument('--llm-model', default='gpt-4.1-mini')
    p.add_argument('--embedding-model', default='text-embedding-3-small',
                   choices=['text-embedding-3-small'])
    p.add_argument('--output', type=Path, default=Path('results/phase1/preflight'))
    args = p.parse_args()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    run_dir = (args.output / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {'run_id': run_id, 'python': platform.python_version(),
              'kind': 'preflight_not_benchmark', 'dataset': audit(args.dataset_root.resolve())}
    path = run_dir / 'preflight.json'
    def save():
        path.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    save()
    print(json.dumps(report, indent=2, default=str))
    if args.mem0:
        report['mem0_smoke'] = smoke(run_dir, args.llm_model, args.embedding_model)
        save()
        print(json.dumps(report['mem0_smoke'], indent=2, default=str))
    print(f'\nPreflight report: {path}')


if __name__ == '__main__':
    main()
