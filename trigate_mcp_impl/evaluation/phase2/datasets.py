"""Phase 2A data normalization. No labels are supplied to the predictor."""
from __future__ import annotations
import hashlib, json
from collections import defaultdict
from copy import deepcopy
from jsonschema.exceptions import ValidationError
from pathlib import Path
from jsonschema import Draft202012Validator


def dump(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str, allow_nan=False)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_schema(schema):
    """Convert ToolACE/Python type aliases only in schema positions.

    Preserve constraints, property names, defaults and enum literals exactly.
    Do not infer constraints from prose or coerce gold arguments.
    """
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        raise ValueError('Expected a JSON Schema object or boolean')
    result = deepcopy(schema)
    aliases = {'dict': 'object', 'int': 'integer', 'float': 'number',
               'list': 'array', 'str': 'string', 'bool': 'boolean'}
    typ = result.get('type')
    if isinstance(typ, str):
        result['type'] = aliases.get(typ, typ)
    elif isinstance(typ, list):
        result['type'] = [aliases.get(t, t) for t in typ]
    for key in ('properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas'):
        if isinstance(result.get(key), dict):
            result[key] = {name: normalize_schema(sub) for name, sub in result[key].items()}
    for key in ('items', 'additionalProperties', 'unevaluatedProperties', 'unevaluatedItems',
                'propertyNames', 'contains', 'not', 'if', 'then', 'else', 'additionalItems'):
        if isinstance(result.get(key), (dict, bool)):
            result[key] = normalize_schema(result[key])
    for key in ('allOf', 'anyOf', 'oneOf', 'prefixItems'):
        if isinstance(result.get(key), list):
            result[key] = [normalize_schema(sub) for sub in result[key]]
    return result


def normalize_tool(raw):
    if raw.get('type') == 'function' and isinstance(raw.get('function'), dict):
        raw = raw['function']
    name = raw.get('name')
    schema = raw.get('inputSchema', raw.get('parameters', raw.get('input_schema')))
    if not isinstance(name, str) or not name or not isinstance(schema, dict):
        raise ValueError(f'Unrecognized tool schema: keys={list(raw)}; supply a normalized registry')
    schema = normalize_schema(schema)
    if not isinstance(schema, dict) or schema.get('type') != 'object' or not isinstance(schema.get('properties'), dict):
        raise ValueError(f'Tool {name} has no standard object input schema')
    Draft202012Validator.check_schema(schema)
    result = {'name':name, 'description':raw.get('description') or '', 'inputSchema':schema}
    if 'keys' in raw: result['keys'] = raw['keys']
    return result


def registry_from(raw_tools):
    registry = {}
    for raw in raw_tools:
        t = normalize_tool(raw)
        n = t['name']
        if n in registry and dump(registry[n]) != dump(t):
            raise ValueError(f'Conflicting schemas for {n}; freeze a curated independent registry')
        registry[n] = t
    if not registry: raise ValueError('Empty tool registry')
    return [registry[n] for n in sorted(registry)]


def mem2act_catalog(raw_tools):
    """Assign stable aliases to genuinely distinct same-name tool variants.

    The registry is frozen across all cases. No per-query candidate filtering.
    Returns catalog and mapping from original normalized schema identity to name.
    """
    by_name = defaultdict(dict)
    for raw in raw_tools:
        t = normalize_tool(raw)
        by_name[t['name']][dump(t)] = t
    if not by_name:
        raise ValueError('Empty tool registry')
    used = set(by_name)
    catalog, mapping, collisions = [], {}, {}
    for name, variants in sorted(by_name.items()):
        if len(variants) > 1:
            collisions[name] = []
        for identity, tool in sorted(variants.items()):
            alias = name
            if len(variants) > 1:
                digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()
                alias = f'{name}__{digest[:12]}'
                if alias in used:
                    raise ValueError(f'Conflicting generated alias: {alias}')
                used.add(alias)
                collisions[name].append(alias)
            mapping[identity] = alias
            catalog.append({**tool, 'name': alias})
    return sorted(catalog, key=lambda t: t['name']), mapping, collisions


def read_registry(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(data, dict): data = data['tools']
    return registry_from(data)


def validate_case(case):
    by_name = {t['name']: t for t in case['registry']}
    if not case['events'] or not any(e['kind']=='query' for e in case['events']):
        raise ValueError(f"No query: {case['case_id']}")
    for e in case['events']:
        if e['kind'] not in ('message','query') or not isinstance(e['text'],str) or not e['text'].strip():
            raise ValueError('Invalid event')
        if e['kind']=='query':
            if e['target_tool'] not in by_name or not isinstance(e['gold'],dict): raise ValueError('Invalid label')
            if e['expected_action'] not in ('call','clarify'): raise ValueError('Invalid action label')
            if e['expected_action']=='call':
                Draft202012Validator(by_name[e['target_tool']]['inputSchema']).validate(e['gold'])
    return case


def load_mem2act(root, registry_path=None):
    root = Path(root)
    if (root/'Mem2ACTBench_small').is_dir(): root = root/'Mem2ACTBench_small'
    hp, qp = root/'Mem2ACT_conversation.jsonl', root/'qa_dataset.jsonl'
    history, qa = read_jsonl(hp), read_jsonl(qp)
    aliases = defaultdict(set)
    for i,h in enumerate(history):
        ids = [h.get('session_id'), *(h.get('original_conversation_ids') or [])]
        ids += [t.get('source_id') for t in h['turns']]
        for k in ids:
            if isinstance(k,str) and k: aliases[k].add(i)
    # Fixed public schema catalog shared by ALL cases, never a target-only registry.
    # Prefer an independently curated registry for a final evaluation.
    if registry_path:
        raw_catalog = json.loads(Path(registry_path).read_text(encoding='utf-8-sig'))
        if isinstance(raw_catalog, dict): raw_catalog = raw_catalog['tools']
    else:
        raw_catalog = [q['target_tool_schema'] for q in qa]
    catalog, name_map, collisions = mem2act_catalog(raw_catalog)
    cases, rejected = [], []
    for q in qa:
        try:
            ids = q['source_conversation_ids']
            if not ids or any(len(aliases[x]) != 1 for x in ids): raise ValueError('Unresolved/ambiguous source linkage')
            # Source-linked sessions, in original dataset order, as described by the release.
            indices = sorted({next(iter(aliases[x])) for x in ids})
            events = []
            for i in indices:
                for turn in history[i]['turns']:
                    # Identical user-only history for all arms; Phase 1 W-Key's extractor is user-only.
                    if turn['role']=='user' and isinstance(turn.get('content'), str) and turn['content'].strip():
                        events.append({'kind':'message','text':turn['content']})
            if not events: raise ValueError('No usable user messages')
            target = normalize_tool(q['target_tool_schema'])
            if q['tool_call']['name'] != target['name']:
                raise ValueError('Gold tool name differs from target schema name')
            alias = name_map.get(dump(target))
            if alias is None:
                raise ValueError('Target schema not found in fixed registry')
            gold=q['tool_call']['arguments']
            if isinstance(gold,str): gold=json.loads(gold)
            events.append({'kind':'query','text':q['query'],'target_tool':alias,'gold':gold,'expected_action':'call'})
            cases.append(validate_case({'dataset':'Mem2ActBench','case_id':q['qa_id'],'registry':catalog,'events':events}))
        except ValidationError as exc:
            rejected.append({'case_id':q.get('qa_id'), 'error':'ValidationError',
                'reason': 'Released gold arguments violate the normalized schema',
                'schema_keyword':str(exc.validator), 'argument_path':list(exc.absolute_path)})
        except (KeyError,TypeError,ValueError,IndexError) as exc:
            rejected.append({'case_id':q.get('qa_id'), 'error':type(exc).__name__, 'reason':str(exc)[:300]})
        except Exception as exc:
            # Includes validation errors. Audit and stop by default instead of silently dropping examples.
            rejected.append({'case_id':q.get('qa_id'), 'error':type(exc).__name__})
    return cases, {'dataset':'Mem2ActBench','source_rows':len(qa),'history_rows':len(history),'usable':len(cases), 'rejected':rejected,
        'registry_source':'independent_file' if registry_path else 'fixed_catalog_from_all_released_target_schemas',
        'history_protocol':'source-linked complete sessions; user messages only', 'tool_count':len(catalog),
        'schema_normalization':'Python type aliases converted recursively; original argument values and constraints preserved',
        'tool_name_aliases':collisions,
        'sha256':{hp.name:sha(hp),qp.name:sha(qp),**({'registry':sha(registry_path)} if registry_path else {})}}


def load_trigate(path):
    cases=[]
    for row in read_jsonl(path):
        case={**row,'dataset':'TriGateBench_DEV_SMOKE' if row.get('dataset')=='TriGateBench_DEV_SMOKE' else 'TriGateBench','registry':registry_from(row['registry'])}
        cases.append(validate_case(case))
    if len({c['case_id'] for c in cases})!=len(cases): raise ValueError('Duplicate TriGateBench IDs')
    return cases, {'dataset':'TriGateBench_DEV_SMOKE' if cases and all(c['dataset']=='TriGateBench_DEV_SMOKE' for c in cases) else 'TriGateBench','usable':len(cases),'sha256':sha(path),'rejected':[]}
