"""Shared frozen catalog index. Batch embedding, no answer labels or future queries."""
from __future__ import annotations
import hashlib
import json
import math
import re
from time import perf_counter
from typing import Any, Iterable


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)


def compact(tool):
    # Preserve exact identifier; readable words aid matching CamelCase names.
    name = tool['name']
    human = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', name).replace('_', ' ')
    fields = tool['inputSchema'].get('properties', {})
    return {'name': name, 'description': ' '.join(str(tool.get('description') or '').split())[:480],
            'parameters': [{'name': k, 'description': ' '.join(str(v.get('description', '')).split())[:100] if isinstance(v, dict) else ''}
                           for k, v in list(fields.items())[:30]], 'search_name': human}


def unit(vector):
    n = math.sqrt(sum(float(x) * float(x) for x in vector))
    if not n or not math.isfinite(n):
        raise ValueError('Invalid embedding norm')
    return tuple(float(x)/n for x in vector)


def embed_batch(client, model, texts, batch_size=128):
    vectors, count, tokens, known = [], 0, 0, True
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset+batch_size]
        response = client.embeddings.create(model=model, input=batch)
        rows = sorted(response.data, key=lambda d: d.index)
        if [d.index for d in rows] != list(range(len(batch))):
            raise ValueError('Embedding response indices do not match input')
        vectors.extend(unit(d.embedding) for d in rows)
        used = getattr(getattr(response, 'usage', None), 'total_tokens', None)
        if isinstance(used, int): tokens += used
        else: known = False
        count += 1
    return vectors, count, tokens if known else None


def cosine(a, b):
    if len(a) != len(b): raise ValueError('Embedding dimension mismatch')
    return sum(x*y for x, y in zip(a, b))


class ToolIndex:
    def __init__(self, client, model, registry: Iterable[dict[str, Any]]):
        start = perf_counter()
        ordered = sorted(registry, key=lambda x: x['name'])
        if not ordered or len({t['name'] for t in ordered}) != len(ordered):
            raise ValueError('Catalog must have unique nonempty tool identifiers')
        self.catalog = [compact(t) for t in ordered]
        self.by_name = {t['name']: t for t in self.catalog}
        self.digest = hashlib.sha256(json_text(ordered).encode('utf-8')).hexdigest()
        self.vectors, calls, tokens = embed_batch(client, model, [json_text(t) for t in self.catalog])
        self.stats = {'registry_sha256': self.digest, 'tool_count': len(ordered),
                      'embedding_model': model, 'index_build_ms': (perf_counter()-start)*1000,
                      'index_embedding_calls': calls, 'index_embedding_tokens': tokens,
                      'index_vector_payload_bytes_float32_equivalent': sum(len(v)*4 for v in self.vectors)}

    def candidates(self, vectors, count):
        # Current message dominates; recent context can rescue elliptical references.
        scored = []
        for t, v in zip(self.catalog, self.vectors):
            score = cosine(vectors[0], v)
            if len(vectors) > 1:
                score = max(score, 0.75*cosine(vectors[1], v)+0.25*score)
            scored.append((score, t['name']))
        return [name for _,name in sorted(scored, key=lambda pair:(-pair[0], pair[1]))[:count]]
