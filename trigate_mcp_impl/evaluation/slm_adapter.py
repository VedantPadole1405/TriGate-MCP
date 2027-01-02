"""Phase 2 adapter for an explicitly wired, existing TriGate-SLM backend.
No replacement extractor, no hidden API fallback, no reader in this adapter.
"""
from __future__ import annotations
import importlib
import inspect
from collections.abc import Mapping

ARM = 'TriGate-SLM'
USAGE = ('internal_input_tokens', 'internal_output_tokens', 'internal_model_calls')
SNAPSHOT = ('stored_records', 'serialized_records_bytes', 'embedding_calls', 'embedding_tokens')


async def maybe(value):
    return await value if inspect.isawaitable(value) else value


def check_zero_usage(info):
    if not isinstance(info, Mapping):
        raise TypeError('Backend must report measured generative usage; not None')
    for key in USAGE:
        if type(info.get(key)) is not int or info[key] != 0:
            raise RuntimeError(f'SLM memory path must report zero {key}; got {info.get(key)!r}')
    return dict(info)


def load_factory(spec):
    module, sep, name = spec.partition(':')
    if not sep or not module or not name:
        raise ValueError('--backend must be module:function')
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError('Backend factory is not callable')
    return factory


class SLMAdapter:
    """Fresh state per case. Encoders may be shared, case memories may not.

    Backend methods: set_tools(tools), add(msg, now) -> measured usage dict,
    retrieve(query, now) -> (reader_context, measured usage dict), snapshot(),
    close(). set_tools is synchronous (as required by the Phase 2 runner).
    All other methods may be synchronous or asynchronous.
    """
    def __init__(self, backend, catalog):
        self.backend = backend
        self.catalog = tuple(catalog)
        self.catalog_names = {tool.name for tool in self.catalog}
        self.last_audit = {}
        for method in ('set_tools', 'add', 'retrieve', 'snapshot', 'close'):
            if not callable(getattr(backend, method, None)):
                raise TypeError(f'SLM backend lacks {method}()')

    def set_tools(self, tools):
        tools = list(tools)
        if not {t.name for t in tools} <= self.catalog_names:
            raise ValueError('Shortlist contains a tool outside the frozen catalog')
        result = self.backend.set_tools(tools)
        if inspect.isawaitable(result):
            if inspect.iscoroutine(result):
                result.close()
            raise TypeError('set_tools must be synchronous')

    def _audit(self):
        audit = getattr(self.backend, 'last_audit', {})
        if not isinstance(audit, Mapping):
            raise TypeError('last_audit must be a dictionary')
        self.last_audit = dict(audit)

    async def add(self, msg, now):
        info = check_zero_usage(await maybe(self.backend.add(msg, now)))
        self._audit()
        return info

    async def retrieve(self, query, now):
        result = await maybe(self.backend.retrieve(query, now))
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError('retrieve must return (reader_context, measured_usage)')
        context, usage = result
        # The existing runner counts internal LLM usage on writes only.
        # Require zero query-side memory LLM calls too; the common reader is separate.
        check_zero_usage(usage)
        if not isinstance(context, (dict, list, str)):
            raise TypeError('Context must be a JSON-compatible dict/list/string')
        self._audit()
        return context

    async def snapshot(self):
        snap = await maybe(self.backend.snapshot())
        if not isinstance(snap, Mapping):
            raise TypeError('snapshot must be a mapping')
        for key in SNAPSHOT:
            if key not in snap:
                raise ValueError(f'Missing snapshot metric: {key}')
            if snap[key] is not None and (type(snap[key]) is not int or snap[key] < 0):
                raise ValueError(f'Invalid snapshot metric {key}: {snap[key]!r}')
        # Null means unavailable, never zero by assumption.
        return dict(snap)

    async def close(self):
        await maybe(self.backend.close())


async def create_slm(factory, args, tools, path):
    # No OpenAI client, reader, gold answers, case object or target tool supplied.
    # Use full catalog for schema governance; set_tools controls per-event routing.
    backend = await maybe(factory(full_catalog=tuple(tools), path=path,
                                  top_k=args.top_k, ig_threshold=args.ig_threshold))
    return SLMAdapter(backend, tools)
