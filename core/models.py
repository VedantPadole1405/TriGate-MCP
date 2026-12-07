"""Shared model types and canonical tool schemas."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping
from copy import deepcopy
from math import isfinite
import json
from jsonschema import Draft202012Validator, FormatChecker

DAY = 86400.0
LEVEL = {'persistent': 0, 'session': 1, 'task': 2}
MISSING = object()


def text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class Scope:
    user: str
    account: str | None  # None = explicitly account-independent; host must permit it
    level: str
    identifier: str = ''

    def __post_init__(self):
        if not self.user or self.level not in LEVEL:
            raise ValueError('Invalid scope')
        if self.level != 'persistent' and not self.identifier:
            raise ValueError('Session/task scope requires identifier')
        if self.level == 'persistent' and self.identifier:
            raise ValueError('Persistent scope identifier must be empty')


@dataclass(frozen=True)
class Context:
    user: str
    account: str
    session: str
    task: str

    def matches(self, s: Scope) -> bool:
        return (s.user == self.user and (s.account is None or s.account == self.account)
                and (s.level == 'persistent' or
                     (s.level == 'session' and s.identifier == self.session) or
                     (s.level == 'task' and s.identifier == self.task)))

    def owns(self, s: Scope) -> bool:
        return s.user == self.user and s.account in (None, self.account)


@dataclass(frozen=True)
class Memory:
    key: str
    value: Any
    scope: Scope
    timestamp: float
    confidence: float
    source: str
    active: bool = True
    expires_at: float = float('inf')

    def __post_init__(self):
        if not self.key or not self.source or not 0 <= self.confidence <= 1:
            raise ValueError('Invalid memory key/source/confidence')
        if not isfinite(self.timestamp) or self.expires_at != self.expires_at:
            raise ValueError('Invalid timestamp/expiry')
        text(self.value)  # JSON-compatible only

    @property
    def identity(self):
        return (self.key, self.scope)

    @property
    def semantic_text(self):
        return f'{self.key.replace("_", " ")}: {text(self.value)}'


@dataclass(frozen=True)
class Candidate:
    memory: Memory
    # Set by trusted host, not an unchecked LLM response.
    evidence: str = 'new'  # new | correction | verified | ambiguous
    durable_intent: bool = False

    def __post_init__(self):
        if self.evidence not in {'new','correction','verified','ambiguous'}:
            raise ValueError('Invalid evidence')


@dataclass(frozen=True)
class Field:
    name: str
    key: str  # canonical semantic key, explicitly mapped across tools
    description: str
    schema: Mapping[str, Any]
    sources: frozenset[str] = frozenset({'user', 'provider'})
    contextual: bool = False

    @property
    def semantic_text(self):
        return f'{self.key.replace("_", " ")} {self.name.replace("_", " ")} {self.description} {text(self.schema)}'


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: Mapping[str, Any]
    fields: tuple[Field, ...]
    context_fields: tuple[Field, ...] = ()
    eligibility: Callable[[Mapping[str, Any]], bool | None] | None = None

    @property
    def all_fields(self):
        return self.fields + self.context_fields

    @property
    def semantic_text(self):
        return f'{self.name.replace("_", " ")} {self.description} ' + ' '.join(f.semantic_text for f in self.all_fields)

    @classmethod
    def from_mcp(cls, tool: Any, *, keys: Mapping[str,str] | None = None,
                 context_fields: Iterable[Field] = (), eligibility=None,
                 field_sources: Mapping[str, Iterable[str]] | None = None):
        def get(k, default=None):
            return tool.get(k, default) if isinstance(tool, Mapping) else getattr(tool,k,default)
        schema = deepcopy(get('inputSchema'))
        if not isinstance(schema, dict) or schema.get('type') not in (None,'object'):
            raise ValueError('Expected MCP object inputSchema')
        Draft202012Validator.check_schema(schema)
        keys, field_sources = keys or {}, field_sources or {}
        fields = tuple(Field(n, keys.get(n,n) or n, spec.get('description','') if isinstance(spec,dict) else '', spec,
                             frozenset(field_sources.get(n, ('user','provider'))))
                       for n,spec in schema.get('properties',{}).items())
        ctx = tuple(context_fields)
        if any(not f.contextual for f in ctx) or set(f.name for f in fields) & set(f.name for f in ctx):
            raise ValueError('Context fields must be marked contextual and distinct from input fields')
        name = get('name')
        if not isinstance(name, str) or not name:
            raise ValueError('Expected MCP tool name')
        return cls(name, get('description') or '', schema, fields, ctx, eligibility)

    def accepts(self, f: Field, value: Any) -> bool:
        # Evolve root validator to preserve local $ref resolution for input fields.
        validator = Draft202012Validator(self.input_schema if not f.contextual else f.schema,
                                        format_checker=FormatChecker())
        return validator.evolve(schema=f.schema).is_valid(value)

    def argument_errors(self, args: Mapping[str,Any]) -> list[str]:
        v = Draft202012Validator(self.input_schema, format_checker=FormatChecker())
        return [f'{".".join(map(str,e.path)) or "arguments"}: {e.validator}' for e in v.iter_errors(args)]


@dataclass(frozen=True)
class Policy:
    """Inject authenticated application policy. No permissive default."""
    can_write: Callable[[Memory, Context], bool]
    can_read: Callable[[Memory, Context], bool]
    can_delete: Callable[[tuple[str, Scope], Context], bool]
    trusted: Callable[[Memory, Field, Context], bool]
    revoked: Callable[[Memory, Context], bool]
    # Authorize disclosure per field/tool, not simply user ownership.
    can_disclose: Callable[[Memory, Tool, Field, Context], bool]
    # Schema-specific value normalization, returns JSON-compatible value.
    normalize: Callable[[str, Any], Any] = lambda k,v: v


@dataclass(frozen=True)
class Decision:
    gate: str
    key: str
    action: str
    score: float | None
    features: Mapping[str, float] = field(default_factory=dict)
    reason: str = ''
