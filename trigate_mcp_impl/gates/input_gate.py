"""TriGate-W-Key vNext: schema-aligned input admission.

Drop-in for the recovered InputGate interface. No entity-aware storage is
introduced here: Memory.identity and ForgetGate retain their original meaning.
"""
from __future__ import annotations
from typing import Sequence

from core.models import Candidate, Tool, Memory, Context, Scope, Decision, Policy, text
from core.config import GateConfig
from core.embeddings import Similarity, weighted
from memory.parameter_matcher import trusted


class InputGate:
    def __init__(self, cfg: GateConfig, policy: Policy):
        self.cfg, self.policy = cfg, policy

    def decide(self, x: Candidate, intent: str, tools: Sequence[Tool],
               records: Sequence[Memory], ctx: Context, now: float,
               sim: Similarity, ended: set[Scope]) -> Decision:
        m, c, p = x.memory, self.cfg, self.policy
        base = (ctx.matches(m.scope) and m.scope not in ended and c.fresh(m, now)
                and m.active and (m.scope.level != 'persistent' or x.durable_intent)
                and p.can_write(m, ctx) and not p.revoked(m, ctx))
        if not base:
            return Decision('IG', m.key, 'Ignore', None,
                            reason='scope/write/freshness/provenance')
        if c.no_memory:
            return Decision('IG', m.key, 'Ignore', None, reason='no memory')

        existing = [z for z in records if z.identity == m.identity]
        exists = bool(existing)
        if not c.enable_IG:
            return Decision('IG', m.key, 'Reconcile' if exists else 'Insert',
                            None, reason='baseline')

        # Match canonical keys and validate schema/provenance BEFORE embedding.
        # Only fields actually supplied by the caller are visible here; a
        # full-catalog admission policy requires a caller-side change.
        matched = [f for t in tools for f in t.all_fields
                   if f.key == m.key and trusted(m, f, ctx, p)
                   and t.accepts(f, m.value)]
        if not matched:
            return Decision('IG', m.key, 'Ignore', None, reason='V_I failed: no compatible field')

        # Existing authorized identities still go to the unchanged ForgetGate.
        # Do not let an older observation supersede a newer one. This also
        # avoids the original FG's unresolved-conflict branch on old input.
        if exists and m.timestamp < max(z.timestamp for z in existing):
            return Decision('IG', m.key, 'Ignore', None, reason='older observation')
        # An explicitly ambiguous observation cannot establish a new fact.
        # Existing conflicting observations remain FG's responsibility.
        if not exists and x.evidence == 'ambiguous':
            return Decision('IG', m.key, 'Ignore', None, reason='ambiguous new fact')

        # Exact canonical match contributes half the score; semantic match
        # contributes the other half. Do not multiply by current tool intent:
        # a valid fact can be needed in a different, later request.
        if c.rules_only:
            return Decision('IG', m.key, 'Reconcile' if exists else 'Insert',
                            None, reason='hard validation only')
        semantic = max(sim(m.semantic_text, s)
                       for s in sorted({f.semantic_text for f in matched}))
        rp = 0.5 + 0.5 * semantic
        if rp < c.min_field_relevance:
            return Decision('IG', m.key, 'Ignore', None,
                            {'R_P': rp}, 'V_I failed: low field relevance')

        ri = sim(m.semantic_text, intent)
        # Retain both original novelty modes for explicit ablation runs.
        mode = getattr(c, 'novelty_mode', 'scope')
        if mode not in ('scope', 'key_scope'):
            raise ValueError(f'Unsupported novelty mode: {mode}')
        scoped = [z for z in records
                  if z.scope == m.scope and z.active and c.fresh(z, now)
                  and p.can_read(z, ctx) and not p.revoked(z, ctx)
                  and (mode != 'key_scope' or z.key == m.key)]
        duplicate = any(z.key == m.key and
                        text(p.normalize(m.key, z.value)) ==
                        text(p.normalize(m.key, m.value)) for z in scoped)
        if duplicate:
            novelty = 0.0
        else:
            novelty = 1.0 - max((sim(m.semantic_text, z.semantic_text)
                                 for z in scoped), default=0.0)
        features = {'R_I': ri, 'R_P': rp, 'N': novelty, 'C': m.confidence}
        score = weighted(c.alpha, features.values(), c.bias_I)
        # Exact duplicates also go to FG: verified refresh and conflict state
        # are owned by the existing transaction/orchestrator, not this gate.
        action = 'Reconcile' if exists else ('Insert' if score >= c.theta_I else 'Ignore')
        reason = ('existing typed value; FG decides refresh/conflict' if duplicate and exists
                  else 'existing identity; FG decides reconciliation' if exists
                  else 'schema-aligned admission' if action == 'Insert'
                  else 'below input threshold')
        return Decision('IG', m.key, action, score, features, reason)  # type: ignore
