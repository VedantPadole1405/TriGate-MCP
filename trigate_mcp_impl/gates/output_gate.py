"""TriGate-W-Key vNext: field-conditioned read-only retrieval.

Preserves the old single-value resolve() contract and the six-feature config.
Does not add entity bundles, change the renderer, or recover lost memories.
"""
from __future__ import annotations
from typing import Sequence
from copy import deepcopy

from core.models import Memory, Tool, Field, Context, Decision, Policy, MISSING, LEVEL, text
from core.config import GateConfig
from core.embeddings import Similarity, weighted
from memory.parameter_matcher import trusted


class OutputGate:
    def __init__(self, cfg: GateConfig, policy: Policy):
        self.cfg, self.policy = cfg, policy

    def valid(self, m: Memory, t: Tool, f: Field, ctx: Context, now: float):
        p = self.policy
        return (m.active and ctx.matches(m.scope) and self.cfg.fresh(m, now)
                and not p.revoked(m, ctx) and p.can_read(m, ctx)
                and f.key == m.key and trusted(m, f, ctx, p)
                and p.can_disclose(m, t, f, ctx) and t.accepts(f, m.value))

    def scores(self, m: Memory, t: Tool, intent: str, ctx: Context,
               now: float, sim: Similarity, parameter: Field | None = None):
        # Both tool and parameter relevance are conditioned on compatible
        # canonical fields; unrelated fields cannot inflate a gate score.
        fields = (parameter,) if parameter is not None else t.all_fields
        compatible = [f for f in fields if self.valid(m, t, f, ctx, now)]
        rp = (0.5 + 0.5 * max(sim(m.semantic_text, s)
                             for s in sorted({f.semantic_text for f in compatible}))
              if compatible else 0.0)
        features = {'R_I': sim(m.semantic_text, intent),
                    'R_D': sim(m.semantic_text, t.description or t.name),
                    'R_P': rp,
                    'R_C': float(ctx.matches(m.scope)),
                    'R_T': 1.0 - self.cfg.decay(m, now),
                    'rho': m.confidence}
        return weighted(self.cfg.gamma, features.values(), self.cfg.bias_O), features

    def resolve(self, t: Tool, f: Field, records: Sequence[Memory],
                intent: str, ctx: Context, now: float, sim: Similarity,
                conflicts: set, audit: list[Decision]):
        c, p = self.cfg, self.policy
        if c.no_memory:
            return MISSING, ()
        eligible = [m for m in records if m.key == f.key and self.valid(m, t, f, ctx, now)]
        highest = max((LEVEL[m.scope.level] for m in eligible), default=-1)
        # Preserve unresolved-conflict protection, including conflicts for
        # which no active candidate remains. Never unquarantine a record here.
        field_key = f.key
        if c.enable_OG and any(k == field_key and ctx.matches(s) and LEVEL[s.level] >= highest
                               for k, s in conflicts):
            audit.append(Decision('OG', field_key, 'Reject', None, reason='unresolved conflict'))
            return MISSING, ()
        if not eligible:
            return MISSING, ()
        top = [m for m in eligible if LEVEL[m.scope.level] == highest]
        if not c.enable_OG:
            newest = max(top, key=lambda m: m.timestamp)
            return deepcopy(newest.value), (newest.identity,)

        # Resolve scope before scoring. A score must not silently select a
        # less-specific scope or break a material same-level ambiguity.
        normalized = {text(p.normalize(f.key, m.value)) for m in top}
        if len(normalized) != 1:
            audit.append(Decision('OG', f.key, 'Reject', None, reason='ambiguous same-level values'))
            return MISSING, ()
        if c.rules_only:
            chosen = max(top, key=lambda m: m.timestamp)
            return deepcopy(chosen.value), tuple(m.identity for m in top)

        accepted = []
        for m in top:
            # One score for this exact parameter, rather than an unrelated
            # all-fields maximum plus a second parameter-specific score.
            score, features = self.scores(m, t, intent, ctx, now, sim, f)
            threshold = c.theta_O if f.contextual else max(c.theta_O, c.theta_P)
            admit = score >= threshold
            details = dict(features)
            if not f.contextual:
                details.update(G_O_parameter=score, R_P_parameter=features['R_P'])
            audit.append(Decision('OG', m.key, 'Admit' if admit else 'Reject', score,
                                  details, 'field-conditioned score'))
            if admit:
                accepted.append(m)
        if not accepted:
            return MISSING, ()
        chosen = max(accepted, key=lambda m: m.timestamp)
        return deepcopy(chosen.value), tuple(m.identity for m in accepted)
