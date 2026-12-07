"""Input Gate: validated admission and routing to reconciliation."""
from __future__ import annotations
from typing import Sequence
from core.models import Candidate, Tool, Memory, Context, Scope, Decision, Policy
from core.config import GateConfig
from core.embeddings import Similarity, sigmoid, weighted
from memory.parameter_matcher import trusted


class InputGate:
    def __init__(self,cfg: GateConfig, policy: Policy): self.cfg,self.policy=cfg,policy

    def decide(self, x: Candidate, intent: str, tools: Sequence[Tool], records: Sequence[Memory],
               ctx: Context, now: float, sim: Similarity, ended: set[Scope]) -> Decision:
        m=x.memory; c=self.cfg; p=self.policy
        base = (ctx.matches(m.scope) and m.scope not in ended and c.fresh(m,now) and m.active
                and (m.scope.level!='persistent' or x.durable_intent)
                and p.can_write(m,ctx) and not p.revoked(m,ctx))
        if not base:
            return Decision('IG',m.key,'Ignore',None,reason='scope/write/freshness/provenance')
        exists=any(z.identity==m.identity for z in records)
        if c.no_memory:
            return Decision('IG',m.key,'Ignore',None,reason='no memory')
        if not c.enable_IG:
            # Conventional latest-value store: no tool-conditioned admission.
            return Decision('IG',m.key,'Reconcile' if exists else 'Insert',None,reason='baseline')
        pairs=[]; rp=0.
        for tool in tools:
            w=sigmoid((sim(intent,tool.semantic_text)-c.mu_T)/c.tau)
            for f in tool.all_fields:
                relevance=w*sim(m.semantic_text,f.semantic_text)
                rp=max(rp,relevance)
                if f.key==m.key and trusted(m,f,ctx,p) and tool.accepts(f,m.value):
                    pairs.append(relevance)
        # Hard V_I requires canonical equivalence, schema, trust and min relevance.
        if not pairs or max(pairs)<c.min_field_relevance:
            return Decision('IG',m.key,'Ignore',None,reason='V_I failed')
        if c.rules_only:
            return Decision('IG',m.key,'Reconcile' if exists else 'Insert',None,reason='hard validation only')
        ri = sim(m.semantic_text, intent)

        # Configurable novelty calculation for experimental comparison.
        if getattr(c, "novelty_mode", "scope") == "key_scope":
            scoped = [
                z for z in records
                if z.key == m.key and z.scope == m.scope
            ]
        else:
            scoped = [
                z for z in records
                if z.scope == m.scope
            ]

        novelty = 1.0 - max(
            (sim(m.semantic_text, z.semantic_text) for z in scoped),
            default=0.0
        )
        features={'R_I':ri,'R_P':rp,'N':novelty,'C':m.confidence}
        score=weighted(c.alpha,features.values(),c.bias_I)
        action='Reconcile' if exists else ('Insert' if c.rules_only or score>=c.theta_I else 'Ignore')
        return Decision('IG',m.key,action,score,features)
