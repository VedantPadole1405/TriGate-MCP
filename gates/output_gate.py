"""Read-only Output Gate: tool- and parameter-level relevance and scoped grounding."""
from __future__ import annotations
from typing import Sequence
from copy import deepcopy
from core.models import Memory, Tool, Field, Context, Decision, Policy, MISSING, LEVEL, text
from core.config import GateConfig
from core.embeddings import Similarity, weighted
from memory.parameter_matcher import trusted


class OutputGate:
    def __init__(self,cfg: GateConfig,policy:Policy): self.cfg,self.policy=cfg,policy

    def valid(self,m:Memory,t:Tool,f:Field,ctx:Context,now:float):
        p=self.policy
        return (m.active and ctx.matches(m.scope) and self.cfg.fresh(m,now) and not p.revoked(m,ctx)
                and p.can_read(m,ctx) and f.key==m.key and trusted(m,f,ctx,p)
                and p.can_disclose(m,t,f,ctx) and t.accepts(f,m.value))

    def scores(self,m:Memory,t:Tool,intent:str,ctx:Context,now:float,sim:Similarity,
               parameter:Field|None=None):
        rp=sim(m.semantic_text,parameter.semantic_text) if parameter else max(
            (sim(m.semantic_text,f.semantic_text) for f in t.all_fields),default=0.)
        vals={'R_I':sim(m.semantic_text,intent),'R_D':sim(m.semantic_text,t.description or t.name),
              'R_P':rp,'R_C':float(ctx.matches(m.scope)),'R_T':1-self.cfg.decay(m,now),'rho':m.confidence}
        return weighted(self.cfg.gamma,vals.values(),self.cfg.bias_O),vals

    def resolve(self, t:Tool,f:Field,records:Sequence[Memory],intent:str,ctx:Context,now:float,
                sim:Similarity,conflicts:set, audit:list[Decision]):
        c=self.cfg
        if c.no_memory: return MISSING, ()
        eligible=[]
        for m in records:
            if m.key!=f.key or not self.valid(m,t,f,ctx,now): continue
            if c.enable_OG and not c.rules_only:
                score,vals=self.scores(m,t,intent,ctx,now,sim)
                # Contextual eligibility fields use the tool-level threshold; only
                # actual arguments require the additional parameter threshold.
                if f.contextual:
                    accepted=c.rules_only or score>=c.theta_O
                    details=vals
                else:
                    ps,pvals=self.scores(m,t,intent,ctx,now,sim,f)
                    accepted=c.rules_only or (score>=c.theta_O and ps>=c.theta_P)
                    details={**vals,'G_O_parameter':ps,'R_P_parameter':pvals['R_P']}
                audit.append(Decision('OG',m.key,'Admit' if accepted else 'Reject',score,details))
                if not accepted: continue
            eligible.append(m)
        # Conservative guard: unresolved conflicts cannot silently fall back to
        # a less specific scope. This is an explicit implementation safeguard.
        if c.enable_OG:
            highest=max((LEVEL[m.scope.level] for m in eligible),default=-1)
            if any(k==f.key and ctx.matches(s) and LEVEL[s.level]>=highest for k,s in conflicts):
                return MISSING, ()
        if not eligible: return MISSING, ()
        highest=max(LEVEL[m.scope.level] for m in eligible)
        top=[m for m in eligible if LEVEL[m.scope.level]==highest]
        if not c.enable_OG:
            newest=max(top,key=lambda m:m.timestamp)
            return deepcopy(newest.value),(newest.identity,)
        normalized={text(self.policy.normalize(f.key,m.value)):m for m in top}
        if len(normalized)!=1: return MISSING, ()
        # Preserve schema representation; normalization is used for equivalence.
        chosen=max(top,key=lambda m:m.timestamp)
        return deepcopy(chosen.value),tuple(m.identity for m in top)
