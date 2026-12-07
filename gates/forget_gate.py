"""Forget Gate: correction, refresh, lifecycle checks and soft forgetting."""
from __future__ import annotations
from typing import Sequence
from math import exp
from core.models import Candidate, Tool, Context, Scope, Decision, Policy, text
from core.config import GateConfig
from core.embeddings import weighted
from memory.memory_store import MemoryStore


class ForgetGate:
    def __init__(self,cfg: GateConfig, policy: Policy): self.cfg,self.policy=cfg,policy

    def decide(self,m,x: Candidate | None,tools: Sequence[Tool],ctx: Context,now:float,
               store:MemoryStore,ended:set[Scope],delete:bool=False) -> Decision:
        c,p=self.cfg,self.policy
        if delete: return Decision('FG',m.key,'Delete',None,reason='authorized deletion')
        y=x.memory if x is not None else None
        same=y is not None and y.identity==m.identity
        dc=float(y is not None and same and text(p.normalize(m.key,m.value))!=text(p.normalize(m.key,y.value)))
        blocked=not c.fresh(m,now) or m.scope in ended or p.revoked(m,ctx) or not p.can_read(m,ctx)
        if not c.enable_FG:
            # Latest-value baseline skips weighted features and soft forgetting.
            if y is not None and same and y.timestamp>=m.timestamp and c.fresh(y,now) and not p.revoked(y,ctx):
                return Decision('FG',m.key,'Replace' if dc else 'Refresh',None,reason='latest wins')
            return Decision('FG',m.key,'Deactivate' if blocked else 'Retain',None,reason='baseline')
        # Rules-only ablation retains verified reconciliation and hard lifecycle.
        if c.rules_only:
            q=bool(x is not None and y is not None and same and ((dc and x.evidence=='correction' and y.timestamp>=m.timestamp)
                            or (x.evidence=='verified' and y.timestamp>m.timestamp)))
            if q: return Decision('FG',m.key,'Replace' if dc else 'Refresh',None,reason='verified reconciliation')
            if dc or m.identity in store._conflicts: return Decision('FG',m.key,'Deactivate',None,reason='unresolved conflict')
            return Decision('FG',m.key,'Deactivate' if blocked else 'Retain',None,reason='mandatory lifecycle' if blocked else 'hard rules only')
        dt=c.decay(m,now)
        associated=[(t,f) for t in tools for f in t.all_fields if f.key==m.key]
        ds=float(bool(associated) and not any(t.accepts(f,m.value) for t,f in associated))
        n=sum(1 for t in store._reuse.get(m.identity,()) if now-c.reuse_window<=t<=now)
        last=store._last_reuse.get(m.identity,float('-inf'))
        uf=c.eta*(1-exp(-n/c.kappa))+(1-c.eta)*exp(-max(0.,now-last)/c.kappa_r)
        features={'D_C':dc,'D_T':dt,'D_S':ds,'1-U_F':1-uf}
        score=weighted(c.beta,features.values(),c.bias_F)
        # Q_F requires same scope + a candidate admitted by IG (engine guarantees routing).
        q=bool(x is not None and y is not None and same and ((dc and x.evidence=='correction' and y.timestamp>=m.timestamp)
                        or (x.evidence=='verified' and y.timestamp>m.timestamp)))
        if q:
            return Decision('FG',m.key,'Replace' if dc else 'Refresh',score,features,'verified reconciliation')
        if dc or m.identity in store._conflicts:
            return Decision('FG',m.key,'Deactivate',score,features,'unresolved conflict')
        if blocked: return Decision('FG',m.key,'Deactivate',score,features,'mandatory lifecycle')
        if not c.rules_only and score>=c.theta_F:
            return Decision('FG',m.key,'Deactivate',score,features,'soft forgetting')
        return Decision('FG',m.key,'Retain',score,features)