"""Gate parameters; initial weights are illustrative, not fitted."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Mapping
from math import exp, log, isfinite
from core.models import DAY, Memory


@dataclass(frozen=True)
class GateConfig:
    novelty_mode: str = "scope"
    alpha: tuple[float,...] = (1.2,2.,.8,.8)
    bias_I: float = -2.5
    theta_I: float = .70
    beta: tuple[float,...] = (2.,1.5,2.,1.)
    bias_F: float = -2.5
    theta_F: float = .70
    gamma: tuple[float,...] = (1.,1.,2.,2.,1.,1.)
    bias_O: float = -4.
    theta_O: float = .70
    theta_P: float = .75
    mu_T: float = .50
    tau: float = .15
    min_field_relevance: float = .40
    eta: float = .50
    kappa: float = 5.
    kappa_r: float = 7*DAY
    reuse_window: float = 30*DAY
    half_life_seconds: Mapping[str,float] = field(default_factory=dict)
    default_half_life: float = 30*DAY
    max_age_seconds: Mapping[str,float] = field(default_factory=dict)
    enable_IG: bool = True
    enable_FG: bool = True
    enable_OG: bool = True
    rules_only: bool = False
    no_memory: bool = False
    rendering: str = 'late_context'  # no_enrichment | rewritten | late_context

    def __post_init__(self):
        if self.novelty_mode not in {"scope", "key_scope"}:
            raise ValueError("Invalid novelty mode")
        if tuple(map(len,(self.alpha,self.beta,self.gamma))) != (4,4,6):
            raise ValueError('Expected 4/4/6 gate weights')
        if any(v<0 or not isfinite(v) for v in self.beta):
            raise ValueError('beta must be nonnegative and finite')
        for v in (self.theta_I,self.theta_F,self.theta_O,self.theta_P,self.min_field_relevance,self.eta):
            if not 0 <= v <= 1: raise ValueError('Expected threshold in [0,1]')
        if min(self.tau,self.kappa,self.kappa_r,self.reuse_window,self.default_half_life) <= 0:
            raise ValueError('Positive scales required')
        if any(v <= 0 for v in self.half_life_seconds.values()): raise ValueError('Positive half-lives required')
        if self.rendering not in {'no_enrichment','rewritten','late_context'}: raise ValueError('Invalid rendering')

    def decay(self, m: Memory, now: float) -> float:
        h = self.half_life_seconds.get(m.key,self.default_half_life)
        return 1-exp(-log(2)*max(0.,now-m.timestamp)/h)

    def fresh(self, m: Memory, now: float) -> bool:
        return (m.timestamp <= now < m.expires_at and
                now-m.timestamp <= self.max_age_seconds.get(m.key,float('inf')))

    @classmethod
    def baseline(cls, **kwargs):
        return cls(enable_IG=False, enable_FG=False, enable_OG=False, **kwargs)
