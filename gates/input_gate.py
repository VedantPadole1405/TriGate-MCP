"""Input Gate: schema-aware, parameter-conditioned memory admission."""

from __future__ import annotations

from typing import Sequence

from core.models import (
    Candidate,
    Tool,
    Memory,
    Context,
    Scope,
    Decision,
    Policy,
)
from core.config import GateConfig
from core.embeddings import Similarity, sigmoid, weighted
from memory.parameter_matcher import trusted


class InputGate:

    def __init__(self, cfg: GateConfig, policy: Policy):
        self.cfg = cfg
        self.policy = policy

    def decide(
        self,
        x: Candidate,
        intent: str,
        tools: Sequence[Tool],
        records: Sequence[Memory],
        ctx: Context,
        now: float,
        sim: Similarity,
        ended: set[Scope],
    ) -> Decision:

        m = x.memory
        c = self.cfg
        p = self.policy

        # -----------------------------------------
        # 1. Hard validation
        # -----------------------------------------

        base = (
            ctx.matches(m.scope)
            and m.scope not in ended
            and c.fresh(m, now)
            and m.active
            and (
                m.scope.level != "persistent"
                or x.durable_intent
            )
            and p.can_write(m, ctx)
            and not p.revoked(m, ctx)
        )

        if not base:
            return Decision(
                "IG",
                m.key,
                "Ignore",
                None,
                reason="scope/write/freshness/provenance",
            )

        # Memory identity consists of parameter key
        # and its associated scope.
        same_identity = [
            z for z in records
            if z.identity == m.identity
        ]

        exists = bool(same_identity)

        # -----------------------------------------
        # 2. Baseline configurations
        # -----------------------------------------

        if c.no_memory:
            return Decision(
                "IG", m.key, "Ignore", None,
                reason="no memory",
            )

        if not c.enable_IG:
            return Decision(
                "IG",
                m.key,
                "Reconcile" if exists else "Insert",
                None,
                reason="baseline",
            )

        # -----------------------------------------
        # 3. Tool and parameter relevance
        # -----------------------------------------

        pairs = []
        rp = 0.0

        for tool in tools:

            tool_weight = sigmoid(
                (
                    sim(intent, tool.semantic_text)
                    - c.mu_T
                ) / c.tau
            )

            for f in tool.all_fields:

                relevance = tool_weight * sim(
                    m.semantic_text,
                    f.semantic_text,
                )

                rp = max(rp, relevance)

                if (
                    f.key == m.key
                    and trusted(m, f, ctx, p)
                    and tool.accepts(f, m.value)
                ):
                    pairs.append(relevance)

        # Schema compatibility and minimum relevance.
        if not pairs or max(pairs) < c.min_field_relevance:
            return Decision(
                "IG",
                m.key,
                "Ignore",
                None,
                reason="V_I failed",
            )

        # -----------------------------------------
        # 4. TriGate-R: rule-based comparison
        # -----------------------------------------

        if c.rules_only:
            return Decision(
                "IG",
                m.key,
                "Reconcile" if exists else "Insert",
                None,
                reason="hard validation only",
            )

        # -----------------------------------------
        # 5. Intent relevance
        # -----------------------------------------

        ri = sim(m.semantic_text, intent)

        # -----------------------------------------
        # 6. Parameter-conditioned novelty
        # -----------------------------------------

        novelty_mode = getattr(
            c, "novelty_mode", "key_scope"
        )

        if novelty_mode == "key_scope":

            # TriGate-W-Key: only compare against
            # the same canonical key and scope.
            comparison_records = same_identity

        elif novelty_mode == "scope":

            # TriGate-W: original experimental
            # scope-conditioned novelty baseline.
            comparison_records = [
                z for z in records
                if z.scope == m.scope
            ]

        else:
            raise ValueError(
                f"Unsupported novelty mode: {novelty_mode}"
            )

        novelty = 1.0 - max(
            (
                sim(m.semantic_text, z.semantic_text)
                for z in comparison_records
            ),
            default=0.0,
        )

        # -----------------------------------------
        # 7. Weighted Input Gate computation
        # -----------------------------------------

        features = {
            "R_I": ri,
            "R_P": rp,
            "N": novelty,
            "C": m.confidence,
        }

        score = weighted(
            c.alpha,
            (ri, rp, novelty, m.confidence),
            c.bias_I,
        )

        # -----------------------------------------
        # 8. Final admission decision
        # -----------------------------------------

        if exists:

            # Existing records bypass the admission
            # threshold and go to the Forget Gate
            # for reconciliation.
            action = "Reconcile"

        elif score >= c.theta_I:

            action = "Insert"

        else:

            action = "Ignore"

        return Decision(
            "IG",
            m.key,
            action,
            score,
            features,
        )
