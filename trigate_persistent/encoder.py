"""Zero-LLM Surface Query Breakdown & Extraction Engine (DeBERTa-v3-NLI + BGE-M3 + GLiNER + Regex).

Reuses TriGate-SLM v3's proven clause splitting, attribution/hypothetical rejection, and
deterministic regex extractors, and extends them for the 2-Frame (Task + Tools) architecture:
  - Phase A DeBERTa-v3-NLI (5 hypotheses): attribution, hypothetical, update, chitchat.
  - Phase B DeBERTa-v3-NLI (5 hypotheses): invariant, preference rule, one-off override,
    negative rule ("avoid X"), and live action request -- scored via competing softmax +
    lexical cue calibration.
  - Deterministic Surface Extractors: directional IATA routes (PHX -> IDH), seat/cabin/row
    enums, stock watchlists, dates, opaque IDs, hex hashes, URLs, emails, quoted literals.
  - Plugs into Modal `PersistentEncoderService.analyze_turn_fused` OR runs fully offline
    using deterministic lexical/regex heuristics when no GPU RPC is attached.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from trigate_persistent.text_utils import (
    H_CHAT,
    H_HYP,
    H_OTHER,
    H_SELF,
    H_UPDATE,
    PHASE_A_HYPOTHESES,
    _ALNUM_CODE_RE,
    _EMAIL_RE,
    _FIRST_PERSON_RE,
    _HEX_ADDR_RE,
    _QUOTED_LITERAL_RE,
    _TICKER_CONTEXT_RE,
    _TICKER_EXCLUDE,
    _TICKER_LIST_RE,
    _UNCHANGED_RE,
    _UNIT_OR_ORDINAL_RE,
    _UPPER_TICKER_RE,
    _URL_RE,
    has_correction_cue,
    split_clauses as _v3_split_clauses,
)
from trigate_persistent.models import SlotKind, TaskSlot, Volatility, pack_fp16, unpack_fp16

# Write-time 3-hypothesis governance tuple (v2 unified: computed ONCE on write, 0 NLI on read!)
GOVERNANCE_HYPOTHESES: tuple[str, ...] = (
    "This is about someone else, not me.",
    "I am changing, updating, or replacing my previous choice or plan.",
    "This states an ongoing personal preference or standing rule.",
)

# Phase B atomic DeBERTa-v3-NLI hypotheses (volatility & action intent)
PHASE_B_HYPOTHESES: tuple[str, ...] = (
    "This states a permanent home location, identity, or fixed default.",
    "This states an ongoing personal preference, standing rule, or preset configuration.",
    "This is a temporary one-time exception or override for just this single trip or request.",
    "The user wants to avoid, reject, or never use a specific provider or option.",
    "The user is asking to check live information or perform an action right now.",
)
HB_INVARIANT, HB_PREF_RULE, HB_ONE_OFF, HB_NEG_RULE, HB_ACTION = range(5)

# Scope modifier patterns that should stay attached to their clause (never split away!)
_SCOPE_MODIFIER_PREFIX_RE = re.compile(
    r"^(?:just\s+(?:this\s+once|for\s+this\s+(?:trip|time|flight|one))|"
    r"only\s+(?:this\s+time|for\s+this\s+(?:trip|flight))|"
    r"unless\s+i\s+(?:say|mention)|from\s+now\s+on)\b",
    re.IGNORECASE,
)

# Deterministic lexical cues for Phase B calibration (eliminates binary NLI cliff errors)
_INVARIANT_CUE_RE = re.compile(
    r"\b(?:i\s+live\s+in|i\s+am\s+based\s+in|my\s+home\s+(?:city|airport|address)|"
    r"always\s+going\s+to\s+be|unless\s+i\s+(?:say|mention)\s+(?:something\s+)?else)\b",
    re.IGNORECASE,
)
_PREF_RULE_CUE_RE = re.compile(
    r"\b(?:i\s+(?:always\s+)?prefer|always\s+(?:want|book|pick|use|check|go\s+to)|"
    r"from\s+now\s+on|set\s+(?:a\s+)?rule|my\s+(?:watchlist|preset|default|rule)|"
    r"must\s+be\s+in\s+the)\b",
    re.IGNORECASE,
)
_ONE_OFF_CUE_RE = re.compile(
    r"\b(?:just\s+this\s+once|only\s+this\s+time|for\s+this\s+(?:trip|flight|one)|"
    r"this\s+time\s+only|temporarily|tonight\s+only|today\s+only)\b",
    re.IGNORECASE,
)
_NEG_RULE_CUE_RE = re.compile(
    r"\b(?:never\s+(?:fly|book|use|pick)|avoid\s+|don't\s+(?:ever\s+)?(?:fly|book|use)|"
    r"do\s+not\s+(?:fly|book|use)|hate\s+(?:flying|using)|skip\s+)\b",
    re.IGNORECASE,
)
_ACTION_REQ_CUE_RE = re.compile(
    r"\b(?:book|check|find|search|get|show|fetch|look\s+up|compare|what(?:'s|\s+is)\s+the\s+(?:price|weather))\b",
    re.IGNORECASE,
)
_THIRD_PARTY_FALLBACK_RE = re.compile(
    r"\b(?:my\s+(?:friend|colleague|brother|sister|coworker|boss|neighbor)|"
    r"not\s+my\s+|not\s+mine\b|hypothetically|imagine\s+if|in\s+an\s+article|the\s+book\s+says)\b",
    re.IGNORECASE,
)

# Surface extractors for routes, flights, weather, stocks
_IATA_PAIR_RE = re.compile(
    r"\b(?:from\s+)?([A-Z]{3})\s*(?:to|->|→|-)\s*([A-Z]{3})\b"
)
_IATA_DEST_ONLY_RE = re.compile(
    r"\b(?:flight|fly|flying|trip)\s+(?:to|into)\s+([A-Z]{3}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)
_LIVE_IN_RE = re.compile(
    r"\b(?:i\s+live\s+in|based\s+in|home\s+(?:airport|city)\s+is)\s+([A-Z]{3}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
    re.IGNORECASE,
)
_SEAT_ENUM_RE = re.compile(r"\b(window|aisle|middle)\s+seat\b|\bseat\s*(?:=|:|is)?\s*(window|aisle|middle)\b", re.IGNORECASE)
_CABIN_ENUM_RE = re.compile(r"\b(premium\s+economy|economy|business|first\s+class|first)\b", re.IGNORECASE)
_ROW_ZONE_RE = re.compile(
    r"\b((?:middle|front|back|exit)\s+(?:of\s+(?:the\s+)?)?(?:economy|cabin|plane|row)|exit\s+row|middle\s+row)\b",
    re.IGNORECASE,
)
_AIRLINE_NAMES: tuple[str, ...] = (
    "Delta",
    "American Airlines",
    "American",
    "United",
    "Southwest",
    "Alaska",
    "JetBlue",
    "Spirit",
    "Frontier",
    "ANA",
    "JAL",
)
_AIRLINE_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _AIRLINE_NAMES) + r")\b", re.IGNORECASE)
_TEMP_UNIT_RE = re.compile(r"\b(fahrenheit|celsius)\b", re.IGNORECASE)


def split_clauses_with_scope(message: str) -> list[str]:
    """Split clauses using v3's splitter while preserving trailing scope modifiers."""
    clauses = _v3_split_clauses(message)
    if len(clauses) <= 1:
        return clauses
    merged: list[str] = []
    for cl in clauses:
        if merged and _SCOPE_MODIFIER_PREFIX_RE.search(cl):
            merged[-1] = f"{merged[-1]}, {cl}"
        else:
            merged.append(cl)
    return merged


@dataclass
class ExtractedFact:
    """Single structured surface fact emitted by the 0-LLM encoder pipeline."""

    task_id: str | None
    context: str
    key: str
    kind: SlotKind
    value: Any
    volatility: Volatility
    confidence: float = 0.90
    is_update: bool = False
    is_one_off: bool = False
    is_negative: bool = False
    target_global: bool = False
    source_clause: str = ""


@dataclass
class ClauseAnalysis:
    clause: str
    kept: bool
    task_id: str | None
    task_similarity: float
    volatility: Volatility
    is_update: bool
    is_one_off: bool
    is_negative: bool
    is_action_request: bool
    confidence: float
    context: str = "default"
    facts: list[ExtractedFact] = field(default_factory=list)
    mentioned_providers: list[str] = field(default_factory=list)


@dataclass
class TurnAnalysis:
    turn_text: str
    clauses: list[ClauseAnalysis]
    active_task_ids: list[str]
    active_contexts: dict[str, str]  # task_id -> context (e.g. 'route:PHX->IDH')
    facts: list[ExtractedFact]
    turn_overrides: dict[str, dict[str, Any]]  # task_id -> {key: val}
    negative_providers: dict[str, list[str]]   # task_id -> [provider/tool names]
    is_action_request: bool
    # Unified v2 write-time governance tags + fp16 vector (0 read-time NLI!)
    p_other: float = 0.0
    p_upd: float = 0.0
    p_pref: float = 0.0
    turn_embedding_fp16: bytes | None = None
    nli_ms: float = 0.0
    route_ms: float = 0.0
    total_ms: float = 0.0
    used_modal_rpc: bool = False


class PersistentSurfaceEncoder:
    """Zero-LLM 2-encoder (BGE-M3 + DeBERTa-v3-NLI) surface analyzer (v2, zero GLiNER)."""

    def __init__(
        self,
        *,
        fused_rpc_fn: Callable[..., dict[str, Any]] | None = None,
        nli_other_thr: float = 0.35,
        nli_hyp_thr: float = 0.50,
        nli_update_thr: float = 0.55,
        task_route_thr: float = 0.42,
    ):
        self.fused_rpc_fn = fused_rpc_fn
        self.nli_other_thr = float(nli_other_thr)
        self.nli_hyp_thr = float(nli_hyp_thr)
        self.nli_update_thr = float(nli_update_thr)
        self.task_route_thr = float(task_route_thr)

    @classmethod
    def from_modal(
        cls,
        *,
        app_name: str = "trigate-persistent-gpu",
        cls_name: str = "PersistentEncoderService",
        **kwargs: Any,
    ) -> "PersistentSurfaceEncoder":
        """Attach directly to the deployed Modal T4 GPU `PersistentEncoderService`."""
        import modal

        service = modal.Cls.from_name(app_name, cls_name)()
        return cls(fused_rpc_fn=service.analyze_turn_fused.remote, **kwargs)

    def _build_task_catalog(self, tasks: Mapping[str, TaskSlot]) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for tid, slot in tasks.items():
            cvec = unpack_fp16(slot.centroid_fp16)
            desc = " ".join(
                filter(None, [slot.task_id.replace("_", " "), slot.description, " ".join(slot.aliases)])
            )
            catalog.append(
                {
                    "task_id": tid,
                    "text": desc,
                    "centroid": cvec.tolist() if cvec is not None else None,
                }
            )
        return catalog

    def _lexical_route_task(self, clause: str, tasks: Mapping[str, TaskSlot]) -> tuple[str | None, float]:
        """Deterministic fast alias/token overlap router (boosts BGE-M3 & powers offline mode)."""
        c_low = clause.lower()
        c_tokens = set(re.findall(r"[a-z0-9]+", c_low))
        best_tid: str | None = None
        best_score = 0.0
        for tid, slot in tasks.items():
            score = 0.0
            for alias in slot.aliases:
                a_low = alias.strip().lower()
                if not a_low:
                    continue
                if re.search(r"(?<![a-z0-9])" + re.escape(a_low) + r"(?![a-z0-9])", c_low):
                    score += 0.55 if " " in a_low else 0.45
            desc_tokens = set(re.findall(r"[a-z0-9]+", f"{tid.replace('_', ' ')} {slot.description}".lower()))
            overlap = len(c_tokens & desc_tokens)
            score += min(0.35, 0.12 * overlap)
            if score > best_score:
                best_score = score
                best_tid = tid
        return (best_tid, min(0.98, best_score)) if best_score >= 0.35 else (None, 0.0)

    def _classify_phase_a(self, clause: str, scores: Sequence[float] | None, msg_scores: Sequence[float] | None) -> tuple[bool, bool, float]:
        corr_cue = has_correction_cue(clause)
        if _UNCHANGED_RE.search(clause):
            return False, False, 0.0
        if scores is None:
            # Offline deterministic fallback
            if _THIRD_PARTY_FALLBACK_RE.search(clause):
                return False, False, 0.0
            return True, corr_cue, 0.85

        p_self, p_other, p_hyp, p_update, p_chat = (float(scores[i]) for i in range(5))
        if p_other >= self.nli_other_thr or p_hyp >= self.nli_hyp_thr:
            return False, False, 0.0
        if msg_scores is not None and not _FIRST_PERSON_RE.search(clause) and not corr_cue:
            if float(msg_scores[H_OTHER]) >= min(0.95, self.nli_other_thr + 0.10) or float(msg_scores[H_HYP]) >= min(0.95, self.nli_hyp_thr + 0.10):
                return False, False, 0.0
        if p_chat >= 0.65 and not corr_cue and not _ACTION_REQ_CUE_RE.search(clause):
            return False, False, 0.0
        is_update = bool(p_update >= self.nli_update_thr or (corr_cue and p_update >= max(0.15, self.nli_update_thr - 0.30)))
        conf = max(0.75, min(0.98, 1.0 - max(p_other, p_hyp * 0.5)))
        return True, is_update, conf

    def _classify_phase_b(self, clause: str, pb_scores: Sequence[float] | None) -> tuple[Volatility, bool, bool, bool]:
        """Classify (volatility, is_one_off, is_negative, is_action_req) via competing softmax + lexical boosts."""
        base = [float(pb_scores[i]) for i in range(5)] if pb_scores and len(pb_scores) >= 5 else [0.15, 0.30, 0.15, 0.05, 0.25]

        # Deterministic lexical boosts eliminate NLI threshold brittleness on explicit markers
        if _INVARIANT_CUE_RE.search(clause):
            base[HB_INVARIANT] += 0.65
        if _PREF_RULE_CUE_RE.search(clause):
            base[HB_PREF_RULE] += 0.55
        if _ONE_OFF_CUE_RE.search(clause):
            base[HB_ONE_OFF] += 0.85
        if _NEG_RULE_CUE_RE.search(clause):
            base[HB_NEG_RULE] += 0.75
        if _ACTION_REQ_CUE_RE.search(clause):
            base[HB_ACTION] += 0.55

        # Competing softmax over volatility classes [INVARIANT, PREF_RULE, ONE_OFF]
        vol_logits = [base[HB_INVARIANT] * 3.0, base[HB_PREF_RULE] * 3.0, base[HB_ONE_OFF] * 3.0]
        m = max(vol_logits)
        exps = [math.exp(x - m) for x in vol_logits]
        probs = [e / sum(exps) for e in exps]

        is_one_off = probs[2] >= 0.45 or bool(_ONE_OFF_CUE_RE.search(clause))
        is_negative = base[HB_NEG_RULE] >= 0.60
        is_action = base[HB_ACTION] >= 0.55

        if is_one_off:
            vol = Volatility.VOLATILE
        elif probs[0] >= max(probs[1], 0.45):
            vol = Volatility.INVARIANT
        else:
            vol = Volatility.PREFERENCE
        return vol, is_one_off, is_negative, is_action

    def _extract_surface_facts(
        self,
        clause: str,
        *,
        task_id: str | None,
        volatility: Volatility,
        is_update: bool,
        is_one_off: bool,
        is_negative: bool,
        confidence: float,
    ) -> tuple[str, list[ExtractedFact], list[str]]:
        """Deterministically extract structured facts + sub-context + provider mentions."""
        facts: list[ExtractedFact] = []
        context = "default"
        providers = [m.group(1) for m in _AIRLINE_RE.finditer(clause)]

        # 1. Home location / invariant extraction ("I live in PHX")
        live_m = _LIVE_IN_RE.search(clause)
        if live_m:
            loc = live_m.group(1).strip()
            is_iata = bool(re.fullmatch(r"[A-Z]{3}", loc))
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="home_airport" if is_iata else "home_city",
                    kind=SlotKind.SCALAR,
                    value=loc.upper() if is_iata else loc,
                    volatility=Volatility.INVARIANT,
                    confidence=0.96,
                    is_update=is_update,
                    target_global=True,
                    source_clause=clause,
                )
            )
            if task_id and is_iata:
                facts.append(
                    ExtractedFact(
                        task_id=task_id,
                        context="default",
                        key="origin",
                        kind=SlotKind.REF,
                        value="@global.home_airport",
                        volatility=Volatility.INVARIANT,
                        confidence=0.96,
                        is_update=is_update,
                        source_clause=clause,
                    )
                )

        # 2. Directional IATA flight route ("PHX to IDH" / "from PHX to NYC")
        pair_m = _IATA_PAIR_RE.search(clause)
        if pair_m:
            orig, dest = pair_m.group(1).upper(), pair_m.group(2).upper()
            context = f"route:{orig}->{dest}"
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context=context,
                    key="origin",
                    kind=SlotKind.SCALAR,
                    value=orig,
                    volatility=Volatility.VOLATILE,
                    confidence=0.96,
                    is_one_off=True,
                    source_clause=clause,
                )
            )
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context=context,
                    key="destination",
                    kind=SlotKind.SCALAR,
                    value=dest,
                    volatility=Volatility.VOLATILE,
                    confidence=0.96,
                    is_one_off=True,
                    source_clause=clause,
                )
            )
        else:
            dest_m = _IATA_DEST_ONLY_RE.search(clause)
            if dest_m:
                dest_val = dest_m.group(1).strip()
                if dest_val.lower() not in {"the", "my", "a", "an", "that", "this"}:
                    facts.append(
                        ExtractedFact(
                            task_id=task_id,
                            context="default",
                            key="destination",
                            kind=SlotKind.SCALAR,
                            value=dest_val.upper() if len(dest_val) == 3 and dest_val.isupper() else dest_val,
                            volatility=Volatility.VOLATILE,
                            confidence=0.92,
                            is_one_off=True,
                            source_clause=clause,
                        )
                    )

        # 3. Flight / seat / cabin / row rules
        seat_m = _SEAT_ENUM_RE.search(clause)
        if seat_m:
            seat_val = (seat_m.group(1) or seat_m.group(2)).lower()
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="seat",
                    kind=SlotKind.SCALAR,
                    value=seat_val,
                    volatility=Volatility.VOLATILE if is_one_off else Volatility.PREFERENCE,
                    confidence=confidence,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )

        cabin_m = _CABIN_ENUM_RE.search(clause)
        if cabin_m:
            cab = cabin_m.group(1).lower().replace(" class", "").replace(" ", "_")
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="cabin_class",
                    kind=SlotKind.SCALAR,
                    value=cab,
                    volatility=Volatility.VOLATILE if is_one_off else Volatility.PREFERENCE,
                    confidence=confidence,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )

        row_m = _ROW_ZONE_RE.search(clause)
        if row_m:
            raw_zone = re.sub(r"\s+", "_", row_m.group(1).strip().lower())
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="row_zone",
                    kind=SlotKind.RULE,
                    value={"field": "row_zone", "op": "in", "value": raw_zone},
                    volatility=Volatility.VOLATILE if is_one_off else Volatility.PREFERENCE,
                    confidence=confidence,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )

        # 4. Weather units
        unit_m = _TEMP_UNIT_RE.search(clause)
        if unit_m:
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="units",
                    kind=SlotKind.SCALAR,
                    value=unit_m.group(1).lower(),
                    volatility=Volatility.VOLATILE if is_one_off else Volatility.PREFERENCE,
                    confidence=confidence,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )

        # 5. Stock watchlists / ticker sets
        tl_m = _TICKER_LIST_RE.search(clause)
        if tl_m:
            tickers = [tok.strip() for tok in tl_m.group(0).split(",") if tok.strip() not in _TICKER_EXCLUDE]
            if tickers:
                facts.append(
                    ExtractedFact(
                        task_id=task_id,
                        context="default",
                        key="watchlist",
                        kind=SlotKind.SET,
                        value=tickers,
                        volatility=Volatility.PREFERENCE,
                        confidence=0.94,
                        is_update=is_update,
                        source_clause=clause,
                    )
                )
        elif _TICKER_CONTEXT_RE.search(clause):
            single_tickers = [
                m.group(1)
                for m in _UPPER_TICKER_RE.finditer(clause)
                if m.group(1) not in _TICKER_EXCLUDE
            ]
            if single_tickers:
                facts.append(
                    ExtractedFact(
                        task_id=task_id,
                        context="default",
                        key="watchlist",
                        kind=SlotKind.SET,
                        value=list(dict.fromkeys(single_tickers)),
                        volatility=Volatility.PREFERENCE,
                        confidence=0.90,
                        is_update=is_update,
                        source_clause=clause,
                    )
                )

        # 6. Opaque structured tokens (URLs, emails, hex addresses, codes, quoted literals)
        for m in _EMAIL_RE.finditer(clause):
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="email",
                    kind=SlotKind.SCALAR,
                    value=m.group(0),
                    volatility=volatility,
                    confidence=0.95,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )
        for m in _HEX_ADDR_RE.finditer(clause):
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="wallet_address",
                    kind=SlotKind.SCALAR,
                    value=m.group(0),
                    volatility=volatility,
                    confidence=0.96,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )
        for m in _URL_RE.finditer(clause):
            facts.append(
                ExtractedFact(
                    task_id=task_id,
                    context="default",
                    key="url",
                    kind=SlotKind.SCALAR,
                    value=m.group(0).rstrip(".,;:!?)"),
                    volatility=volatility,
                    confidence=0.94,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    source_clause=clause,
                )
            )

        # 7. Fallback alphanumeric codes & quoted literals if regex didn't already cover them
        if not facts:
            for m in _ALNUM_CODE_RE.finditer(clause):
                tok = m.group(0)
                if not _UNIT_OR_ORDINAL_RE.match(tok):
                    facts.append(
                        ExtractedFact(
                            task_id=task_id,
                            context=context,
                            key="reference_code",
                            kind=SlotKind.SCALAR,
                            value=tok,
                            volatility=Volatility.VOLATILE if is_one_off else volatility,
                            confidence=0.88,
                            is_update=is_update,
                            is_one_off=is_one_off,
                            source_clause=clause,
                        )
                    )
                    break
            if not facts:
                qm = _QUOTED_LITERAL_RE.search(clause)
                if qm:
                    facts.append(
                        ExtractedFact(
                            task_id=task_id,
                            context=context,
                            key="literal_value",
                            kind=SlotKind.SCALAR,
                            value=qm.group(1),
                            volatility=Volatility.VOLATILE if is_one_off else volatility,
                            confidence=0.85,
                            is_update=is_update,
                            is_one_off=is_one_off,
                            source_clause=clause,
                        )
                    )

        return context, facts, providers

    def analyze_turn(
        self,
        user_message: str,
        tasks: Mapping[str, TaskSlot],
    ) -> TurnAnalysis:
        """Analyze a user message in 1 fused GPU RPC (or deterministic offline fallback)."""
        t0 = perf_counter()
        clauses = split_clauses_with_scope(user_message)
        if not clauses:
            return TurnAnalysis(
                turn_text=user_message,
                clauses=[],
                active_task_ids=[],
                active_contexts={},
                facts=[],
                turn_overrides={},
                negative_providers={},
                is_action_request=False,
            )

        rpc_out: dict[str, Any] | None = None
        used_modal = False
        if self.fused_rpc_fn is not None:
            catalog = self._build_task_catalog(tasks)
            rpc_out = self.fused_rpc_fn(
                turn_text=user_message,
                clauses=clauses,
                phase_a_hypotheses=list(PHASE_A_HYPOTHESES),
                phase_b_hypotheses=list(PHASE_B_HYPOTHESES),
                task_catalog=catalog,
                nli_other_thr=self.nli_other_thr,
                nli_hyp_thr=self.nli_hyp_thr,
                task_route_thr=self.task_route_thr,
            )
            used_modal = True

        phase_a_all = rpc_out.get("phase_a_scores", []) if rpc_out else []
        msg_scores = phase_a_all[-1] if (len(clauses) > 1 and len(phase_a_all) > len(clauses)) else None
        phase_b_map = rpc_out.get("phase_b_scores", {}) if rpc_out else {}
        routed_map = rpc_out.get("routed_tasks", {}) if rpc_out else {}

        clause_results: list[ClauseAnalysis] = []
        active_task_ids: list[str] = []
        active_contexts: dict[str, str] = {}
        all_facts: list[ExtractedFact] = []
        turn_overrides: dict[str, dict[str, Any]] = {}
        negative_providers: dict[str, list[str]] = {}
        any_action = False

        # Fallback message-level task route for follow-up clauses without explicit task words
        msg_lex_tid, _ = self._lexical_route_task(user_message, tasks)

        for idx, cl in enumerate(clauses):
            pa = phase_a_all[idx] if idx < len(phase_a_all) else None
            kept, is_update, conf = self._classify_phase_a(cl, pa, msg_scores)
            if not kept:
                clause_results.append(
                    ClauseAnalysis(
                        clause=cl,
                        kept=False,
                        task_id=None,
                        task_similarity=0.0,
                        volatility=Volatility.VOLATILE,
                        is_update=False,
                        is_one_off=False,
                        is_negative=False,
                        is_action_request=False,
                        confidence=0.0,
                    )
                )
                continue

            pb = phase_b_map.get(str(idx))
            vol, is_one_off, is_negative, is_action = self._classify_phase_b(cl, pb)
            any_action = any_action or is_action

            # Combine BGE-M3 route + lexical alias route
            rt = routed_map.get(str(idx), {})
            lex_tid, lex_sim = self._lexical_route_task(cl, tasks)
            emb_tid = rt.get("task_id")
            emb_sim = float(rt.get("similarity", 0.0))

            if emb_tid and (not lex_tid or emb_sim >= lex_sim):
                tid, tsim = emb_tid, emb_sim
            elif lex_tid:
                tid, tsim = lex_tid, lex_sim
            else:
                tid, tsim = msg_lex_tid, (0.45 if msg_lex_tid else 0.0)

            ctx, cl_facts, providers = self._extract_surface_facts(
                cl,
                task_id=tid,
                volatility=vol,
                is_update=is_update,
                is_one_off=is_one_off,
                is_negative=is_negative,
                confidence=conf,
            )

            if tid and tid not in active_task_ids:
                active_task_ids.append(tid)
            if tid and (ctx != "default" or tid not in active_contexts):
                active_contexts[tid] = ctx

            if is_negative and tid and providers:
                neg_list = negative_providers.setdefault(tid, [])
                for p in providers:
                    if p not in neg_list:
                        neg_list.append(p)

            for f in cl_facts:
                all_facts.append(f)
                if f.is_one_off and tid:
                    turn_overrides.setdefault(tid, {})[f.key] = f.value

            clause_results.append(
                ClauseAnalysis(
                    clause=cl,
                    kept=True,
                    task_id=tid,
                    task_similarity=tsim,
                    volatility=vol,
                    is_update=is_update,
                    is_one_off=is_one_off,
                    is_negative=is_negative,
                    is_action_request=is_action,
                    confidence=conf,
                    context=ctx,
                    facts=cl_facts,
                    mentioned_providers=providers,
                )
            )

        # Compute turn-level write-time governance scores (p_other, p_upd, p_pref)
        if rpc_out and "governance_scores" in rpc_out:
            gov = rpc_out["governance_scores"]
            p_other, p_upd, p_pref = float(gov[0]), float(gov[1]), float(gov[2])
        elif phase_a_all:
            ref_pa = msg_scores if msg_scores is not None else phase_a_all[0]
            p_other = float(ref_pa[H_OTHER]) if len(ref_pa) > H_OTHER else 0.0
            p_upd = max((float(pa[H_UPDATE]) for pa in phase_a_all if len(pa) > H_UPDATE), default=0.0)
            p_pref = max(
                (float(pb[HB_PREF_RULE]) for pb in phase_b_map.values() if len(pb) > HB_PREF_RULE),
                default=0.0,
            )
            # If every clause was dropped by NLI as third-party, reflect high p_other on the whole turn
            if clause_results and not any(c.kept for c in clause_results):
                p_other = max(p_other, max((float(pa[H_OTHER]) for pa in phase_a_all if len(pa) > H_OTHER), default=0.0))
        else:
            all_dropped = bool(clause_results) and not any(c.kept for c in clause_results)
            p_other = 0.90 if all_dropped else 0.0
            p_upd = 0.70 if has_correction_cue(user_message) else 0.0
            p_pref = 0.75 if _PREF_RULE_CUE_RE.search(user_message) else 0.0

        raw_emb = (rpc_out or {}).get("turn_embedding")
        turn_emb_fp16 = pack_fp16(raw_emb) if raw_emb else None

        return TurnAnalysis(
            turn_text=user_message,
            clauses=clause_results,
            active_task_ids=active_task_ids,
            active_contexts=active_contexts,
            facts=all_facts,
            turn_overrides=turn_overrides,
            negative_providers=negative_providers,
            is_action_request=any_action,
            p_other=p_other,
            p_upd=p_upd,
            p_pref=p_pref,
            turn_embedding_fp16=turn_emb_fp16,
            nli_ms=float((rpc_out or {}).get("nli_ms", 0.0)),
            route_ms=float((rpc_out or {}).get("route_ms", 0.0)),
            total_ms=(perf_counter() - t0) * 1000.0,
            used_modal_rpc=used_modal,
        )
