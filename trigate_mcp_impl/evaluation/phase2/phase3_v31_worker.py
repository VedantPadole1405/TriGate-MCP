"""Experimental v3.1: gated, typed observations with delayed schema alignment.
Runs in the same isolated local process as v3. No reader, OpenAI client or gold.
Never modifies the existing Phase3 checkout or the v3 worker on disk.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import re
from pathlib import Path

# This also sets the Phase3 repository first on sys.path and reserves RPC stdout.
import phase3_v3_worker as base

import numpy as np
from core.models import Candidate, Memory, Scope
from core.orchestrator import TriGateEngine
from memory.memory_store import MemoryStore
from phase3.stage3_extractor import (
    encode_scoped_key, has_attribution_or_hypothetical_cue,
    has_correction_cue, normalize_slug, _values_equal,
)
from phase3_v3.slm_extractor import TriGateSlmExtractor

WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# Exact literal spans; skip dates, identifiers, ranges and substrings of words.
NUMBER = re.compile(r"(?<![\w./:+-])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w/:+-]|\.\d)")
NUMBER_WORDS = dict(zero=0, one=1, two=2, three=3, four=4, five=5,
                    six=6, seven=7, eight=8, nine=9, ten=10,
                    eleven=11, twelve=12, thirteen=13, fourteen=14,
                    fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19)
WORD_NUMBER = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.I)
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Refuse standalone number words within a compound expression rather than infer incorrectly.
COMPOUND_NUMBER = re.compile(r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b", re.I)
RANGE = re.compile(r"\b(?:between\s+\d+|\d+\s*(?:-|–|to)\s*\d+)\b", re.I)
GENERIC = {"id", "name", "value", "key", "number", "count", "type", "query",
           "text", "date", "location", "code", "item", "data", "input", "output",
           "field", "entity", "user", "parameter", "unknown", "other"}
STOP = GENERIC | {"i", "my", "me", "we", "our", "the", "a", "an", "is", "are",
                 "was", "were", "of", "to", "for", "and", "or", "in", "on", "at",
                 "with", "have", "has", "be", "only", "actually", "please", "going",
                 "make", "change", "use", "want", "need", "about", "there", "it",
                 "this", "that", "now", "will", "do", "can"}
ENTITY_LABELS = {"company", "organization", "product", "brand", "platform",
                 "service", "person", "symbol", "symbols"}
# Extra conservative filter for the observation sidecar only. Native v3 stays unchanged.
NEGATIVE = re.compile(r"\b(?:not|never|no longer|instead of|rather than|without|except|not mine)\b", re.I)
EXPLICIT_UPDATE = re.compile(r"\b(?:actually|correction|correct(?:ion)? to|change|update|replace|switch|now only|make it|instead)\b", re.I)

MIN_SPAN = .65
MIN_SEMANTIC_COS = .80
MIN_MARGIN = .08
MAX_OBSERVATIONS_PER_TURN = 12
MAX_ADDED_HINTS = 12
MAX_ADDED_PER_TOOL = 3
# Ordinarily exact anchored evidence wins over a semantic-only candidate.
# Cross-schema binding requires an unusually strong match and an unambiguous role.
CONFIG = {"min_span": MIN_SPAN, "min_semantic_cos": MIN_SEMANTIC_COS,
          "min_margin": MIN_MARGIN, "max_observations_per_turn": MAX_OBSERVATIONS_PER_TURN,
          "max_added_hints": MAX_ADDED_HINTS, "max_added_per_tool": MAX_ADDED_PER_TOOL}


def role_tokens(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if len(w) > 4 and w.endswith("ies"): w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")): w = w[:-1]
        out.append(w)
    return tuple(out)


def role_string(text):
    return " ".join(role_tokens(text))


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den else -1.


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def local_role(clause, start, end, schema_roles, label, numeric):
    """Prefer an explicit schema-name phrase adjacent to the literal, not a guessed field."""
    left = role_tokens(clause[:start])[-5:]
    right = role_tokens(clause[end:])[:5]
    matches = []
    for words, side in ((left, "left"), (right, "right")):
        # Maximum three-word explicit field names; closest occurrence wins.
        for i in range(len(words)):
            for n in range(1, min(3, len(words)-i)+1):
                seq = tuple(words[i:i+n])
                if seq not in schema_roles:
                    continue
                distance = len(words)-i-n if side == "left" else i
                matches.append((distance, -n, " ".join(seq)))
    if matches:
        matches.sort()
        best = matches[0]
        tied = {m[2] for m in matches if m[:2] == best[:2]}
        if len(tied) == 1:
            return best[2], True
    role = role_string(label)
    if role and role not in GENERIC and not numeric:
        return role, False
    # Preserve a numerical literal with a nearby content noun even without an exact schema anchor.
    if numeric:
        for w in (*right[:2], *reversed(left[-2:])):
            if w not in STOP and w.isalpha() and w not in NUMBER_WORDS:
                return w, False
    return "", False


class CapturingExtractor(TriGateSlmExtractor):
    """Read-only hook on native v3 NLI-approved clauses. Native output stays untouched."""
    def _build_candidates_from_clauses(
        self, message, kept_clauses, ctx, now, active_memories, fields_list,
        clause_vecs, span_vecs, field_vecs, stats, shortlisted_tools=(),
    ):
        self.captured = [
            (clause, bool(updated), float(conf), [dict(s) for s in spans], np.asarray(vec, dtype=np.float32))
            for (clause, updated, conf, spans), vec in zip(kept_clauses, clause_vecs)]
        return super()._build_candidates_from_clauses(
            message, kept_clauses, ctx, now, active_memories, fields_list,
            clause_vecs, span_vecs, field_vecs, stats, shortlisted_tools=shortlisted_tools)


def evidence_spans(clause, spans, extractor):
    """Return exact source spans with typed values. No parsing that invents a value."""
    found, occupied = [], []
    def add(start, end, label, value, conf):
        interval = (int(start), int(end))
        if interval[0] < 0 or interval[1] > len(clause) or interval[0] >= interval[1]:
            return
        raw = clause[interval[0]:interval[1]]
        if not raw.strip() or any(overlap(interval, v) for v in occupied):
            return
        if len(raw) > 120:
            return
        occupied.append(interval)
        found.append((interval[0], interval[1], label, value, float(conf)))
    for m in ISO_DATE.finditer(clause):
        add(m.start(), m.end(), "date", m.group(), .98)
    # Native regex spans retain codes/IDs. Map back to literal source, not normalized text.
    for sp in extractor._extract_structured_code_spans(clause):
        txt = str(sp.get("text") or "")
        i = clause.casefold().find(txt.casefold())
        if i >= 0 and txt:
            add(i, i+len(txt), str(sp.get("label") or "entity"), clause[i:i+len(txt)], sp.get("score", .90))
    if not RANGE.search(clause):
        for m in NUMBER.finditer(clause):
            raw = m.group().replace(",", "")
            # Decimal conversion preserves sign; no implicit currency/unit conversion.
            try:
                value = float(raw) if "." in raw else int(raw)
                if isinstance(value, float) and not np.isfinite(value):
                    continue
                # Digit strings with significant leading zero are identifiers, not counts.
                if raw.lstrip("+-").startswith("0") and len(raw.lstrip("+-")) > 1 and "." not in raw:
                    continue
                add(m.start(), m.end(), "number", value, .95)
            except ValueError:
                pass
        if not COMPOUND_NUMBER.search(clause):
            for m in WORD_NUMBER.finditer(clause):
                add(m.start(), m.end(), "number", NUMBER_WORDS[m.group().lower()], .95)
    for sp in sorted(spans, key=lambda x: -float(x.get("score", 0.))):
        text = str(sp.get("text") or "").strip()
        label = str(sp.get("label") or "entity").lower()
        if float(sp.get("score", 0.)) < MIN_SPAN or not text or label == "number":
            continue
        i, j = int(sp.get("start", -1)), int(sp.get("end", -1))
        if not (0 <= i < j <= len(clause) and clause[i:j].strip() == text):
            # Accept only a unique verbatim span when offsets are unavailable.
            i = clause.find(text)
            if i < 0 or clause.find(text, i+1) >= 0:
                continue
            j = i + len(text)
        if text.lower() in STOP:
            continue
        add(i, j, label, clause[i:j].strip(), sp.get("score", 0.))
    return found


def stable_entity(spans, value):
    # Only an explicit, separately named entity can create a non-self namespace.
    entities = sorted({normalize_slug(str(s.get("text") or ""), default="self") for s in spans
                       if str(s.get("label") or "").lower() in ENTITY_LABELS
                       and float(s.get("score", 0.)) >= .75
                       and str(s.get("text") or "").casefold() != str(value).casefold()})
    if len(entities) > 1:
        return None
    return entities[0] if entities else "self"


class ObservationCase(base.Case):
    @classmethod
    async def create(cls, specs, ig_threshold, phase2_top_k):
        self = await super().create(specs, ig_threshold, phase2_top_k)
        self.extractor = CapturingExtractor(
            self.short, nli_fn=self.enc.nli_score, gliner_fn=self.enc.extract_spans,
            fused_fn=self.fused, ingest_top_k=12, scoped_keys=True,
            allow_open_keys=True, default_scope_level="persistent")
        self.obs_store = MemoryStore()
        self.obs_engine = TriGateEngine(self.embedder, self.policy, self.cfg, store=self.obs_store)
        self.obs_meta = {}
        self.schema_roles = {role_tokens(f.name) for t in self.tools for f in t.fields
                             if role_tokens(f.name) and role_string(f.name) not in GENERIC}
        self.meta.update(
            variant="TriGate-SLM experimental v3.1 typed observation sidecar + delayed binding (Phase2 protocol)",
            v31_config=CONFIG,
            v31_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            observation_policy="NLI accepted clauses, exact source literals, separate original IG/FG store; stable role/entity keys; explicit anchored correction only",
            query_binding_policy="shared shortlist unchanged; schema-validated missing hints only; no native-hint overwrite; conflict/ambiguity rejection",
            storage="combined logical native + observation payload; shared encoder cache not physical storage",
            post_reader="unchanged Phase2 reader/scorer; no post-reader argument fill",
        )
        return self

    def _observation_proposals(self, now):
        proposals = []
        scope = Scope(self.ctx.user, self.ctx.account, "persistent")
        for clause, nli_update, confidence, spans, c_vec in getattr(self.extractor, "captured", []):
            # Never let an auxiliary observation bypass native attribution; additional fail-closed checks.
            if has_attribution_or_hypothetical_cue(clause) or NEGATIVE.search(clause):
                continue
            domains = self.short.infer_query_domains(clause, c_vec, top_n=1)
            clause_domain = domains[0] if domains else "general"
            for start, end, label, value, span_conf in evidence_spans(clause, spans, self.extractor):
                domain = clause_domain
                numeric = type(value) in (int, float)
                role, anchored = local_role(clause, start, end, self.schema_roles, label, numeric)
                if not role:
                    continue
                entity = stable_entity(spans, value)
                if entity is None:
                    continue
                role_slug = normalize_slug(role, default="observation")
                # Unanchored observations are value-specific: never conflate two generic cities/codes.
                base_key = "observation_" + role_slug
                if not anchored:
                    base_key += "_" + sha256(base.dump(value).encode()).hexdigest()[:10]
                key = encode_scoped_key(domain, entity, base_key)
                # Stable role/entity reconciliation: permit a general-domain correction to attach
                # to a single previously observed exact role, but never guess between entities.
                explicit = bool(anchored and EXPLICIT_UPDATE.search(clause) and has_correction_cue(clause))
                # Explicit cue is allowed to rescue a weak NLI update score only on an existing,
                # unique exact anchor. A new observation still has ordinary evidence.
                matches = [(ident, m) for ident, m in self.obs_store._records.items()
                           if self.obs_meta.get(ident, {}).get("anchored")
                           and self.obs_meta[ident]["role"] == role
                           and self.obs_meta[ident]["entity"] == entity
                           and (self.obs_meta[ident]["domain"] == domain
                                or domain == "general" or self.obs_meta[ident]["domain"] == "general")]
                if explicit and len(matches) == 1:
                    key = matches[0][1].key
                    domain = self.obs_meta[matches[0][0]]["domain"]
                existing = self.obs_store._records.get((key, scope))
                if existing is None:
                    evidence = "new"
                elif _values_equal(existing.value, value):
                    evidence = "verified"
                elif explicit and anchored and len(matches) <= 1:
                    evidence = "correction"
                else:
                    evidence = "ambiguous"
                mem = Memory(key, value, scope, now, min(confidence, span_conf), "user")
                meta = {"role": role, "anchored": anchored, "entity": entity, "domain": domain,
                        "label": label, "literal": clause[start:end], "evidence": clause[:400],
                        "timestamp": now, "source": "user", "correction": evidence == "correction",
                        "nli_update": nli_update}
                proposals.append((Candidate(mem, evidence=evidence, durable_intent=True), meta))
        # Never choose one of several same-turn values for the same identity based on list order.
        groups = defaultdict(list)
        for cand, meta in proposals:
            groups[cand.memory.identity].append((cand, meta))
        out = []
        for entries in groups.values():
            if len({base.dump(c.memory.value) for c, _ in entries}) != 1:
                # Conflicting new values: abstain; if an older observation exists, send an
                # ambiguous candidate through FG to quarantine it rather than silently reuse it.
                older = self.obs_store._records.get(entries[0][0].memory.identity)
                if older is not None:
                    differing = next((pair for pair in entries if not _values_equal(pair[0].memory.value, older.value)), None)
                    if differing:
                        c, m = differing
                        out.append((replace(c, evidence="ambiguous"), m))
                continue
            out.append(max(entries, key=lambda pair: pair[0].memory.confidence))
        return out[:MAX_OBSERVATIONS_PER_TURN]

    async def add(self, message, now, names):
        self.extractor.captured = []
        result = await super().add(message, now, names)
        proposals = self._observation_proposals(now)
        decisions = []
        for cand, meta in proposals:
            # Use the native v3 projection helper and unchanged IG/FG, including its hard relevance checks.
            gate_tools = base.project_tools_for_scoped_candidates_v3([], [cand], [])
            intent = meta["evidence"]
            await self.embedder.aprecompute([intent, cand.memory.semantic_text]
                + [t.semantic_text for t in gate_tools]
                + [f.semantic_text for t in gate_tools for f in t.all_fields])
            turn = self.obs_engine.process(intent, [cand], gate_tools, self.ctx, now=now)
            decisions.extend(asdict(d) for d in turn.decisions)
            stored = self.obs_store._records.get(cand.memory.identity)
            if (stored is not None and stored.active and stored.timestamp == now
                    and _values_equal(stored.value, cand.memory.value)
                    and stored.identity not in self.obs_store._conflicts):
                self.obs_meta[stored.identity] = meta
        result["audit"]["v31_observations"] = [
            {"key": c.memory.key, "value": c.memory.value, "candidate_evidence": c.evidence, **m}
            for c, m in proposals]
        result["audit"]["v31_observation_gate_decisions"] = decisions
        self.last_audit = result["audit"]
        return result

    async def retrieve(self, query, now, names):
        result = await super().retrieve(query, now, names)
        hints = result["context"]["tool_hints"]
        # Re-run only the observation store's native lifecycle logic, no write candidates.
        # Freshness/authorization/trust are also checked for every candidate below.
        self.obs_engine.process(query, [], [], self.ctx, now=now)
        available = [(m, self.obs_meta[m.identity]) for m in self.obs_store.snapshot(self.ctx, self.policy)
                     if m.active and m.identity in self.obs_meta and m.identity not in self.obs_store._conflicts
                     and self.cfg.fresh(m, now) and not self.policy.revoked(m, self.ctx)
                     and self.ctx.matches(m.scope) and self.policy.can_read(m, self.ctx)]
        if not available:
            result["audit"]["v31_added_hints"] = []
            return result
        q_vec = np.asarray((await self.embedder.aembed_many([query]))[0], dtype=np.float32)
        domains = set(self.short.infer_query_domains(query, q_vec))
        query_words = set(role_tokens(query))
        tools = [self.by_name[n] for n in names]
        field_texts = { (t.name, f.name): f"{role_string(f.name)}: {f.description[:240]}"
                        for t in tools for f in t.fields}
        role_texts = {m.identity: f"{o['role']}: {o['label']}" for m, o in available}
        await self.embedder.aprecompute(list(field_texts.values()) + list(role_texts.values()))
        proposed = []
        for rank, tool in enumerate(tools):
            existing_hints = (hints.get(tool.name) or {}).get("argument_hints", {})
            target_domains = set(self.short.tool_domains_by_name.get(tool.name, ())) | domains
            required = set(tool.input_schema.get("required", ()))
            by_field, by_observation = defaultdict(list), defaultdict(list)
            for f in tool.fields:
                if f.name in existing_hints:
                    continue  # Critical: preserve native v3 arguments, never overwrite by similarity.
                field_role = role_string(f.name)
                if not field_role:
                    continue
                fv = self.embedder(field_texts[(tool.name, f.name)])
                for m, o in available:
                    if o["domain"] not in target_domains and o["domain"] != "general":
                        continue
                    if o["entity"] != "self" and not (set(role_tokens(o["entity"])) & query_words):
                        continue
                    # Original OG hard policy on projected exact observation key, plus original field policy.
                    projected = replace(f, key=m.key)
                    if (not self.obs_engine.og.valid(m, tool, projected, self.ctx, now)
                            or not self.policy.can_disclose(m, tool, f, self.ctx)
                            or not self.policy.trusted(m, f, self.ctx)
                            or not tool.accepts(f, m.value)):
                        continue
                    # Do not bind another observation into an unresolved role conflict.
                    if any(self.obs_meta.get(cid, {}).get("role") == o["role"]
                           and self.obs_meta.get(cid, {}).get("entity") == o["entity"]
                           and self.obs_meta.get(cid, {}).get("domain") == o["domain"]
                           for cid in self.obs_store._conflicts):
                        continue
                    exact = bool(o["role"] == field_role and o["anchored"])
                    sim = cosine(self.embedder(role_texts[m.identity]), fv)
                    # Broad field names (e.g. id/name/count) require explicit anchor, never semantic-only guesses.
                    if not exact and (field_role in GENERIC or sim < MIN_SEMANTIC_COS):
                        continue
                    score = (1.20 + .10 * m.confidence) if exact else (sim * .90 + .10 * m.confidence)
                    item = (score, f.name, m, o, exact)
                    by_field[f.name].append(item)
                    by_observation[m.identity].append(item)
            # Bidirectional ambiguity rejection and one observation per field per selected tool.
            for fname, items in by_field.items():
                items.sort(key=lambda x: -x[0])
                best = items[0]
                runnerup = next((x for x in items[1:] if not _values_equal(x[2].value, best[2].value)), None)
                if runnerup and best[0] - runnerup[0] < MIN_MARGIN:
                    continue
                competitors = sorted(by_observation[best[2].identity], key=lambda x: -x[0])
                if competitors[0][1] != fname or (len(competitors)>1 and competitors[0][0]-competitors[1][0] < MIN_MARGIN):
                    continue
                proposed.append((fname in required, best[0], rank, tool.name, fname, best[2], best[3], best[4]))
        proposed.sort(key=lambda x: (-int(x[0]), -x[1], x[2], x[4]))
        added, by_tool_count = [], defaultdict(int)
        for _, score, rank, name, field, m, meta, exact in proposed:
            if len(added) >= MAX_ADDED_HINTS:
                break
            if by_tool_count[name] >= MAX_ADDED_PER_TOOL:
                continue
            existing = hints.setdefault(name, {}).setdefault("argument_hints", {})
            if field in existing:
                continue
            existing[field] = m.value
            by_tool_count[name] += 1
            added.append({"tool": name, "field": field, "value": m.value, "observation_key": m.key,
                          "score": score, "exact_role": exact, "evidence": meta["literal"]})
        result["audit"]["v31_added_hints"] = added
        # Same context keys and same common reader. No raw auxiliary observation pool is exposed.
        result["audit"]["retrieved_context"] = result["context"]
        self.last_audit = result["audit"]
        return result

    def snapshot(self):
        native = super().snapshot()
        records = []
        for ident, m in self.obs_store._records.items():
            data = asdict(m)
            if m.expires_at == float("inf"):
                data["expires_at"] = None
            data["observation_meta"] = self.obs_meta.get(ident)
            data["conflict"] = ident in self.obs_store._conflicts
            data["reuse"] = self.obs_store._reuse.get(ident, [])
            data["last_reuse"] = self.obs_store._last_reuse.get(ident)
            records.append(data)
        obs_bytes = len(base.dump(records).encode("utf-8"))
        active = sum(m.active for m in self.obs_store._records.values())
        native.update(native_records=native["stored_records"], native_serialized_bytes=native["serialized_records_bytes"],
                      observation_records=len(records), active_observations=active,
                      observation_serialized_bytes=obs_bytes,
                      observation_conflicts=len(self.obs_store._conflicts))
        native["stored_records"] += len(records)
        native["active_records"] += active
        native["serialized_records_bytes"] += obs_bytes
        return native


if __name__ == "__main__":
    base.Case = ObservationCase
    asyncio.run(base.main())
