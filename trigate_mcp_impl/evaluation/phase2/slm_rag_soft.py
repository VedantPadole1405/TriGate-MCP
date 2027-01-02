"""Additive, non-destructive source-memory development controls.

Same chunks, hybrid retrieval and context budget as the saved RAG-BGE arm.
No mandatory schema extraction, no generative memory calls. Source evidence
is not a verified user fact; semantic scores never authorize a write or delete.
"""
from __future__ import annotations
from dataclasses import replace, asdict
from time import perf_counter
from pathlib import Path
from hashlib import sha256
import inspect, json, math
from core.models import Candidate, Memory, Decision, MISSING
from core.orchestrator import TriGateEngine
from gates.output_gate import OutputGate
from .slm_rag_control import (RagControlBackend, Stages, chunks, explicit_slot,
    source_view, _jsonable, ENTITY, PREFIX, CHANGE, CONTEXT_CHARS, DENSE_WEIGHT,
    ZERO, bm25, progress)
from .slm_extractor_v7 import classify_attribution, THIRD_PARTY, HYPOTHETICAL

ARMS = ('RAG-BGE+FG', 'RAG-BGE+IG+FG', 'RAG-BGE+Soft-NLI', 'TriGate-RAG-Soft')
STAGES = {
    ARMS[0]: Stages(False, False, True, False),
    ARMS[1]: Stages(False, True, True, False),
    ARMS[2]: Stages(True, False, False, False),
    ARMS[3]: Stages(True, True, True, True),
}
# Fixed development setting, not a calibrated posterior or tuned benchmark value.
ATTRIBUTION_WEIGHT = .15


def attribution_support(text, p):
    """A bounded ranking heuristic, not a probability of verified ownership."""
    if set(p) != {'self', 'other', 'hyp', 'update', 'negated'} or not all(
        isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in p.values()
    ):
        raise ValueError('Invalid NLI scores')
    score = .5 + .5 * (p['self'] - max(p['other'], p['hyp']))
    # A third-party/hypothetical query can still need that text. Down-rank,
    # do not delete; a clear lexical cue never licenses a slot mutation.
    if THIRD_PARTY.search(text) or HYPOTHETICAL.search(text):
        score = min(score, .10)
    return score


def lexical_slot(text):
    """Identical narrow correction evidence in all three FG arms.

    Reuse the original source control parser. No NLI confidence is required
    to recognize a literal slot, and NLI alone cannot authorize changes.
    Explicit third-party/hypothetical markers disable slot reconciliation,
    but the unverified source remains available as original text.
    """
    if THIRD_PARTY.search(text) or HYPOTHETICAL.search(text):
        return None, {'accepted': False, 'correction': False}
    s = text.strip().rstrip('.').strip()
    e = ENTITY.match(s)
    if e:
        s = s[e.end():]
    prefix = PREFIX.match(s)
    if prefix:
        s = s[prefix.end():]
    attr = {'accepted': True, 'correction': bool(prefix or CHANGE.fullmatch(s))}
    slot = explicit_slot(text, attr)
    return slot, attr


class RagSoftBackend(RagControlBackend):
    def __init__(self, *, full_catalog, path, top_k, ig_threshold, arm, models=None):
        if arm not in STAGES:
            raise ValueError('Unknown soft-control arm')
        # Initialize original source backend with no NLI or hard semantic filtering.
        super().__init__(full_catalog=full_catalog, path=path, top_k=top_k,
                         ig_threshold=ig_threshold, arm='RAG-BGE', models=models)
        self.arm = arm
        self.stages = STAGES[arm]
        model = self.enc.models
        if self.stages.nli and hasattr(model, 'ensure_nli'):
            model.ensure_nli()
        # The actual IG still requires a matching valid synthetic text field,
        # scope, freshness, durable intent, provenance and host write policy.
        # Only its soft field relevance floor is removed (not the gate equation).
        self.config = replace(self.config, min_field_relevance=0.0)
        self.engine = TriGateEngine(self.enc.vector, self.policy, self.config, self.slots)
        self.ig = self.engine.ig
        # Use original rules-only OG resolution (hard eligibility). The new
        # attribution score is a retrieval term, NOT an OG threshold or a grant.
        self.og_config = replace(self.config, rules_only=True)
        self.og = OutputGate(self.og_config, self.policy)
        self.metadata.pop('weighted_og_config', None)
        self.metadata.update(arm=arm, stages=asdict(self.stages),
            gate_config=_jsonable(asdict(self.config)),
            hard_og_config=_jsonable(asdict(self.og_config)),
            models=model.metadata() if hasattr(model, 'metadata') else {'mock': True},
            attribution_weight=ATTRIBUTION_WEIGHT if self.stages.nli else 0.0,
            attribution_policy='No NLI admission cutoff. Bounded support = .5 + .5*(self-max(other,hyp)); explicit third-party/hypothetical capped at .10. Store scores, rank only.',
            slot_policy='Same narrow literal slot parser as previous controls; explicit lexical corrections only; no NLI filter; third-party/hypothetical text not a slot mutation; unresolved conflicts blocked.',
            context_policy='Same chronological list of original chunks, top_k and character budget; no argument hints or added metadata in reader context; no deduplication change.',
            source_hashes={name:sha256(Path(inspect.getfile(type(obj))).read_bytes()).hexdigest()
                           for name,obj in [('ig',self.ig),('fg',self.engine.fg),('og',self.og),('engine',self.engine)]})
        (self.path/'rag_control_metadata.json').write_text(json.dumps(self.metadata,indent=2),encoding='utf-8')

    def add(self, msg, now):
        self._open()
        self.turn += 1
        start = perf_counter(); entries=[]; gates=[]
        for i, chunk in enumerate(chunks(msg)):
            key=f'source::{self.turn:08d}:{i:04d}'
            e={'clause':chunk,'source_id':key,'turn':self.turn,'nli':None,
               'decision':'raw','ig_admitted':False}
            support=None; attr=None
            if self.stages.nli:
                probs=self.enc.nli(chunk)
                support=attribution_support(chunk,probs)
                attr=classify_attribution(chunk,probs)  # diagnostic only
                e.update(nli=probs,attribution=attr,attribution_support=support,
                         decision='soft_nli_retained')
            # Confidence here represents literal source provenance, not
            # verified truth/ownership. NLI metadata is separate from FG.
            source=Memory(key,chunk,self.scope,now,1.0,'user')
            if self.stages.ig:
                view,_=source_view(key)
                d=self.ig.decide(Candidate(source,'new',True),chunk,(view,),
                    self.sources.snapshot(self.ctx,self.policy),self.ctx,now,
                    self.enc.similarity,set())
                gates.append(asdict(d))
                if d.action!='Insert':
                    e['decision']='reject_ig';entries.append(e);continue
            self.sources._put(source);e['ig_admitted']=True
            self.meta[key]={'turn':self.turn,'chunk':i}
            if self.stages.nli:
                self.meta[key].update(nli=probs,attribution=attr,attribution_support=support)
            if self.stages.fg:
                slot,lexical=lexical_slot(chunk)
                if slot is not None:
                    e['slot']={'key':slot.key,'role':slot.role,'entity':slot.entity,'negative':slot.negative}
                    e['slot_evidence']=lexical
                    self._reconcile(slot,source,lexical,now,gates)
            entries.append(e)
            self.enc.prewarm([chunk])
        self.last_audit={'rag_chunks':entries,'gate_audit':gates,'encoder_metrics':self.enc.metrics(),
                         'memory_path_wall_ms':(perf_counter()-start)*1000}
        progress(f'{self.arm} write {self.turn}: {(perf_counter()-start)*1000:.0f} ms')
        return dict(ZERO)

    def retrieve(self,query,now):
        self._open();start=perf_counter();audit=[]
        active=[m for m in self.sources.snapshot(self.ctx,self.policy) if m.active and self.config.fresh(m,now)]
        docs=[m.value for m in active];self.enc.prewarm([query,*docs])
        lex=bm25(query,docs);ranked=[]
        for m,l in zip(active,lex):
            dense=self.enc.similarity(query,m.value)
            base=DENSE_WEIGHT*dense+(1-DENSE_WEIGHT)*l
            support=self.meta[m.key].get('attribution_support')
            score=(1-ATTRIBUTION_WEIGHT)*base+ATTRIBUTION_WEIGHT*support if self.stages.nli else base
            ranked.append((m,score,base,support))
        ranked.sort(key=lambda x:(-x[1],-x[0].timestamp,x[0].key))
        chosen=[];used=0;eligible=[];examined=0
        desc='Evidence relevant to routed tools: '+'; '.join(f'{t.name} {t.description[:160]}' for t in self.tools) if self.tools else 'User conversation evidence for the current query'
        for m,score,base,support in ranked:
            examined+=1
            if self.stages.og:
                view,field=source_view(m.key,desc)
                v,_=self.og.resolve(view,field,[m],query,self.ctx,now,self.enc.similarity,self.sources._conflicts,local:=[])
                audit.extend(asdict(a) for a in local)
                # Original rules-only OG may not emit a decision on its own.
                audit.append(asdict(Decision('OG',m.key,'Admit' if v is not MISSING else 'Reject',None,
                    reason='hard contextual eligibility; attribution used only for ranking')))
                if v is MISSING:continue
            eligible.append(m.key)
            if len(chosen)>=self.top_k or used+len(m.value)>CONTEXT_CHARS:continue
            chosen.append(m);used+=len(m.value)
            if len(chosen)>=self.top_k:break
        chosen.sort(key=lambda m:(m.timestamp,m.key));context=[m.value for m in chosen]
        self.last_audit={'gate_audit':audit,'active_sources':[m.value for m in active],
            'ranked_source_ids':[m.key for m,_,_,_ in ranked],
            'rank_scores':[{'source_id':m.key,'score':score,'base':base,'attribution_support':support} for m,score,base,support in ranked],
            'eligible_source_ids_examined':eligible,'retrieved_source_ids':[m.key for m in chosen],
            'retrieved_context':context,'retrieval_budget':{'active_chunks':len(active),'selected_chunks':len(chosen),
                'selected_chars':used,'top_k':self.top_k,'max_context_chars':CONTEXT_CHARS,
                'unselected_active_chunks':len(active)-len(chosen),'examined_chunks':examined},
            'encoder_metrics':self.enc.metrics(),'memory_path_wall_ms':(perf_counter()-start)*1000}
        return context,dict(ZERO)
