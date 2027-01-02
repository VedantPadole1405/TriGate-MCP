"""Persistent, isolated Phase 3 v3 worker. JSONL over stdin/stdout, logs on stderr."""
from __future__ import annotations
import asyncio
import ast
from collections import defaultdict
from copy import copy
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

ROOT = Path.cwd().resolve()
GATE_ROOT = ROOT
if __name__ == "__main__" or not __package__:
    if "--implementation-gates" in sys.argv[1:]:
        GATE_ROOT = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(GATE_ROOT), str(ROOT)]
    WIRE = sys.stdout
    sys.stdout = sys.stderr

import numpy as np
from core.config import GateConfig
from core.models import Context, Tool
from core.orchestrator import TriGateEngine
from memory.memory_store import MemoryStore
from phase3.schema_utils import make_canonical_keys
from phase3.stage3_extractor import (
    CachedBatchEmbedder, ToolShortlister, decode_scoped_key, resolve_hierarchical_hints,
)
from phase3_v3.slm_extractor import TriGateSlmExtractor
if __package__:
    from . import phase3_v3_local_encoders as local_encoders
    from . import phase3_v3_local_helpers as helpers
else:
    import phase3_v3_local_encoders as local_encoders
    import phase3_v3_local_helpers as helpers

# The v3.1 RPC worker also uses these names from this module.
LocalEncoderService = local_encoders.LocalEncoderService
default_policy = helpers.default_policy
project_tools_for_scoped_candidates_v3 = helpers.project_tools_for_scoped_candidates_v3
_rank_hybrid_snippets = helpers._rank_hybrid_snippets
_measure_store_memory_bytes = helpers._measure_store_memory_bytes

ZERO = {"internal_input_tokens": 0, "internal_output_tokens": 0, "internal_model_calls": 0}

def debug_log(event, payload):
    path = os.environ.get("TRIGATE_DEBUG_LOG")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(
            {"event": event, **payload},
            ensure_ascii=False,
            default=str
        ) + "\n")

PREFIX = "TRIGATE_V3_RPC "
ENCODERS = None
INDEXES = {}
STATE = None


# Lock the copied local helper/encoder implementations to the source methods inspected.
# Source hashes normalize line endings and trailing whitespace (Windows autocrlf safe).
EXPECTED_FUNCTIONS = {('phase3/eval_mem2act.py', '_rank_hybrid_snippets'): '9d7517a63cf87df2c991158dcb1f6f75115eb08514568c527442022f9f435a4f',
 ('phase3/eval_mem2act.py', 'default_policy'): '8b07b39c7bbcda6f4f11156a658678385863078ef2a5f60125995557e27d5610',
 ('phase3_v3/eval_mem2act_v3.py', '_measure_store_memory_bytes'): '1795c88b9a389e460fc2712c5db11bd7cb662ed07bca272a444f7777964bf8c4',
 ('phase3_v3/eval_mem2act_v3.py', 'project_tools_for_scoped_candidates_v3'): '00ddf877971bb4339bf2bacc0899dd65e848bacfd3e617ec4948272bbdc9d51f',
 ('phase3_v3/modal_services_v3.py', 'SlmEncoderService.analyze_clauses_fused'): '10c952192784d9adc03fd2c522d8d473ef63c307e0cc99e6266642aba5274ec0',
 ('phase3_v3/modal_services_v3.py', 'SlmEncoderService.embed_batch'): '3722dc953fdd6d60cdab0af58c9cfbe905f2577de382605ab239281cc87fe8e1',
 ('phase3_v3/modal_services_v3.py', 'SlmEncoderService.extract_spans'): 'c55eecd95a73a954534870b272aea47f7d23065f0541e41a7fb294cbe76fca8e',
 ('phase3_v3/modal_services_v3.py', 'SlmEncoderService.nli_score'): '67c80e6f5938642bbd89350ebff5e462acae8d6d5bb24e431cd0605586227f5d'}


def validate_source(root=ROOT):
    for (file, name), expected in EXPECTED_FUNCTIONS.items():
        source = (root / file).read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        body = tree.body
        if "." in name:
            cls, fn = name.split(".")
            body = next(x.body for x in body if isinstance(x, ast.ClassDef) and x.name == cls)
        else:
            fn = name
        node = next(x for x in body if isinstance(x, ast.FunctionDef) and x.name == fn)
        normalized = "\n".join(l.rstrip() for l in source.splitlines()[node.lineno-1:node.end_lineno])
        actual = sha256(normalized.encode()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Phase3 source differs from bridge reference: {file}:{name}. "
                               "Use the matching phase3 checkout or update the bridge before benchmarking.")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def get_encoders():
    global ENCODERS
    if ENCODERS is None:
        ENCODERS = LocalEncoderService()
    return ENCODERS


def revision(root=ROOT):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hashes():
    paths = [
        "phase3_v3/slm_extractor.py", "phase3_v3/eval_mem2act_v3.py",
        "phase3_v3/modal_services_v3.py", "phase3/stage3_extractor.py", "phase3/schema_utils.py",
    ]
    source_paths = [ROOT / p for p in paths]
    if GATE_ROOT == ROOT:
        source_paths.extend(ROOT / p for p in (
            "core/config.py", "core/models.py", "core/orchestrator.py", "memory/memory_store.py",
        ))
        source_paths.extend((ROOT / "gates").glob("*.py"))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in source_paths if p.is_file()}


def implementation_gate_hashes():
    modules = ("core.config", "core.embeddings", "core.models", "core.orchestrator", "gates.input_gate",
               "gates.forget_gate", "gates.output_gate", "memory.memory_store", "memory.parameter_matcher")
    hashes = {}
    for name in modules:
        path = Path(import_module(name).__file__).resolve()
        if not path.is_relative_to(GATE_ROOT):
            raise RuntimeError(f"Expected {name} in {GATE_ROOT}, loaded {path}")
        hashes[str(path.relative_to(GATE_ROOT))] = sha256(path.read_bytes()).hexdigest()
    return hashes


async def schema_index(specs, enc):
    # Shared across cases ONLY for schema/domain text, never for user text or memories.
    signature = sha256(dump(specs).encode()).hexdigest()
    if signature not in INDEXES:
        tools = [Tool.from_mcp(s, keys=make_canonical_keys(s)) for s in specs]
        e = CachedBatchEmbedder(enc.embed_batch)
        short = ToolShortlister(tools, e, precompute_sync=False)
        print("[v3 local] Building schema-only BGE index", flush=True)
        await short.abuild_index()
        # One catalog cache is enough for this evaluator; bound RAM with varying registries.
        INDEXES.clear()
        INDEXES[signature] = (short, dict(e._cache), e.stats())
    original, schema_vecs, stats = INDEXES[signature]
    e = CachedBatchEmbedder(enc.embed_batch, max_entries=max(32768, len(schema_vecs) + 8192))
    for key, val in schema_vecs.items():
        e._put(key, val)
    short = copy(original)
    short.embedder = e
    return short, e, stats


class Case:
    @classmethod
    async def create(cls, specs, ig_threshold, phase2_top_k):
        self = cls()
        self.enc = get_encoders()
        self.short, self.embedder, self.index_stats = await schema_index(specs, self.enc)
        self.tools = self.short.tools
        self.by_name = {t.name: t for t in self.tools}
        self.field_index = defaultdict(list)
        for t in self.tools:
            for f in t.all_fields:
                self.field_index[f.key].append((t, f))
        # Exactly config_for("rules_only", base=GateConfig(...)) from Phase 3.
        self.cfg = GateConfig(
            theta_I=ig_threshold,
            novelty_mode="key_scope",
            enable_IG=os.environ.get("TRIGATE_ENABLE_IG", "1") == "1",
            enable_FG=os.environ.get("TRIGATE_ENABLE_FG", "1") == "1",
            enable_OG=os.environ.get("TRIGATE_ENABLE_OG", "1") == "1",
            rules_only=os.environ.get(
                "TRIGATE_GATE_MODE", "rules"
            ) != "full",
        )
        self.policy = default_policy()
        self.store = MemoryStore()
        self.engine = TriGateEngine(self.embedder, self.policy, self.cfg, store=self.store)
        id_ = uuid4().hex
        self.ctx = Context(id_, "mem2act-acct", id_, id_)
        self.prior = []
        self.snips = {}
        self.parent_turns = {}
        self.conservative_v6 = os.environ.get("TRIGATE_SLM_V6", "0") == "1"
        self.v6_view = os.environ.get("TRIGATE_V6_VIEW", "owner-hybrid")
        if self.v6_view not in {"owner-hybrid", "evidence"}:
            raise ValueError("TRIGATE_V6_VIEW must be owner-hybrid or evidence")
        self.record_owners = {}
        self.snippet_top_k = int(
            os.environ.get("TRIGATE_SNIPPET_TOP_K", "6")
        )
        if self.snippet_top_k < 1:
            raise ValueError("snippet_top_k must be positive")
        self.fused_embed_calls = 0
        self.last_audit = {}
        self.extractor = TriGateSlmExtractor(
            self.short, nli_fn=self.enc.nli_score, gliner_fn=self.enc.extract_spans,
            fused_fn=self.fused, ingest_top_k=12, scoped_keys=True,
            allow_open_keys=True, default_scope_level="persistent",
            conservative_v6=self.conservative_v6,
        )
        self.meta = {
            "variant": "TriGate-SLM phase3 v3 fused encoder memory in Phase2 protocol",
            "phase3_commit": revision(),
            "conservative_v6": self.conservative_v6,
            "v6_preference_rescue": self.conservative_v6 and os.environ.get("TRIGATE_V6_PREFERENCE_RESCUE", "0") == "1",
            "v6_view": self.v6_view if self.conservative_v6 else None,
            "worker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "phase3_source_sha256": source_hashes(),
            "encoder_config": self.enc.metadata(), "gate_config": asdict(self.cfg),
            "write_routing": "native v3 full-catalog BGE tool shortlister, ingest_top_k=12",
            "query_routing": "Phase2 shared per-event shortlist, no gold",
            "phase2_top_k": phase2_top_k,
            "retrieval_budget": (
                f"v6 clause evidence / {self.snippet_top_k} snippets; no raw KV dump"
                if self.conservative_v6 else
                f"native v3 40 active KV entries / {self.snippet_top_k} snippets; Phase2 top_k not applied"
            ),
            "schema_key_policy": "native Phase3 make_canonical_keys on frozen Phase2 schemas",
            "session_policy": "one isolated user/account/session/task per Phase2 case",
            "post_reader": "unchanged Phase2 reader/scorer; no Phase3 post-reader fill or ground",
            "schema_index_stats": self.index_stats,
            "schema_index_shared": True,
            "storage": "serialized JSON records/metadata/snippets, not physical RAM; separate projected fp16 footprint",
            "usage": "no generative calls inside worker; local embedding tokens are word-count estimates",
        }
        if GATE_ROOT != ROOT:
            self.meta.update(gate_root=str(GATE_ROOT), gate_commit=revision(GATE_ROOT),
                             gate_source_sha256=implementation_gate_hashes())
        return self

    def fused(self, *args):
        result = self.enc.analyze_clauses_fused(*args)
        if result.get("turn_embedding"):
            self.fused_embed_calls += 1
        return result

    async def add(self, message, now, names):
        # The original v3 extractor internally routes over the complete frozen registry.
        # Do not substitute the Phase2 shortlist for the v3 writer's native router.
        if not set(names) <= self.by_name.keys():
            raise ValueError("Unknown routed tool")
        active = {m.key: m.value for m in self.store.snapshot(self.ctx, self.policy) if m.active}
        ext, tools, stats = await self.extractor.aextract_turn(
            message, self.prior, self.ctx, now=now, active_memories=active)
        # These are actual v3 extraction statistics, not an assumed reader count.
        if any(getattr(stats, k) != 0 for k in (
            "system1_input_tokens", "system1_output_tokens", "verifier_calls",
            "verifier_input_tokens", "verifier_output_tokens")):
            raise RuntimeError("Unexpected generative usage in v3 extractor")
        decisions = []
        if ext.candidates or not self.cfg.rules_only:
            gate_tools = project_tools_for_scoped_candidates_v3(
                tools, ext.candidates, self.tools, field_index=self.field_index)
            await self.embedder.aprecompute(
                [ext.intent] + [c.memory.semantic_text for c in ext.candidates]
                + [t.semantic_text for t in gate_tools]
                + [f.semantic_text for t in gate_tools for f in t.all_fields])
            result = self.engine.process(ext.intent, ext.candidates, gate_tools, self.ctx, now=now)
            decisions = [asdict(d) for d in result.decisions]
            snippet = stats.source_snippet or message[:400]
            for c in ext.candidates:
                record = self.store._records.get(c.memory.identity)
                if (
                    record is not None
                    and record.active
                    and record.value == c.memory.value
                    and record.timestamp == c.memory.timestamp
                ):
                    if self.conservative_v6:
                        # Never attach an unadmitted raw turn or another clause.
                        source = stats.candidate_sources.get(c.memory.key)
                        if not source:
                            self.snips.pop(record.identity, None)
                            self.record_owners.pop(record.identity, None)
                            continue
                        self.snips[record.identity] = source
                        owner = stats.candidate_owners.get(c.memory.key)
                        if owner:
                            self.record_owners[record.identity] = owner
                        else:
                            self.record_owners.pop(record.identity, None)
                    else:
                        self.snips[record.identity] = snippet

                    self.parent_turns[record.identity] = (
                        now, message
                    )
        debug_log("write", {
            "case": self.ctx.user,
            "message": message,
            "candidates": [asdict(c) for c in ext.candidates],
            "decisions": decisions,
            "stats": asdict(stats),
            "records": [
                asdict(m) for m in self.store._records.values()
            ],
            "snippets": [
                {"identity": str(k), "text": v}
                for k, v in self.snips.items()
            ],
        })
        self.prior.append(message)
        self.last_audit = {
            "v3_stats": asdict(stats), "gate_audit": decisions,
            "v3_write_tools": [t.name for t in tools],
        }
        return {"usage": ZERO, "audit": self.last_audit}

    def active_snippets(self, active):
        # Stable ordering; no dependence on randomized set iteration.
        return list(dict.fromkeys(self.snips[m.identity] for m in active if self.snips.get(m.identity)))

    def v6_active(self, now):
        # Policy-scoped snapshot with additional expiry/conflict checks.
        conflicts = set(self.store._conflicts)
        return [
            m for m in self.store.snapshot(self.ctx, self.policy)
            if m.active and m.identity not in conflicts
            and (m.expires_at is None or m.expires_at > now)
        ]

    def v6_filter_hints(self, hints, active, q_tools):
        # Keep only hints supported by an active record owned by this exact tool.
        # A matching parameter name in a different tool is insufficient.
        records = defaultdict(list)
        for m in active:
            owner = self.record_owners.get(m.identity)
            if owner:
                records[(owner, decode_scoped_key(m.key)[2])].append(m.value)
        out = {}
        for t in q_tools:
            payload = hints.get(t.name)
            if not isinstance(payload, dict):
                continue
            args = payload.get("argument_hints")
            if not isinstance(args, dict):
                continue
            kept = {}
            for arg, val in args.items():
                matching = [f for f in t.all_fields if arg in {f.name, f.key}]
                # Reject conflicting same-tool values rather than choosing arbitrarily.
                values = [v for f in matching for v in records.get((t.name, f.key), [])]
                if values and all(type(v) is type(val) and v == val for v in values):
                    kept[arg] = val
            if kept:
                out[t.name] = {"argument_hints": kept}
        return out

    async def retrieve(self, query, now, names):
        q_tools = [self.by_name[n] for n in names]
        q_vec = np.asarray((await self.embedder.aembed_many([query]))[0], dtype=np.float32)
        snap = self.store.snapshot(self.ctx, self.policy)
        active = [m for m in snap if m.active]
        await self.embedder.aprecompute([query] + [m.semantic_text for m in snap])
        result = self.engine.process(query, [], q_tools, self.ctx, now=now)
        if self.conservative_v6:
            active = self.v6_active(now)
        active_domains = list(dict.fromkeys(d for m in active for d in [decode_scoped_key(m.key)[0]] if d))
        q_domains = self.short.infer_query_domains(query, q_vec, active_domain_tags=active_domains)
        hints = resolve_hierarchical_hints(
            q_tools, active, query=query, query_domains=q_domains,
            tool_domains_by_name=self.short.tool_domains_by_name, ctx=self.ctx, now=now,
            policy=self.policy, cfg=self.cfg, conflicts=set(self.store._conflicts))
        for tn, tc in result.late_context.items():
            hints.setdefault(tn, tc)
        if self.conservative_v6:
            hints = self.v6_filter_hints(hints, active, q_tools) if self.v6_view == "owner-hybrid" else {}
            # Keep the structured store; avoid sending repeated, unverified raw KVs.
            kv = {}
        elif len(active) > 40:
            matrix = np.asarray(await self.embedder.aembed_many([m.semantic_text for m in active]), dtype=np.float16)
            ids = np.argsort(-(matrix.astype(np.float32) @ q_vec))[:40].tolist()
            kv = {active[i].key: active[i].value for i in ids}
        else:
            kv = {m.key: m.value for m in active}
        snippets = self.active_snippets(active)
        top = []
        if snippets:
            await self.embedder.aprecompute(snippets)
            vecs = np.asarray(await self.embedder.aembed_many(snippets), dtype=np.float16)
            top = _rank_hybrid_snippets(query, q_vec, snippets, vecs.astype(np.float32), top_k=self.snippet_top_k)
        context = {"tool_hints": hints, "validated_memory_kv": kv, "validated_source_snippets": top}

        evidence_mode = os.environ.get(
            "TRIGATE_EVIDENCE_MODE", "original"
        )

        if evidence_mode != "original":
            eligible = self.v6_active(now)

            # Preserve chronological record order.
            eligible = sorted(
                eligible, key=lambda m: m.timestamp
            )

            evidence = self.active_snippets(eligible)

            if evidence_mode == "parent_only":
                parents = [
                    self.parent_turns[m.identity]
                    for m in eligible
                    if m.identity in self.parent_turns
                ]

                parents = sorted(
                    set(parents), key=lambda x: x[0]
                )

                context = "\n".join(
                    text for _, text in parents
                )

            elif evidence_mode == "source_only":
                context = "\n".join(evidence)

            elif evidence_mode == "source_hybrid":
                context = {
                    "historical_user_evidence": evidence,
                    "tool_hints": hints,
                    "validated_memory_kv": {
                        m.key: m.value for m in eligible
                    }
                }

            elif evidence_mode == "user_hybrid":
                context = {
                    "historical_user_messages": self.prior,
                    "tool_hints": hints,
                    "validated_memory_kv": {
                        m.key: m.value for m in eligible
                    }
                }

            else:
                raise ValueError(
                    f"Unknown evidence mode: {evidence_mode}"
                )

        self.last_audit = {"gate_audit": [asdict(d) for d in result.decisions],
                           "retrieved_context": context, "query_domains": q_domains}
        debug_log("retrieve", {
            "snippet_budget": self.snippet_top_k,
            "available_snippet_count": len(snippets),
            "retrieved_snippet_count": len(top),
            "available_snippets": snippets,
            "case": self.ctx.user,
            "query": query,
            "tools": names,
            "context": context,
            "active_records": [asdict(m) for m in active],
            "conflicts": [
                str(x) for x in self.store._conflicts
            ],
            "decisions": self.last_audit["gate_audit"],
        })
        return {"context": context, "usage": ZERO, "audit": self.last_audit}

    def snapshot(self):
        active = [m for m in self.store._records.values() if m.active]
        records = []
        for ident, m in self.store._records.items():
            item = asdict(m)
            if m.expires_at == float("inf"):
                item["expires_at"] = None
            item.update(conflict=ident in self.store._conflicts,
                        reuse=self.store._reuse.get(ident, []),
                        last_reuse=self.store._last_reuse.get(ident),
                        source_snippet=self.snips.get(ident))
            if self.conservative_v6:
                item["tool_owner"] = self.record_owners.get(ident)
            records.append(item)
        footprint = _measure_store_memory_bytes(
            self.store, self.active_snippets(active),
            embed_dim=int(self.short.tool_matrix.shape[1]), embed_dtype_bytes=2)
        st = self.embedder.stats()
        return {
            "stored_records": len(records),
            "serialized_records_bytes": len(dump(records).encode("utf-8")),
            "embedding_calls": st["embedding_api_calls"] + self.fused_embed_calls,
            "embedding_tokens": st["embedding_tokens"],
            "embedding_logical_calls": st["embedding_logical_calls"],
            "embedding_cache_hits": st["embedding_cache_hits"],
            "embedding_cache_entries": len(self.embedder._cache),
            "active_records": len(active), "v3_fp16_footprint": footprint,
        }


async def dispatch(req):
    global STATE
    action = req["op"]
    if action == "ping":
        validate_source()
        if GATE_ROOT != ROOT:
            implementation_gate_hashes()
            extractor_path = Path(import_module(TriGateSlmExtractor.__module__).__file__).resolve()
            if not extractor_path.is_relative_to(ROOT):
                raise RuntimeError(f"Expected the Phase 3 extractor in {ROOT}, loaded {extractor_path}")
        return {"root": str(ROOT), "commit": revision(), "gate_root": str(GATE_ROOT)}
    if action == "probe":
        return get_encoders().metadata()
    if action == "init":
        if STATE is not None:
            raise RuntimeError("Previous case not closed")
        STATE = await Case.create(req["catalog"], req["ig_threshold"], req["top_k"])
        return STATE.meta
    if action == "close":
        STATE = None
        return {}
    if STATE is None:
        raise RuntimeError("No active case")
    if action == "add":
        return await STATE.add(req["text"], req["now"], req["tools"])
    if action == "retrieve":
        return await STATE.retrieve(req["text"], req["now"], req["tools"])
    if action == "snapshot":
        return STATE.snapshot()
    raise ValueError(f"Unknown operation: {action}")


async def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req["op"] == "shutdown":
                WIRE.write(PREFIX + dump({"ok": True, "value": {}}) + "\n")
                WIRE.flush()
                return
            value = await dispatch(req)
            wire = dump({"ok": True, "value": value})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            wire = dump({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        WIRE.write(PREFIX + wire + "\n")
        WIRE.flush()


if __name__ == "__main__":
    asyncio.run(main())
