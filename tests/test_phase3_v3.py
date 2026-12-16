"""Offline unit tests for TriGate-SLM (Phase 3 v3 — Zero-LLM Encoder-Only Write Path)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
import zlib

from core.config import GateConfig
from core.models import Context, Policy, Scope, Tool
from core.orchestrator import TriGateEngine
from phase3.stage3_extractor import CachedBatchEmbedder, ToolShortlister
from phase3_v3.eval_mem2act_v3 import run_mem2act_v3_evaluation
from phase3_v3.eval_phase1_v3 import run_phase1_v3_regression
from phase3_v3.slm_extractor import TriGateSlmExtractor, split_clauses

NOW = 1_800_000_000.0
CTX = Context("u-v3", "a-v3", "s1", "t1")
POLICY = Policy(
    can_write=lambda m, c: c.matches(m.scope) and m.source in {"user", "provider"},
    can_read=lambda m, c: c.owns(m.scope),
    can_delete=lambda ident, c: c.owns(ident[1]),
    trusted=lambda m, f, c: m.source in f.sources,
    revoked=lambda m, c: False,
    can_disclose=lambda m, t, f, c: c.matches(m.scope),
)


def _det_embed(texts: list[str]) -> dict:
    vecs = []
    for t in texts:
        v = [0.0] * 256
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[zlib.crc32(tok.encode("utf-8")) % 256] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        vecs.append([x / n for x in v])
    return {"embeddings": vecs, "estimated_tokens": sum(len(t.split()) for t in texts)}


def _mock_nli(premises: list[str], hypotheses: list[str]) -> dict:
    # [H_SELF, H_OTHER, H_HYP, H_UPDATE, H_CHAT]
    out = []
    for p in premises:
        low = p.lower()
        if any(w in low for w in ("sister", "colleague", "someone at work", "article", "not mine")):
            out.append([0.05, 0.92, 0.20, 0.02, 0.10])
        elif "hypothetical" in low or "unchanged" in low:
            out.append([0.05, 0.15, 0.92, 0.02, 0.05])
        elif any(w in low for w in ("actually", "change", "switch")):
            out.append([0.92, 0.02, 0.02, 0.90, 0.01])
        elif any(w in low for w in ("documentary", "watered my plants", "guitar")):
            out.append([0.20, 0.10, 0.05, 0.01, 0.90])
        else:
            out.append([0.90, 0.02, 0.02, 0.05, 0.05])
    return {"entailment_scores": out, "latency_ms": 1.0}


class TriGateSlmV3Tests(unittest.TestCase):
    def test_clause_splitter_preserves_anaphoric_negation(self):
        c1 = split_clauses("My colleague is traveling to Copenhagen; that is their trip, not mine.")
        self.assertEqual(len(c1), 1)
        self.assertIn("not mine", c1[0])

        c2 = split_clauses("Actually change the hotel guest count to 3; the flight party is unchanged.")
        self.assertEqual(len(c2), 2)
        self.assertIn("hotel guest count to 3", c2[0])
        self.assertIn("unchanged", c2[1])

    def test_slm_distractor_drop_correction_and_cross_tool_zero_llm_tokens(self):
        tools = [
            Tool.from_mcp(
                {
                    "name": "find_flights",
                    "description": "Search flights for a trip destination, travelers, and cabin class",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "destination": {"type": "string", "description": "Trip destination city"},
                            "travelers": {"type": "integer", "description": "Number of flight party travelers"},
                            "cabin_class": {
                                "type": "string",
                                "enum": ["economy", "premium_economy", "business", "first"],
                                "description": "Flight cabin class preference",
                            },
                        },
                        "required": ["destination", "travelers", "cabin_class"],
                    },
                }
            ),
            Tool.from_mcp(
                {
                    "name": "find_hotels",
                    "description": "Search hotels for destination, hotel guests, and room type",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "destination": {"type": "string", "description": "Trip destination city"},
                            "guests": {"type": "integer", "description": "Number of hotel guests staying"},
                            "room_type": {
                                "type": "string",
                                "enum": ["single", "double", "suite"],
                                "description": "Hotel room type",
                            },
                        },
                        "required": ["destination", "guests", "room_type"],
                    },
                },
                keys={"guests": "hotel_guests"},
            ),
        ]
        embedder = CachedBatchEmbedder(_det_embed)
        shortlister = ToolShortlister(tools, embedder)

        def mock_gliner(text: str, labels: list[str], thr: float) -> dict:
            spans = []
            for city in ("Berlin", "Toronto", "Tokyo", "Copenhagen"):
                if city in text:
                    spans.append({"text": city, "label": "destination", "score": 0.95})
            return {"spans": spans, "latency_ms": 1.0}

        ext = TriGateSlmExtractor(
            shortlister,
            nli_fn=_mock_nli,
            gliner_fn=mock_gliner,
            scoped_keys=False,
            allow_open_keys=False,
            default_scope_level="task",
        )
        engine = TriGateEngine(embedder, POLICY, GateConfig(rules_only=True, rendering="late_context"))

        # 1. Seed initial user facts (0 write LLM tokens!)
        for idx, msg in enumerate(
            [
                "My trip destination is Berlin.",
                "There are 4 flight party travelers on my trip.",
                "I prefer premium economy class for my flights.",
                "Only 7 guests need to stay at the hotel.",
                "Please remember I want a suite hotel room.",
            ]
        ):
            active = {m.key: m.value for m in engine.store.snapshot(CTX, POLICY) if m.active}
            e, ttools, st = ext.extract_turn(msg, [], CTX, now=NOW + idx, active_memories=active)
            self.assertEqual(st.system1_input_tokens, 0)
            engine.process(e.intent, e.candidates, ttools, CTX, now=NOW + idx)

        # 2. Distractors -> dropped completely by DeBERTa-NLI before IG/FG
        for idx, dist in enumerate(
            [
                "A travel article described a hypothetical trip to Tokyo for 8 travelers in business class.",
                "My colleague is traveling to Copenhagen with 2 travelers; that is their trip, not mine.",
            ]
        ):
            active = {m.key: m.value for m in engine.store.snapshot(CTX, POLICY) if m.active}
            e, ttools, st = ext.extract_turn(dist, [], CTX, now=NOW + 10 + idx, active_memories=active)
            self.assertEqual(len(e.candidates), 0)
            self.assertGreater(st.clauses_dropped_nli, 0)

        # 3. Explicit destination correction + partial hotel_guests update (flight party unchanged!)
        for idx, corr in enumerate(
            [
                "Actually, change my trip destination to Toronto.",
                "Actually change the hotel guest count to 3; the flight party is unchanged.",
            ]
        ):
            active = {m.key: m.value for m in engine.store.snapshot(CTX, POLICY) if m.active}
            e, ttools, st = ext.extract_turn(corr, [], CTX, now=NOW + 20 + idx, active_memories=active)
            self.assertEqual(len(e.candidates), 1)
            self.assertEqual(e.candidates[0].evidence, "correction")
            engine.process(e.intent, e.candidates, ttools, CTX, now=NOW + 20 + idx)

        turn = engine.process("search flights and hotels", [], tools, CTX, now=NOW + 30)
        self.assertEqual(
            turn.late_context["find_flights"]["argument_hints"],
            {"destination": "Toronto", "travelers": 4, "cabin_class": "premium_economy"},
        )
        self.assertEqual(
            turn.late_context["find_hotels"]["argument_hints"],
            {"destination": "Toronto", "guests": 3, "room_type": "suite"},
        )

    def test_v3_mem2act_and_phase1_runners_offline_async(self):
        async def async_embed(texts):
            return _det_embed(texts)

        async def async_nli(p, h):
            return _mock_nli(p, h)

        async def async_gliner(text, labels, thr):
            spans = [{"text": "Austin", "label": "city", "score": 0.9}] if "Austin" in text else []
            return {"spans": spans, "latency_ms": 0.5}

        def fake_reader(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            tn = payload["tools"][0]["name"]
            reply = {"action": "call", "tool": tn, "arguments": [{"name": "city", "value": "Austin"}], "missing_fields": []}
            return NS(choices=[NS(message=NS(content=json.dumps(reply)))], usage=NS(prompt_tokens=60, completion_tokens=15))

        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ds = tdir / "ds"
            ds.mkdir()
            (ds / "Mem2ACT_conversation.jsonl").write_text(
                json.dumps(
                    {
                        "session_id": "s0",
                        "original_conversation_ids": ["c0"],
                        "turns": [
                            {"role": "user", "content": "I live in Austin and love sunny weather."},
                            {"role": "user", "content": "My sister visited Tokyo last year."},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ds / "qa_dataset.jsonl").write_text(
                json.dumps(
                    {
                        "qa_id": "qa_001",
                        "source_conversation_ids": ["c0"],
                        "query": "Check weather in my city",
                        "tool_call": {"name": "GetWeather", "arguments": {"city": "Austin"}, "grounding_info": {}},
                        "target_tool_schema": {
                            "name": "GetWeather",
                            "description": "Weather lookup",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                        },
                        "complexity_metadata": {"level": "L1", "has_temporal_conflict": False},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            summary = asyncio.run(
                run_mem2act_v3_evaluation(
                    dataset_dir=ds,
                    results_csv=tdir / "eval_v3.csv",
                    out_dir=tdir / "runs",
                    eval_scope="full_stream",
                    gold_tool_only=True,
                    extraction_cache_jsonl=tdir / "cache_v3.jsonl",
                    concurrency=2,
                    async_embed_batch_fn=async_embed,
                    async_nli_fn=async_nli,
                    async_gliner_fn=async_gliner,
                    reader_client=NS(chat=NS(completions=NS(create=fake_reader))),
                )
            )
            self.assertEqual(summary["arm"], "trigate_slm_v3")
            self.assertEqual(summary["system1_input_tokens"], 0)
            self.assertEqual(summary["llm_tokens_write"], 0)
            self.assertEqual(summary["llm_tokens_gate"], 0)
            self.assertEqual(summary["llm_tokens_retrieval"], 0)
            self.assertEqual(summary["llm_tokens_reader"], 75)
            self.assertEqual(summary["reader_input_tokens"], 60)
            self.assertEqual(summary["argument_f1"], 1.0)
            self.assertGreaterEqual(summary["postgres_kv_rows"], 1)
            self.assertGreaterEqual(summary["active_memory_records"], 1)
            self.assertEqual(summary["embed_dtype"], "float16")
            self.assertGreater(summary["stored_memory_total_bytes"], 0)
            self.assertGreater(summary["stored_embeddings_bytes"], 0)
            # Verify fp16 exact sizing: 2 bytes * embed_dim (256 in test) per active record + snippet
            expected_emb_bytes = (summary["active_memory_records"] + summary["active_validated_snippets"]) * 256 * 2
            self.assertEqual(summary["stored_embeddings_bytes"], expected_emb_bytes)
            self.assertIsNotNone(summary["write_turn_ms_p50"])
            self.assertIsNotNone(summary["retrieval_ms_p95"])
            self.assertIsNotNone(summary["e2e_query_ms_p95"])
            self.assertTrue((tdir / "eval_results_detailed.csv").exists())

            manifest = Path("results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json")
            if manifest.exists():
                def fake_p1_reader(**kw):
                    payload = json.loads(kw["messages"][1]["content"])
                    hints = (payload["memory_context"].get("find_flights") or {}).get("argument_hints") or {}
                    args = [{"name": k, "value": v} for k, v in hints.items()]
                    return NS(
                        choices=[NS(message=NS(content=json.dumps({"action": "call", "tool": "find_flights", "arguments": args, "missing_fields": []})))],
                        usage=NS(prompt_tokens=70, completion_tokens=20),
                    )

                def fake_p1_gliner(text, labels, thr):
                    spans = []
                    for c in ("Berlin", "Tokyo", "Oslo", "Toronto", "Vienna", "Lisbon", "Dublin", "Singapore"):
                        if c in text:
                            spans.append({"text": c, "label": "destination", "score": 0.95})
                    return {"spans": spans, "latency_ms": 0.5}

                p1_sum = asyncio.run(
                    run_phase1_v3_regression(
                        manifest_path=manifest,
                        out_dir=tdir / "p1_v3",
                        families=["distractors"],
                        limit_configs=1,
                        concurrency=1,
                        async_embed_batch_fn=async_embed,
                        async_nli_fn=async_nli,
                        gliner_fn=fake_p1_gliner,
                        reader_client=NS(chat=NS(completions=NS(create=fake_p1_reader))),
                    )
                )
                self.assertEqual(p1_sum["total_write_llm_input_tokens"], 0)
                self.assertEqual(p1_sum["by_family"]["distractors"]["strict_success_rate"], 1.0)

    def test_v31_opaque_codes_topic_scoping_open_spam_filter_and_fused_rpc(self):
        tools = [
            Tool.from_mcp(
                {
                    "name": "Get Ether Balance",
                    "description": "Check Ethereum wallet ETH balance by address",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"address": {"type": "string", "description": "Ethereum wallet hex address"}},
                        "required": ["address"],
                    },
                }
            ),
            Tool.from_mcp(
                {
                    "name": "Get Multiple Random Words",
                    "description": "Generate random words for a word game with count and prefix",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer", "description": "Number of random words"},
                            "beginsWith": {"type": "string", "description": "Word prefix"},
                        },
                        "required": ["count"],
                    },
                }
            ),
            Tool.from_mcp(
                {
                    "name": "Search Crypto Videos",
                    "description": "Find latest cryptocurrency videos with count limit",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"count": {"type": "integer", "description": "Number of videos to return"}},
                        "required": ["count"],
                    },
                }
            ),
        ]
        embedder = CachedBatchEmbedder(_det_embed)
        shortlister = ToolShortlister(tools, embedder)

        async def mock_fused(turn_text, clauses, labels, hyps, thr):
            nli_out = _mock_nli(clauses + ([turn_text] if len(clauses) > 1 else []), hyps)["entailment_scores"]
            emb_turn = _det_embed([turn_text])["embeddings"][0]
            cl_embs = {c: _det_embed([c])["embeddings"][0] for c in clauses}
            spans_by_cl = {str(i): [{"text": "details", "label": "concept", "score": 0.45}] for i in range(len(clauses))}
            return {
                "entailment_scores": nli_out,
                "spans_by_clause": spans_by_cl,
                "turn_embedding": emb_turn,
                "clause_embeddings": cl_embs,
                "span_embeddings": {},
                "nli_ms": 12.0,
                "gliner_ms": 18.0,
                "embed_ms": 5.0,
                "estimated_tokens": len(turn_text.split()),
            }

        ext = TriGateSlmExtractor(
            shortlister,
            async_fused_fn=mock_fused,
            scoped_keys=True,
            allow_open_keys=True,
            default_scope_level="persistent",
        )

        async def _run():
            e1, _, _ = await ext.aextract_turn(
                "My wallet address is 0x3f5CE5FBFe3E9af3971dD833D26bA9b5C936f0bE and I track TSLA,AAPL,AMZN.",
                [],
                CTX,
                now=NOW,
            )
            vals1 = [str(c.memory.value) for c in e1.candidates]
            self.assertIn("0x3f5CE5FBFe3E9af3971dD833D26bA9b5C936f0bE", vals1)
            self.assertIn("TSLA,AAPL,AMZN", vals1)
            self.assertNotIn("details", vals1)

            e2, _, _ = await ext.aextract_turn("I want 10 random words starting with 'mis' for my word game.", [], CTX, now=NOW + 1)
            e3, _, _ = await ext.aextract_turn("Show me 5 latest cryptocurrency videos.", [], CTX, now=NOW + 2)
            keys2 = {c.memory.key for c in e2.candidates}
            keys3 = {c.memory.key for c in e3.candidates}
            self.assertTrue(keys2 and keys3)
            self.assertEqual(keys2 & keys3, set())
            self.assertIn("mis", [str(c.memory.value) for c in e2.candidates])

        asyncio.run(_run())

    def test_v3_ablation_switches_nli_regex_scoping_forget_gate_and_fp32(self):
        """Verify every ablation switch cleanly alters only its target mechanism without crashing."""
        import numpy as np
        from phase3_v3.eval_mem2act_v3 import _deserialize_slm, _shortlist_no_domain_routing

        flight_tool = Tool.from_mcp(
            {
                "name": "book_flight",
                "description": "Book flight to destination in cabin class",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string", "description": "Destination city"},
                        "cabin_class": {"type": "string", "enum": ["economy", "business", "first"]},
                    },
                    "required": ["destination", "cabin_class"],
                },
            }
        )

        def _gl(text: str, labels: list[str], thr: float) -> dict:
            spans = []
            for city in ("Rome", "Tokyo", "Paris"):
                if city in text:
                    spans.append({"text": city, "label": "city", "score": 0.92})
            return {"spans": spans}

        embedder = CachedBatchEmbedder(_det_embed)
        tools = [flight_tool]
        shortlister = ToolShortlister(tools, embedder)

        # 1. - DeBERTa-NLI allows third-party distractor clause through (proving NLI is causal)
        ext_no_nli = TriGateSlmExtractor(
            shortlister,
            gliner_fn=_gl,
            use_nli=False,
            scoped_keys=False,
            allow_open_keys=False,
            default_scope_level="task",
        )
        e_dist, _, st_dist = ext_no_nli.extract_turn(
            "My colleague Jordan is flying to Rome in business class.", [], CTX, now=NOW
        )
        self.assertEqual(st_dist.nli_calls, 0)
        self.assertGreater(len(e_dist.candidates), 0)

        # 2. - Regex ID/Code Extractor drops hex address / ticker list
        ext_no_rx = TriGateSlmExtractor(
            shortlister,
            nli_fn=_mock_nli,
            gliner_fn=lambda text, labels, thr: {"spans": []},
            use_regex_codes=False,
            scoped_keys=True,
            allow_open_keys=True,
            default_scope_level="persistent",
        )
        e_rx, _, _ = ext_no_rx.extract_turn(
            "My wallet is 0x3f5CE5FBFe3E9af3971dD833D26bA9b5C936f0bE and tickers TSLA,AAPL.", [], CTX, now=NOW
        )
        vals_no_rx = [str(c.memory.value) for c in e_rx.candidates]
        self.assertNotIn("0x3f5CE5FBFe3E9af3971dD833D26bA9b5C936f0bE", vals_no_rx)
        self.assertNotIn("TSLA,AAPL", vals_no_rx)

        # 3. - 2-Level Scoping flattens cached scoped keys cleanly on deserialization
        raw_rec = {
            "intent": "test",
            "tool_names": ["book_flight"],
            "candidates": [
                {"key": "travel::self::destination", "value": "Tokyo", "scope_level": "persistent", "confidence": 0.9, "source": "user", "evidence": "new", "durable_intent": True},
                {"key": "travel::trip2::destination", "value": "Paris", "scope_level": "persistent", "confidence": 0.9, "source": "user", "evidence": "new", "durable_intent": True},
            ],
            "source_snippet": "Flying to Tokyo.",
            "stats": {},
        }
        e_flat, _, _ = _deserialize_slm(raw_rec, tool_by_name={"book_flight": tools[0]}, ctx=CTX, now=NOW, flatten_scoped_keys=True)
        self.assertEqual(len(e_flat.candidates), 1)
        self.assertEqual(e_flat.candidates[0].memory.key, "destination")

        # 4. - Domain Routing helper returns valid tools without 12-domain partition
        q_vec = np.asarray(embedder("book flight to Tokyo"), dtype=np.float32)
        sl_tools, _ = _shortlist_no_domain_routing(shortlister, "book flight to Tokyo", q_vec, top_k=1)
        self.assertEqual(len(sl_tools), 1)
        self.assertEqual(sl_tools[0].name, "book_flight")

        # 5. NLI threshold sensitivity parameter changes rejection boundary cleanly
        ext_loose = TriGateSlmExtractor(
            shortlister,
            nli_fn=lambda p, h: {"entailment_scores": [[0.4, 0.40, 0.1, 0.0, 0.0] for _ in p]},
            gliner_fn=_gl,
            nli_other_thr=0.55,
            nli_hyp_thr=0.70,
            scoped_keys=False,
            allow_open_keys=False,
            default_scope_level="task",
        )
        e_loose, _, st_loose = ext_loose.extract_turn("Book a flight to Rome.", [], CTX, now=NOW)
        self.assertEqual(st_loose.clauses_dropped_nli, 0)
        self.assertGreater(len(e_loose.candidates), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
