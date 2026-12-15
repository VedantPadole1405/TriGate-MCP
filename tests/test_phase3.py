"""Phase 3 tests: PostgresMemoryStore (real PostgreSQL), Mem2ActBench schemas, FastMCP mock server, Stage-3 extractor & CSV logging."""
from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from core.config import GateConfig
from core.models import Candidate, Context, Memory, Policy, Scope, Tool
from core.orchestrator import TriGateEngine
from mcp_adapter import Extraction, discover, run_turn
from memory.postgres_store import PostgresMemoryStore
from phase3.eval_mem2act import append_summary_csv, run_evaluation
from phase3.fastmcp_server import LocalFastMCPClient, build_mem2act_mcp_server
from phase3.schema_utils import coerce_to_schema, load_mem2act_split, make_canonical_keys
from phase3.stage3_extractor import CachedBatchEmbedder, Stage3Extractor, ToolShortlister

NOW = 1_800_000_000.0
CTX = Context("u-pg", "a-pg", "s1", "t1")
PERSIST = Scope(CTX.user, CTX.account, "persistent")
TASK = Scope(CTX.user, CTX.account, "task", CTX.task)
POLICY = Policy(
    can_write=lambda m, c: c.matches(m.scope) and m.source in {"user", "provider"},
    can_read=lambda m, c: c.owns(m.scope),
    can_delete=lambda ident, c: c.owns(ident[1]),
    trusted=lambda m, f, c: m.source in f.sources,
    revoked=lambda m, c: False,
    can_disclose=lambda m, t, f, c: c.matches(m.scope),
)


def _hash_embed_batch(texts: list[str]) -> dict:
    import re as _re
    import zlib
    vecs = []
    for t in texts:
        v = [0.0] * 256
        for tok in _re.findall(r"[a-z0-9]+", t.lower()):
            v[zlib.crc32(tok.encode("utf-8")) % 256] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        vecs.append([x / n for x in v])
    return {"embeddings": vecs, "latency_ms": 0.1, "estimated_tokens": sum(len(t.split()) for t in texts)}


class PostgresMemoryStoreTests(unittest.TestCase):
    DSN = "dbname=trigate_mcp"

    def setUp(self):
        self.ns = "unit_test_pg_store"
        self.store = PostgresMemoryStore(self.DSN, namespace=self.ns)
        self.store.clear_namespace()
        self.tool = Tool.from_mcp(
            {
                "name": "find_flights",
                "description": "Search flights",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string"},
                        "travelers": {"type": "integer", "minimum": 1, "maximum": 9},
                    },
                    "required": ["destination", "travelers"],
                },
            }
        )
        self.engine = TriGateEngine(lambda _: [1.0, 0.0], POLICY, GateConfig(rules_only=True), store=self.store)

    def tearDown(self):
        self.store.clear_namespace()
        self.store.close()

    def test_kv_insert_replace_reload_conflict_delete(self):
        c1 = Candidate(Memory("destination", "Berlin", PERSIST, NOW, 0.95, "user"), evidence="new", durable_intent=True)
        c2 = Candidate(Memory("travelers", 2, TASK, NOW, 0.95, "user"), evidence="new", durable_intent=False)
        turn = self.engine.process("book flight", [c1, c2], [self.tool], CTX, now=NOW)
        self.assertEqual(turn.memory_count, 2)

        # Verify actual rows in PostgreSQL table!
        rows = self.store.fetch_all_kv()
        kv = {(r["param_key"], r["scope_level"]): r["value_json"] for r in rows}
        self.assertEqual(kv[("destination", "persistent")], "Berlin")
        self.assertEqual(kv[("travelers", "task")], 2)

        # Reload into a brand-new PostgresMemoryStore instance to prove durability!
        reloaded = PostgresMemoryStore(self.DSN, namespace=self.ns)
        try:
            self.assertEqual(len(reloaded.snapshot(CTX, POLICY)), 2)
            self.assertEqual(reloaded.revision, self.store.revision)
        finally:
            reloaded.close()

        # Explicit correction updates value in Postgres
        c3 = Candidate(Memory("travelers", 4, TASK, NOW + 1, 0.95, "user"), evidence="correction", durable_intent=False)
        turn2 = self.engine.process("update travelers", [c3], [self.tool], CTX, now=NOW + 1)
        g = self.engine.ground(turn2, self.tool, {}, now=NOW + 1)
        self.assertTrue(g.ready)
        self.assertEqual(g.arguments, {"destination": "Berlin", "travelers": 4})
        self.engine.mark_validated_reuse(g, CTX, now=NOW + 1)

        rows2 = {r["param_key"]: r["value_json"] for r in self.store.fetch_all_kv()}
        self.assertEqual(rows2["travelers"], 4)

        # Authorized delete removes row from Postgres
        self.engine.process("delete", [], [self.tool], CTX, now=NOW + 2, delete_keys=[("destination", PERSIST)])
        rows3 = {r["param_key"]: r["value_json"] for r in self.store.fetch_all_kv()}
        self.assertNotIn("destination", rows3)


class Mem2ActAndStage3Tests(unittest.TestCase):
    DATASET_DIR = Path("data/Mem2ActBench/Mem2ACTBench_small")

    def test_all_235_mem2act_schemas_parse_cleanly(self):
        if not self.DATASET_DIR.exists():
            self.skipTest("Mem2ACTBench_small not present")
        sessions, qa_tasks, specs = load_mem2act_split(self.DATASET_DIR)
        self.assertEqual(len(sessions), 429)
        self.assertEqual(len(qa_tasks), 400)
        self.assertEqual(len(specs), 235)
        for s in specs:
            t = Tool.from_mcp(s, keys=make_canonical_keys(s))
            self.assertEqual(t.name, s["name"])

    def test_coercion(self):
        self.assertEqual(coerce_to_schema("upcoming week", {"type": "integer"}), 7)
        self.assertEqual(coerce_to_schema("seven", {"type": "integer"}), 7)
        self.assertEqual(coerce_to_schema("Premium Economy", {"type": "string", "enum": ["economy", "premium_economy"]}), "premium_economy")
        self.assertEqual(coerce_to_schema("yes", {"type": "boolean"}), True)

    def test_canonical_keys_tool_scope_generic_names(self):
        spec_a = {"name": "Playlist Videos", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}}
        spec_b = {"name": "Get Ether Balance", "inputSchema": {"type": "object", "properties": {"address": {"type": "string"}, "id": {"type": "integer"}}}}
        keys_a = make_canonical_keys(spec_a)
        keys_b = make_canonical_keys(spec_b)
        self.assertEqual(keys_a["id"], "playlist_videos__id")
        self.assertEqual(keys_b["id"], "get_ether_balance__id")
        self.assertNotEqual(keys_a["id"], keys_b["id"])
        self.assertEqual(keys_b["address"], "address")

    def test_shortlister_ranks_active_memory_tools_by_query_similarity(self):
        # Create 6 tools: 2 share 'address', 4 are unrelated decoys.
        specs = [
            {"name": "AlphaAddressBook", "description": "Look up street mail address", "inputSchema": {"type": "object", "properties": {"address": {"type": "string"}}}},
            {"name": "BetaNews", "description": "Read daily headlines", "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}}},
            {"name": "GammaWeather", "description": "Forecast rain and temperature", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"name": "DeltaStocks", "description": "Stock quotes", "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}}}},
            {"name": "EpsilonMusic", "description": "Play songs", "inputSchema": {"type": "object", "properties": {"artist": {"type": "string"}}}},
            {"name": "Get Ether Balance", "description": "Retrieve Ethereum wallet ETH balance for address", "inputSchema": {"type": "object", "properties": {"address": {"type": "string"}}}},
        ]
        tools = [Tool.from_mcp(s, keys=make_canonical_keys(s)) for s in specs]
        async def _async_embed(texts):
            return _hash_embed_batch(texts)
        embedder = CachedBatchEmbedder(async_embed_batch_fn=_async_embed)
        sl = ToolShortlister(tools, embedder, precompute_sync=False)
        asyncio.run(sl.abuild_index())
        chosen, _ = asyncio.run(sl.ashortlist("check ETH wallet balance", top_k=2, active_memory_keys=["address"]))
        self.assertIn("Get Ether Balance", [t.name for t in chosen])

    def test_fastmcp_mock_server_and_mcp_adapter(self):
        specs = [
            {
                "name": "GetWeatherForecast",
                "description": "Weather forecast by city and days",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "days": {"type": "integer", "minimum": 1},
                    },
                    "required": ["location", "days"],
                },
            }
        ]
        mcp, call_log = build_mem2act_mcp_server(specs)

        async def _run():
            import time as _time
            now_live = _time.time()
            async with LocalFastMCPClient(mcp) as client:
                tools = await discover(client)
                self.assertEqual([t.name for t in tools], ["GetWeatherForecast"])
                eng = TriGateEngine(lambda _: [1.0, 0.0], POLICY, GateConfig(rules_only=True))
                c1 = Candidate(Memory("location", "New York", PERSIST, now_live, 1.0, "user"), evidence="new", durable_intent=True)
                c2 = Candidate(Memory("days", 7, PERSIST, now_live, 1.0, "user"), evidence="new", durable_intent=True)
                res = await run_turn(
                    client,
                    eng,
                    "weather outlook",
                    [],
                    CTX,
                    extract=lambda *a: Extraction("weather", [c1, c2]),
                    select=lambda *a: "GetWeatherForecast",
                    authorize=lambda *a: True,
                    verify_result=lambda r, t, a: not r.get("isError"),
                )
                return res

        out = asyncio.run(_run())
        self.assertEqual(out["status"], "success")
        self.assertEqual(len(call_log), 1)
        self.assertEqual(call_log[0]["arguments"], {"location": "New York", "days": 7})

    def test_stage3_extractor_drops_distractors_and_appends_csv(self):
        tools = [
            Tool.from_mcp(
                {
                    "name": "GetWeatherForecast",
                    "description": "Weather forecast by location and days",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["location", "days"],
                    },
                }
            )
        ]
        embedder = CachedBatchEmbedder(_hash_embed_batch)
        shortlister = ToolShortlister(tools, embedder)

        mock_s1_reply = {
            "has_user_fact_or_update": True,
            "intent": "check weather",
            "decisions": [
                {
                    "key": "location",
                    "value": "New York",
                    "subject": "self",
                    "stance": "committed",
                    "evidence": "new",
                    "scope_level": "persistent",
                    "confidence": 0.95,
                    "inferred": False,
                },
                {
                    "key": "location",
                    "value": "Tokyo",
                    "subject": "third_party",
                    "stance": "committed",
                    "evidence": "new",
                    "scope_level": "persistent",
                    "confidence": 0.90,
                    "inferred": False,
                },
            ],
        }
        mock_s1 = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[NS(message=NS(content=json.dumps(mock_s1_reply)))],
                        usage=NS(prompt_tokens=120, completion_tokens=40),
                    )
                )
            )
        )
        ext = Stage3Extractor(
            shortlister,
            gliner_fn=lambda text, labels, thr: {
                "spans": [{"text": "New York", "label": "location", "score": 0.9}, {"text": "Tokyo", "label": "location", "score": 0.8}]
            },
            system1_client=mock_s1,
        )
        extraction, _, stats = ext.extract_turn("My trip is to New York; my sister is going to Tokyo.", [], CTX, now=NOW)
        cands = list(extraction.candidates)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].memory.value, "New York")
        self.assertEqual(stats.candidates_dropped_attribution, 1)

        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "eval_results.csv"
            append_summary_csv(csv_path, {"run_id": "r1", "argument_f1": 0.75, "total_llm_tokens": 500, "total_wall_s": 1.2})
            append_summary_csv(csv_path, {"run_id": "r2", "argument_f1": 0.85, "total_llm_tokens": 450, "total_wall_s": 1.1})
            with csv_path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["run_id"] for r in rows], ["r1", "r2"])

    def test_gold_tool_only_and_full_stream_cache(self):
        import numpy as np
        from phase3.eval_mem2act import run_evaluation

        def fake_embed(texts):
            vecs = []
            for t in texts:
                v = np.zeros(8, dtype=np.float32)
                for i, ch in enumerate(t.encode("utf-8")):
                    v[i % 8] += (ch % 19) / 19.0
                n = float(np.linalg.norm(v))
                vecs.append((v / n).tolist() if n > 0 else [1.0] + [0.0] * 7)
            return {"embeddings": vecs, "tokens": sum(max(1, len(t) // 4) for t in texts)}

        s1_calls = {"n": 0}
        reader_tool_counts: list[int] = []

        def fake_s1_create(**kw):
            s1_calls["n"] += 1
            reply = {
                "has_user_fact_or_update": True,
                "intent": "weather query",
                "decisions": [],
            }
            return NS(
                choices=[NS(message=NS(content=json.dumps(reply)))],
                usage=NS(prompt_tokens=50, completion_tokens=15),
            )

        def fake_reader_create(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            reader_tool_counts.append(len(payload["tools"]))
            tool_name = payload["tools"][0]["name"]
            reply = {"action": "call", "tool": tool_name, "arguments": [], "missing_fields": []}
            return NS(
                choices=[NS(message=NS(content=json.dumps(reply)))],
                usage=NS(prompt_tokens=80, completion_tokens=20),
            )

        mock_s1 = NS(chat=NS(completions=NS(create=fake_s1_create)))
        mock_rd = NS(chat=NS(completions=NS(create=fake_reader_create)))

        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ds = tdir / "mini_ds"
            ds.mkdir()
            (ds / "Mem2ACT_conversation.jsonl").write_text(
                json.dumps(
                    {
                        "session_id": "s_0",
                        "original_conversation_ids": ["c_0"],
                        "turns": [{"role": "user", "content": "Check weather in Austin TX"}],
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "session_id": "s_1",
                        "original_conversation_ids": ["c_1"],
                        "turns": [{"role": "user", "content": "Check stock price of AAPL"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            qa_rows = [
                {
                    "qa_id": "qa_001",
                    "source_conversation_ids": ["c_0"],
                    "query": "How is the weather there?",
                    "tool_call": {"name": "GetWeather", "arguments": {"city": "Austin"}, "grounding_info": {}},
                    "target_tool_schema": {
                        "name": "GetWeather",
                        "description": "Weather lookup",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                    },
                    "complexity_metadata": {"level": "L1", "has_temporal_conflict": False},
                },
                {
                    "qa_id": "qa_002",
                    "source_conversation_ids": ["c_1"],
                    "query": "Check my stock",
                    "tool_call": {"name": "GetStock", "arguments": {"ticker": "AAPL"}, "grounding_info": {}},
                    "target_tool_schema": {
                        "name": "GetStock",
                        "description": "Stock lookup",
                        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
                    },
                    "complexity_metadata": {"level": "L1", "has_temporal_conflict": False},
                },
            ]
            (ds / "qa_dataset.jsonl").write_text("\n".join(json.dumps(q) for q in qa_rows) + "\n", encoding="utf-8")

            ext_cache = tdir / "ext_cache.jsonl"
            s1 = asyncio.run(
                run_evaluation(
                    dataset_dir=ds,
                    results_csv=tdir / "eval.csv",
                    out_dir=tdir / "runs",
                    arm="trigate_stage3",
                    store_backend="memory",
                    eval_scope="full_stream",
                    gold_tool_only=True,
                    extraction_cache_jsonl=ext_cache,
                    concurrency=2,
                    embed_batch_fn=fake_embed,
                    gliner_fn=lambda text, labels, thr: {"spans": []},
                    system1_client=mock_s1,
                    reader_client=mock_rd,
                )
            )
            self.assertEqual(s1["eval_scope"], "full_stream_gold1")
            self.assertEqual(s1["top_k_tools"], 1)
            self.assertEqual(s1["shortlist_recall_at_k"], 1.0)
            self.assertEqual(reader_tool_counts, [1, 1])
            self.assertEqual(s1_calls["n"], 2)
            self.assertTrue(ext_cache.exists())

            # Second run reuses cached session extractions with 0 new System-1 calls.
            s2 = asyncio.run(
                run_evaluation(
                    dataset_dir=ds,
                    results_csv=tdir / "eval.csv",
                    out_dir=tdir / "runs",
                    arm="trigate_stage3",
                    store_backend="memory",
                    eval_scope="matched_sessions",
                    gold_tool_only=True,
                    extraction_cache_jsonl=ext_cache,
                    concurrency=2,
                    embed_batch_fn=fake_embed,
                    gliner_fn=lambda text, labels, thr: {"spans": []},
                    system1_client=mock_s1,
                    reader_client=mock_rd,
                )
            )
            self.assertEqual(s2["eval_scope"], "matched_sessions_gold1")
            self.assertEqual(s1_calls["n"], 2)

            # Verify rag_bge works in full_stream + gold_tool_only.
            s3 = asyncio.run(
                run_evaluation(
                    dataset_dir=ds,
                    results_csv=tdir / "eval.csv",
                    out_dir=tdir / "runs",
                    arm="rag_bge",
                    store_backend="memory",
                    eval_scope="full_stream",
                    gold_tool_only=True,
                    concurrency=2,
                    embed_batch_fn=fake_embed,
                    gliner_fn=lambda text, labels, thr: {"spans": []},
                    system1_client=mock_s1,
                    reader_client=mock_rd,
                )
            )
            self.assertEqual(s3["eval_scope"], "full_stream_gold1")
            self.assertEqual(s3["arm"], "rag_bge")

    def test_phase1_regression_runner_offline(self):
        import numpy as np
        from phase3.eval_phase1_regression import run_phase1_regression

        manifest = Path("results/phase1/v2_final/20261208T205942Z_32833f8f/manifest.json")
        if not manifest.exists():
            self.skipTest("Phase 1 final manifest not present")

        def fake_embed(texts):
            vecs = []
            for t in texts:
                v = np.zeros(8, dtype=np.float32)
                for i, ch in enumerate(t.encode("utf-8")):
                    v[i % 8] += (ch % 19) / 19.0
                n = float(np.linalg.norm(v))
                vecs.append((v / n).tolist() if n > 0 else [1.0] + [0.0] * 7)
            return {"embeddings": vecs, "estimated_tokens": sum(max(1, len(t) // 4) for t in texts)}

        def fake_s1(**kw):
            msg = json.loads(kw["messages"][1]["content"])["current_user_message"]
            decs = []
            if "hypothetical" in msg.lower() or "someone at work" in msg.lower():
                decs.append({"key": "destination", "value": "Tokyo", "subject": "third_party", "stance": "hypothetical", "evidence": "drop", "scope_level": "unknown", "confidence": 0.9, "inferred": False})
            elif "2 travelers" in msg:
                decs.append({"key": "travelers", "value": 2, "subject": "self", "stance": "committed", "evidence": "new", "scope_level": "task", "confidence": 0.95, "inferred": False})
            elif "first class" in msg:
                decs.append({"key": "cabin_class", "value": "first", "subject": "self", "stance": "committed", "evidence": "new", "scope_level": "task", "confidence": 0.95, "inferred": False})
            elif "to Berlin" in msg:
                decs.append({"key": "destination", "value": "Berlin", "subject": "self", "stance": "committed", "evidence": "new", "scope_level": "task", "confidence": 0.95, "inferred": False})
            reply = {"has_user_fact_or_update": bool(decs), "intent": "flight trip", "decisions": decs}
            return NS(choices=[NS(message=NS(content=json.dumps(reply)))], usage=NS(prompt_tokens=60, completion_tokens=20))

        def fake_reader(**kw):
            payload = json.loads(kw["messages"][1]["content"])
            hints = (payload["memory_context"].get("find_flights") or {}).get("argument_hints") or {}
            args = [{"name": k, "value": v} for k, v in hints.items()]
            reply = {"action": "call", "tool": "find_flights", "arguments": args, "missing_fields": []}
            return NS(choices=[NS(message=NS(content=json.dumps(reply)))], usage=NS(prompt_tokens=90, completion_tokens=25))

        mock_s1 = NS(chat=NS(completions=NS(create=fake_s1)))
        mock_rd = NS(chat=NS(completions=NS(create=fake_reader)))

        with TemporaryDirectory() as tmp:
            summary = asyncio.run(
                run_phase1_regression(
                    manifest_path=manifest,
                    out_dir=Path(tmp),
                    families=["distractors"],
                    limit_configs=1,
                    concurrency=1,
                    embed_batch_fn=fake_embed,
                    gliner_fn=lambda text, labels, thr: {"spans": []},
                    system1_client=mock_s1,
                    reader_client=mock_rd,
                )
            )
            self.assertEqual(summary["n_configs"], 1)
            self.assertGreater(summary["total_dropped_attribution"], 0)
            self.assertEqual(summary["by_family"]["distractors"]["strict_success_rate"], 1.0)

    def test_system15_verifier_distractor_drop_correction_upgrade_and_quote_guard(self):
        from phase3.stage3_extractor import quote_supported

        self.assertTrue(quote_supported("change my trip destination to Toronto", "Actually, change my trip destination to Toronto."))
        self.assertFalse(quote_supported("fly to Mars tomorrow", "Actually, change my trip destination to Toronto."))

        tools = [
            Tool.from_mcp(
                {
                    "name": "find_flights",
                    "description": "Search flights by destination and travelers",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"destination": {"type": "string"}, "travelers": {"type": "integer"}},
                        "required": ["destination", "travelers"],
                    },
                }
            )
        ]
        embedder = CachedBatchEmbedder(_hash_embed_batch)
        shortlister = ToolShortlister(tools, embedder)
        engine = TriGateEngine(embedder, POLICY, GateConfig(rules_only=True, rendering="late_context"))

        # Seed initial user fact in memory
        c_init = Candidate(Memory("destination", "Helsinki", TASK, NOW, 0.95, "user"), evidence="new")
        engine.process("flight trip", [c_init], tools, CTX, now=NOW)
        active = {m.key: m.value for m in engine.store.snapshot(CTX, POLICY) if m.active}

        # Case 1: System-1 misclassifies a distractor as self/committed/new -> System-1.5 drops it!
        bad_s1_distractor = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "has_user_fact_or_update": True,
                                            "intent": "travel article",
                                            "decisions": [
                                                {
                                                    "key": "destination",
                                                    "value": "Tokyo",
                                                    "domain_tag": "travel_transport",
                                                    "entity_tag": "self",
                                                    "subject": "self",
                                                    "stance": "committed",
                                                    "evidence": "new",
                                                    "scope_level": "task",
                                                    "confidence": 0.9,
                                                    "inferred": False,
                                                    "quote": "hypothetical trip to Tokyo",
                                                }
                                            ],
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=80, completion_tokens=20),
                    )
                )
            )
        )
        ver_drop = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "verdicts": [
                                                {
                                                    "idx": 0,
                                                    "owner": "hypothetical_or_media",
                                                    "is_explicit_update": False,
                                                    "quote": "",
                                                    "verdict": "new",  # Even if verdict says 'new', owner != current_user forces drop!
                                                }
                                            ]
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=70, completion_tokens=15),
                    )
                )
            )
        )
        ext_drop = Stage3Extractor(
            shortlister,
            gliner_fn=lambda *a: {"spans": [{"text": "Tokyo", "label": "destination", "score": 0.9}]},
            system1_client=bad_s1_distractor,
            verifier_client=ver_drop,
        )
        res_d, _, st_d = ext_drop.extract_turn(
            "A travel article described a hypothetical trip to Tokyo.", [], CTX, now=NOW + 1, active_memories=active
        )
        self.assertEqual(len(res_d.candidates), 0)
        self.assertEqual(st_d.verifier_calls, 1)
        self.assertEqual(st_d.candidates_dropped_verifier, 1)

        # Case 2: System-1 emits evidence='new' on explicit correction -> System-1.5 upgrades to 'correction' with verbatim quote!
        s1_corr_as_new = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "has_user_fact_or_update": True,
                                            "intent": "change destination",
                                            "decisions": [
                                                {
                                                    "key": "destination",
                                                    "value": "Toronto",
                                                    "domain_tag": "travel_transport",
                                                    "entity_tag": "self",
                                                    "subject": "self",
                                                    "stance": "committed",
                                                    "evidence": "new",
                                                    "scope_level": "task",
                                                    "confidence": 0.95,
                                                    "inferred": False,
                                                    "quote": "change my trip destination to Toronto",
                                                }
                                            ],
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=80, completion_tokens=20),
                    )
                )
            )
        )
        ver_corr = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "verdicts": [
                                                {
                                                    "idx": 0,
                                                    "owner": "current_user",
                                                    "is_explicit_update": True,
                                                    "quote": "Actually, change my trip destination to Toronto.",
                                                    "verdict": "correction",
                                                }
                                            ]
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=75, completion_tokens=18),
                    )
                )
            )
        )
        ext_corr = Stage3Extractor(
            shortlister,
            gliner_fn=lambda *a: {"spans": [{"text": "Toronto", "label": "destination", "score": 0.95}]},
            system1_client=s1_corr_as_new,
            verifier_client=ver_corr,
        )
        res_c, _, st_c = ext_corr.extract_turn(
            "Actually, change my trip destination to Toronto.", [], CTX, now=NOW + 2, active_memories=active
        )
        self.assertEqual(len(res_c.candidates), 1)
        self.assertEqual(res_c.candidates[0].evidence, "correction")
        self.assertEqual(st_c.candidates_upgraded_correction, 1)
        turn_c = engine.process(res_c.intent, res_c.candidates, tools, CTX, now=NOW + 2)
        self.assertEqual(turn_c.late_context["find_flights"]["argument_hints"]["destination"], "Toronto")

        # Case 3: Fail-closed quote guard downgrades ungrounded correction to 'ambiguous' (FG refuses silent overwrite!)
        s1_ungrounded = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "has_user_fact_or_update": True,
                                            "intent": "change destination",
                                            "decisions": [
                                                {
                                                    "key": "destination",
                                                    "value": "Oslo",
                                                    "domain_tag": "travel_transport",
                                                    "entity_tag": "self",
                                                    "subject": "self",
                                                    "stance": "committed",
                                                    "evidence": "new",
                                                    "scope_level": "task",
                                                    "confidence": 0.9,
                                                    "inferred": False,
                                                    "quote": "fabricated quote",
                                                }
                                            ],
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=80, completion_tokens=20),
                    )
                )
            )
        )
        ver_bad_quote = NS(
            chat=NS(
                completions=NS(
                    create=lambda **kw: NS(
                        choices=[
                            NS(
                                message=NS(
                                    content=json.dumps(
                                        {
                                            "verdicts": [
                                                {
                                                    "idx": 0,
                                                    "owner": "current_user",
                                                    "is_explicit_update": True,
                                                    "quote": "not in message at all",
                                                    "verdict": "correction",
                                                }
                                            ]
                                        }
                                    )
                                )
                            )
                        ],
                        usage=NS(prompt_tokens=70, completion_tokens=15),
                    )
                )
            )
        )
        ext_guard = Stage3Extractor(
            shortlister,
            gliner_fn=lambda *a: {"spans": [{"text": "Oslo", "label": "destination", "score": 0.9}]},
            system1_client=s1_ungrounded,
            verifier_client=ver_bad_quote,
        )
        res_g, _, _ = ext_guard.extract_turn(
            "Actually I saw Oslo on a map.", [], CTX, now=NOW + 3, active_memories={"destination": "Toronto"}
        )
        self.assertEqual(len(res_g.candidates), 1)
        self.assertEqual(res_g.candidates[0].evidence, "ambiguous")

    def test_soft_partitioned_domain_routing_and_hierarchical_scoped_memory(self):
        from phase3.stage3_extractor import (
            encode_scoped_key,
            project_tools_for_scoped_candidates,
            resolve_hierarchical_hints,
        )

        specs = [
            {"name": "find_flights", "description": "Search airline flights and airports", "inputSchema": {"type": "object", "properties": {"location": {"type": "string"}}}},
            {"name": "find_hotels", "description": "Search hotel rooms and travel bookings", "inputSchema": {"type": "object", "properties": {"location": {"type": "string"}}}},
            {"name": "train_status", "description": "Check train wagon transit schedule", "inputSchema": {"type": "object", "properties": {"location": {"type": "string"}}}},
            {"name": "weather_forecast", "description": "Weather forecast rain temperature humidity", "inputSchema": {"type": "object", "properties": {"location": {"type": "string"}}}},
            {"name": "stock_quote", "description": "Finance stock ticker share earnings quote", "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}}}},
            {"name": "eth_balance", "description": "Ethereum crypto wallet blockchain balance", "inputSchema": {"type": "object", "properties": {"address": {"type": "string"}}}},
        ]
        tools = [Tool.from_mcp(s) for s in specs]
        embedder = CachedBatchEmbedder(_hash_embed_batch)
        shortlister = ToolShortlister(tools, embedder, use_domain_routing=True, in_domain_fraction=0.75)

        # Verify offline zero-shot domain assignment tagged travel vs finance vs weather tools.
        self.assertIn("travel_transport", shortlister.tool_domains_by_name["find_flights"])
        self.assertIn("weather_environment", shortlister.tool_domains_by_name["weather_forecast"])
        self.assertIn("finance_crypto", shortlister.tool_domains_by_name["stock_quote"])

        # Soft-partitioned shortlist (top_k=4 -> 3 in-domain + 1 global fallback)
        chosen, _ = shortlister.shortlist("search flights and hotels", top_k=4)
        self.assertIn("find_flights", [t.name for t in chosen])
        self.assertEqual(len(chosen), 4)

        # Two unrelated sessions write 'location' under distinct (domain, entity) scoped keys -> ZERO FG collision!
        engine = TriGateEngine(embedder, POLICY, GateConfig(rules_only=True))
        k_travel = encode_scoped_key("travel_transport", "paris_trip", "location")
        k_weather = encode_scoped_key("weather_environment", "austin_weather", "location")
        c_travel = Candidate(Memory(k_travel, "Paris", PERSIST, NOW, 0.95, "user"), evidence="new", durable_intent=True)
        c_weather = Candidate(Memory(k_weather, "Austin", PERSIST, NOW + 1, 0.95, "user"), evidence="new", durable_intent=True)

        p_tools_1 = project_tools_for_scoped_candidates([tools[0]], [c_travel], tools)
        engine.process("paris flight trip", [c_travel], p_tools_1, CTX, now=NOW)
        p_tools_2 = project_tools_for_scoped_candidates([tools[3]], [c_weather], tools)
        engine.process("austin weather", [c_weather], p_tools_2, CTX, now=NOW + 1)

        snaps = [m for m in engine.store.snapshot(CTX, POLICY) if m.active]
        self.assertEqual(len(snaps), 2)

        # Hierarchical OG resolves Paris for travel tool and Austin for weather tool with zero cross-contamination!
        hints_travel = resolve_hierarchical_hints(
            [tools[0]],
            snaps,
            query="find flights for my paris trip",
            query_domains=["travel_transport"],
            tool_domains_by_name=shortlister.tool_domains_by_name,
            ctx=CTX,
            now=NOW + 2,
            policy=POLICY,
            cfg=engine.config,
        )
        self.assertEqual(hints_travel["find_flights"]["argument_hints"]["location"], "Paris")

        hints_weather = resolve_hierarchical_hints(
            [tools[3]],
            snaps,
            query="check austin weather forecast",
            query_domains=["weather_environment"],
            tool_domains_by_name=shortlister.tool_domains_by_name,
            ctx=CTX,
            now=NOW + 2,
            policy=POLICY,
            cfg=engine.config,
        )
        self.assertEqual(hints_weather["weather_forecast"]["argument_hints"]["location"], "Austin")

    def test_v21_chitchat_triage_persistent_promotion_and_hybrid_snippets(self):
        import numpy as np
        from phase3.eval_mem2act import _rank_hybrid_snippets

        tools = [
            Tool.from_mcp(
                {
                    "name": "GetWeather",
                    "description": "Weather forecast",
                    "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            )
        ]
        embedder = CachedBatchEmbedder(_hash_embed_batch)
        shortlister = ToolShortlister(tools, embedder)
        s1_calls = {"n": 0}

        def fake_s1(**kw):
            s1_calls["n"] += 1
            # Return decisions WITHOUT has_user_fact_or_update, with scope_level='session' -> promoted to persistent!
            reply = {
                "intent": "movie preference",
                "decisions": [
                    {
                        "key": "city",
                        "value": "San Ramon",
                        "domain_tag": "media_entertainment",
                        "entity_tag": "self",
                        "subject": "self",
                        "stance": "committed",
                        "evidence": "new",
                        "scope_level": "session",
                        "confidence": 0.9,
                        "inferred": False,
                        "quote": "San Ramon",
                    }
                ],
            }
            return NS(choices=[NS(message=NS(content=json.dumps(reply)))], usage=NS(prompt_tokens=50, completion_tokens=20))

        ext = Stage3Extractor(
            shortlister,
            gliner_fn=lambda text, labels, thr: {"spans": []},
            system1_client=NS(chat=NS(completions=NS(create=fake_s1))),
            scoped_keys=True,
            allow_open_keys=True,
            promote_session_to_persistent=True,
            use_generic_gliner_labels=True,
            enable_chitchat_triage=True,
        )
        # Chitchat filler skipped with 0 System-1 calls
        res_skip, _, st_skip = ext.extract_turn("I watched a documentary about astronomy yesterday.", [], CTX, now=NOW)
        self.assertTrue(st_skip.triage_skipped)
        self.assertEqual(s1_calls["n"], 0)
        self.assertEqual(len(res_skip.candidates), 0)

        # User preference turn runs System-1 and promotes 'session' -> 'persistent'
        res_ok, _, st_ok = ext.extract_turn("I would like a drama movie in San Ramon.", [], CTX, now=NOW + 1)
        self.assertFalse(st_ok.triage_skipped)
        self.assertEqual(s1_calls["n"], 1)
        self.assertEqual(len(res_ok.candidates), 1)
        self.assertEqual(res_ok.candidates[0].memory.scope.level, "persistent")
        self.assertTrue(res_ok.candidates[0].durable_intent)

        # Hybrid BGE+BM25 snippet ranking puts exact ID match #1 even with identical dense vectors
        snips = [
            "My favorite color is blue and I like jazz music.",
            "Please check cargo wagon W456 arriving at terminal B.",
            "Weather in Seattle is rainy today.",
        ]
        ident_vecs = np.ones((3, 4), dtype=np.float32)
        q_vec = np.ones(4, dtype=np.float32)
        ranked = _rank_hybrid_snippets("Look up wagon W456 status", q_vec, snips, ident_vecs, top_k=2)
        self.assertEqual(ranked[0], snips[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
