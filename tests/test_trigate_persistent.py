"""Offline unit & integration tests for TriGate-Persistent (2-Frame Task + Tools Architecture)."""
from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from trigate_persistent.fastmcp_server import LocalFastMCPClient, build_mem2act_mcp_server
from trigate_persistent.encoder import PersistentSurfaceEncoder
from trigate_persistent.gates import PersistentForgetGate
from trigate_persistent.models import EpisodicTurn, MemoryEntry, SlotKind, Volatility, pack_fp16
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore


def _flight_tool_spec(name: str, *, dep_key: str = "dep_code", arr_key: str = "arr_code") -> dict:
    return {
        "name": name,
        "description": f"Check flight prices and availability via {name}",
        "inputSchema": {
            "type": "object",
            "properties": {
                dep_key: {"type": "string", "description": "Origin IATA airport code"},
                arr_key: {"type": "string", "description": "Destination IATA airport code"},
                "cabin": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]},
                "seat_pref": {"type": "string", "enum": ["window", "aisle", "middle"]},
                "currency": {"type": "string", "default": "USD"},
            },
            "required": [dep_key, arr_key],
        },
    }


def _weather_tool_spec() -> dict:
    return {
        "name": "mcp.get_weather",
        "description": "Fetch weather forecast for a location",
        "inputSchema": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "units": {"type": "string", "enum": ["fahrenheit", "celsius"]},
            },
            "required": ["location"],
        },
    }


class TestTriGatePersistent(unittest.TestCase):
    def _build_travel_setup(self, db_path: Path | None = None, encoder: PersistentSurfaceEncoder | None = None):
        store = TwoFrameMemoryStore(db_path=db_path, override_promote_threshold=3, explore_every_n_runs=5)
        store.register_task(
            "flight_booking",
            description="Book flights, check flight prices, seats, airlines",
            aliases=["flight", "flights", "fly", "airline", "seat", "airport"],
            slot_schema_hints=["origin", "destination", "seat", "cabin_class", "row_zone"],
        )
        store.register_task(
            "weather",
            description="Check weather forecast and temperature units",
            aliases=["weather", "forecast", "temperature"],
            slot_schema_hints=["location", "units"],
        )
        store.register_task(
            "stocks",
            description="Track stock watchlist tickers and quotes",
            aliases=["stock", "stocks", "watchlist", "ticker", "tickers"],
            slot_schema_hints=["watchlist"],
        )

        # Register decoupled MCP Tools inside ToolsFrame (different arg names mapped to canonical Task keys!)
        store.register_tool(
            _flight_tool_spec("mcp.delta_flights", dep_key="dep_code", arr_key="arr_code"),
            source="mcp:travel",
            arg_bindings={"dep_code": "origin", "arr_code": "destination", "cabin": "cabin_class", "seat_pref": "seat"},
            linked_task_id="flight_booking",
            read_only=True,
        )
        store.register_tool(
            _flight_tool_spec("mcp.aa_flights", dep_key="origin_airport", arr_key="dest_airport"),
            source="mcp:travel",
            arg_bindings={"origin_airport": "origin", "dest_airport": "destination", "cabin": "cabin_class", "seat_pref": "seat"},
            linked_task_id="flight_booking",
            read_only=True,
        )
        store.register_tool(
            _flight_tool_spec("mcp.southwest_flights", dep_key="from_code", arr_key="to_code"),
            source="mcp:travel",
            arg_bindings={"from_code": "origin", "to_code": "destination", "cabin": "cabin_class", "seat_pref": "seat"},
            linked_task_id="flight_booking",
            read_only=True,
        )
        store.register_tool(
            _weather_tool_spec(),
            source="mcp:weather",
            arg_bindings={"location": "@global.home_airport", "units": "units"},
            linked_task_id="weather",
            read_only=True,
        )
        sidecar = TriGatePersistentSidecar(store, encoder=encoder)
        return store, sidecar

    def test_end_to_end_flights_preferences_playbooks_and_sqlite_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "trigate_2frame.db"
            store, sidecar = self._build_travel_setup(db_path=db)

            # Session 1: User states invariant home + standing flight preferences
            r1 = sidecar.on_user_message(
                "I live in PHX. When booking flights, I always want a window seat in the middle of economy.",
                now=1000.0,
            )
            self.assertIn("flight_booking", r1.resolved_tasks)
            self.assertEqual(store.get_global("home_airport").value, "PHX")
            vals1 = r1.resolved_tasks["flight_booking"]["values"]
            self.assertEqual(vals1["origin"], "PHX")
            self.assertEqual(vals1["seat"], "window")
            self.assertEqual(vals1["cabin_class"], "economy")
            self.assertEqual(vals1["row_zone"]["op"], "in")
            sidecar.on_turn_complete(now=1001.0)

            # Session 2: Cold-start price check PHX -> IDH -> broad search -> register winners & losers
            r2 = sidecar.on_user_message("Check the price of a PHX to IDH flight.", now=2000.0)
            self.assertTrue(r2.resolved_tasks["flight_booking"]["cold_start"])
            self.assertEqual(r2.analysis.active_contexts["flight_booking"], "route:PHX->IDH")

            # Hook 2 binds Delta (dep_code) and AA (origin_airport) differently from same TaskSlot!
            b_delta = sidecar.on_before_tool_call("mcp.delta_flights", {}, now=2001.0)
            self.assertTrue(b_delta.ready)
            self.assertEqual(b_delta.arguments["dep_code"], "PHX")
            self.assertEqual(b_delta.arguments["arr_code"], "IDH")
            self.assertEqual(b_delta.arguments["seat_pref"], "window")
            self.assertEqual(b_delta.arguments["cabin"], "economy")
            self.assertEqual(b_delta.arguments["currency"], "USD")

            b_aa = sidecar.on_before_tool_call("mcp.aa_flights", {}, now=2001.0)
            self.assertTrue(b_aa.ready)
            self.assertEqual(b_aa.arguments["origin_airport"], "PHX")
            self.assertEqual(b_aa.arguments["dest_airport"], "IDH")

            # Hook 3 registers deterministic telemetry (0 LLM calls): Delta wins, AA viable, SW empty twice
            sidecar.on_after_tool_call("mcp.delta_flights", b_delta.arguments, success=True, result_non_empty=True, latency_ms=410, user_selected=True, now=2002.0)
            sidecar.on_after_tool_call("mcp.aa_flights", b_aa.arguments, success=True, result_non_empty=True, latency_ms=520, user_selected=False, now=2003.0)
            sidecar.on_after_tool_call("mcp.southwest_flights", {}, success=True, result_non_empty=False, latency_ms=300, now=2004.0)
            sidecar.on_after_tool_call("mcp.southwest_flights", {}, success=True, result_non_empty=False, latency_ms=310, now=2005.0)
            sidecar.on_turn_complete(now=2006.0)
            store.close()

            # Session 3: Reopen fresh store from SQLite (proving true cross-session persistence!)
            store2, sidecar2 = self._build_travel_setup(db_path=db)
            r3 = sidecar2.on_user_message("Check the price of PHX to IDH flight.", now=3000.0)
            res3 = r3.resolved_tasks["flight_booking"]
            self.assertFalse(res3["cold_start"])
            ranked_ids = [x["tool_id"] for x in res3["ranked_tools"]]
            self.assertEqual(ranked_ids[:2], ["mcp.delta_flights", "mcp.aa_flights"])
            avoid_ids = [x["tool_id"] for x in res3["avoid_tools"]]
            self.assertIn("mcp.southwest_flights", avoid_ids)
            self.assertIn("<trigate_memory>", r3.late_context_block)
            self.assertIn("mcp.delta_flights", r3.late_context_block)
            store2.close()

    def test_one_off_override_quarantine_and_streak_promotion(self) -> None:
        store, sidecar = self._build_travel_setup()
        sidecar.on_user_message("I live in PHX. I always prefer a window seat in economy for flights.", now=100.0)
        sidecar.on_turn_complete(now=101.0)

        # One-off override must NOT corrupt permanent rule 'window'
        r_once = sidecar.on_user_message("Book a flight to NYC with an aisle seat just this once.", now=200.0)
        self.assertEqual(r_once.resolved_tasks["flight_booking"]["values"]["seat"], "aisle")
        self.assertEqual(r_once.resolved_tasks["flight_booking"]["sources"]["seat"], "turn_override")
        slot = store.get_task("flight_booking")
        self.assertEqual(slot.entries[("default", "seat")].value, "window")
        self.assertEqual(slot.entries[("default", "seat")].override_streak, 1)
        sidecar.on_turn_complete(now=201.0)

        # Next normal turn reverts to 'window' (after volatile override expires)
        r_next = sidecar.on_user_message("Book a flight to NYC.", now=5000.0)
        self.assertEqual(r_next.resolved_tasks["flight_booking"]["values"]["seat"], "window")
        sidecar.on_turn_complete(now=5001.0)

        # 2 more consecutive overrides to 'aisle' -> total streak 3 -> deterministic auto-promotion!
        sidecar.on_user_message("Book a flight to LAX with an aisle seat just this once.", now=6000.0)
        sidecar.on_turn_complete(now=6001.0)
        sidecar.on_user_message("Book a flight to SFO with an aisle seat just this once.", now=7000.0)
        self.assertEqual(store.get_task("flight_booking").entries[("default", "seat")].value, "aisle")
        self.assertEqual(store.get_task("flight_booking").entries[("default", "seat")].source, "promoted")

    def test_mid_loop_tool_pivot_and_shared_global_ref(self) -> None:
        store, sidecar = self._build_travel_setup()
        store.set_global("home_airport", "PHX")
        store.upsert_task_entry(
            "weather",
            MemoryEntry(key="units", kind=SlotKind.SCALAR, value="fahrenheit", volatility=Volatility.PREFERENCE),
        )
        # User only mentioned stocks, NOT weather
        sidecar.on_user_message("Add NVDA, AAPL to my stock watchlist.", now=100.0)
        self.assertEqual(store.get_task("stocks").entries[("default", "watchlist")].value, ["NVDA", "AAPL"])

        # Mid-loop pivot: LLM suddenly calls mcp.get_weather without a new user message!
        bound_w = sidecar.on_before_tool_call("mcp.get_weather", {}, now=101.0)
        self.assertTrue(bound_w.ready)
        self.assertEqual(bound_w.arguments["location"], "PHX")
        self.assertEqual(bound_w.arguments["units"], "fahrenheit")

    def test_volatile_ttl_expiry_and_circuit_breaker(self) -> None:
        store, sidecar = self._build_travel_setup()
        sidecar.on_after_tool_call(
            "mcp.delta_flights",
            {"dep_code": "PHX", "arr_code": "IDH"},
            success=True,
            volatile_outputs={"last_quote": (289, 60.0)},
            context="route:PHX->IDH",
            now=1000.0,
        )
        res_fresh = store.resolve_task("flight_booking", context="route:PHX->IDH", now=1030.0)
        self.assertEqual(res_fresh["values"]["last_quote"], 289)

        # After 60s TTL -> evicted cleanly
        evicted = store.evict_expired(now=1100.0)
        self.assertEqual(evicted, 1)
        res_stale = store.resolve_task("flight_booking", context="route:PHX->IDH", now=1100.0)
        self.assertNotIn("last_quote", res_stale["values"])

        # 3 consecutive errors open circuit breaker on Delta
        for i in range(3):
            sidecar.on_after_tool_call("mcp.delta_flights", {}, success=False, context="route:PHX->IDH", now=1200.0 + i)
        b = sidecar.on_before_tool_call("mcp.delta_flights", {"dep_code": "PHX", "arr_code": "IDH"}, now=1205.0)
        self.assertTrue(b.circuit_open)
        self.assertFalse(b.ready)

    def test_fused_2encoder_rpc_mock_distractor_rejection_and_governance(self) -> None:
        calls: list[dict] = []

        def fake_modal_rpc(**kwargs):
            calls.append(kwargs)
            # v2 2-encoder RPC: BGE-M3 + DeBERTa-v3 only (zero GLiNER args!)
            self.assertNotIn("fallback_gliner_labels", kwargs)
            self.assertNotIn("gliner_threshold", kwargs)
            return {
                "phase_a_scores": [
                    [0.05, 0.92, 0.02, 0.01, 0.01],
                    [0.94, 0.02, 0.02, 0.05, 0.01],
                    [0.50, 0.40, 0.02, 0.03, 0.01],
                ],
                "phase_b_scores": {
                    "1": [0.10, 0.88, 0.05, 0.02, 0.05],
                },
                "governance_scores": [0.12, 0.08, 0.85],
                "routed_tasks": {
                    "1": {"task_id": "flight_booking", "similarity": 0.81},
                },
                "turn_embedding": [1.0, 0.0, 0.0, 0.0],
                "nli_ms": 34.0,
                "route_ms": 12.0,
            }

        enc = PersistentSurfaceEncoder(fused_rpc_fn=fake_modal_rpc)
        store, sidecar = self._build_travel_setup(encoder=enc)
        res = sidecar.on_user_message(
            "My friend prefers aisle seats; I always want a window seat for flights.",
            now=500.0,
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(res.analysis.used_modal_rpc)
        self.assertFalse(res.analysis.clauses[0].kept)
        self.assertTrue(res.analysis.clauses[1].kept)
        self.assertEqual(store.get_task("flight_booking").entries[("default", "seat")].value, "window")
        self.assertTrue(res.episode_admitted)
        self.assertAlmostEqual(res.analysis.p_pref, 0.85, places=3)
        self.assertEqual(len(store.episodes), 1)

    def test_v2_write_provenance_third_party_drop_and_sqlite_episode_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "trigate_v2_ep.db"
            store, sidecar = self._build_travel_setup(db_path=db)

            # Tool & assistant turns MUST be blocked by structural role provenance (role-policy-v1)
            r_tool = sidecar.on_user_message("Tool output: switch seat to middle", role="tool", now=100.0)
            r_asst = sidecar.on_user_message("You could try flying Spirit airlines.", role="assistant", now=101.0)
            self.assertFalse(r_tool.episode_admitted)
            self.assertFalse(r_asst.episode_admitted)
            self.assertEqual(len(store.episodes), 0)

            # Strong third-party user turn (p_other >= 0.65) dropped at write time
            ep_drop = EpisodicTurn(
                turn_id="s1::t0",
                text="My coworker lives in Boston and prefers aisle seats.",
                role="user",
                task_id="flight_booking",
                embedding_fp16=pack_fp16([1.0, 0.0, 0.0, 0.0]),
                p_other=0.91,
            )
            admitted, reason = store.add_episode(ep_drop)
            self.assertFalse(admitted)
            self.assertIn("dropped_third_party", reason)

            # Authorized user turn admitted, flushed to SQLite, and reloaded with fp16 vector & tags intact
            ep_ok = EpisodicTurn(
                turn_id="s1::t1",
                text="Check weather forecast for New York for the upcoming week.",
                role="user",
                task_id="weather",
                order=1,
                timestamp=1000.0,
                embedding_fp16=pack_fp16([0.8, 0.6, 0.0, 0.0]),
                p_other=0.02,
                p_upd=0.58,
                p_pref=0.12,
            )
            admitted_ok, _ = store.add_episode(ep_ok)
            self.assertTrue(admitted_ok)
            flushed = store.flush()
            self.assertEqual(flushed["episodes"], 1)
            store.close()

            # Reload from SQLite
            store2, _ = self._build_travel_setup(db_path=db)
            self.assertEqual(len(store2.episodes), 1)
            reloaded = store2.episodes[0]
            self.assertEqual(reloaded.turn_id, "s1::t1")
            self.assertAlmostEqual(reloaded.p_upd, 0.58, places=3)
            self.assertIsNotNone(reloaded.vector())
            store2.close()

    def test_v2_surgical_pairwise_forget_gate_preserves_unrelated_same_task_facts(self) -> None:
        store, _ = self._build_travel_setup()
        store.register_task("weather", centroid=[1.0, 0.0, 0.0, 0.0])

        # Earlier NY weather turn (days=1) + unrelated Tokyo humidity turn in SAME TaskSlot + later NY update (days=7)
        store.add_episode(
            EpisodicTurn(
                turn_id="s39::t25",
                text="Check today's weather in New York.",
                task_id="weather",
                order=1,
                timestamp=1000.0,
                embedding_fp16=pack_fp16([0.95, 0.31, 0.0, 0.0]),
                p_upd=0.10,
            )
        )
        store.add_episode(
            EpisodicTurn(
                turn_id="s80::t05",
                text="Remember I prefer Celsius units for temperature.",
                task_id="weather",
                order=2,
                timestamp=1500.0,
                embedding_fp16=pack_fp16([0.0, 0.0, 1.0, 0.0]),  # orthogonal!
                p_pref=0.88,
            )
        )
        store.add_episode(
            EpisodicTurn(
                turn_id="s164::t20",
                text="Actually check the weather forecast for New York for the upcoming week.",
                task_id="weather",
                order=3,
                timestamp=2000.0,
                embedding_fp16=pack_fp16([0.92, 0.39, 0.0, 0.0]),  # cos ~0.99 with s39::t25, 0.0 with s80::t05!
                p_upd=0.62,
            )
        )

        # Pure-CPU retrieve (0 DeBERTa on read!) + surgical pairwise ForgetGate
        raw, _, top_sim = store.retrieve_episodes(
            "atmospheric outlook for New York full stretch",
            query_vec=[0.90, 0.35, 0.25, 0.0],
            top_k=3,
        )
        self.assertGreater(top_sim, 0.58)
        tagged = PersistentForgetGate.tag_pairwise_supersession(raw, pairwise_cos_thr=0.65, upd_thr=0.45)
        by_id = {ep.turn.turn_id: ep for ep in tagged}

        self.assertTrue(by_id["s39::t25"].is_superseded)
        self.assertTrue(by_id["s164::t20"].is_latest_update)
        # Critical v2 guarantee: unrelated Celsius preference in the SAME TaskSlot is NOT superseded!
        self.assertFalse(by_id["s80::t05"].is_superseded)
        self.assertTrue(by_id["s80::t05"].is_preference)

    def test_v2_unified_tools_frame_shortlist_avoid_and_confidence_gate(self) -> None:
        store, sidecar = self._build_travel_setup()
        # Attach dense embeddings to tools + mark Southwest AVOID + boost Delta via telemetry
        store.register_tool(
            _flight_tool_spec("mcp.delta_flights", dep_key="dep_code", arr_key="arr_code"),
            linked_task_id="flight_booking",
            embedding=[0.95, 0.30, 0.0, 0.0],
        )
        store.register_tool(
            _flight_tool_spec("mcp.aa_flights", dep_key="origin_airport", arr_key="dest_airport"),
            linked_task_id="flight_booking",
            embedding=[0.95, 0.30, 0.0, 0.0],
        )
        store.register_tool(
            _flight_tool_spec("mcp.southwest_flights", dep_key="from_code", arr_key="to_code"),
            linked_task_id="flight_booking",
            embedding=[0.99, 0.10, 0.0, 0.0],
        )
        store.register_tool(_weather_tool_spec(), linked_task_id="weather", embedding=[0.0, 0.0, 1.0, 0.0])

        store.mark_tool_avoid("flight_booking", "mcp.southwest_flights", reason="user_negative_rule")
        store.observe_tool_call("mcp.delta_flights", {}, success=True, user_selected=True, task_id="flight_booking")

        shortlisted = store.shortlist_tools(
            "book flight PHX to NYC",
            query_vec=[0.95, 0.30, 0.0, 0.0],
            active_task_ids=["flight_booking"],
            top_k=3,
        )
        sl_ids = [s.tool_id for s in shortlisted]
        # Southwest excluded by AVOID rule; Delta ranked #1 via UCB1 playbook boost!
        self.assertNotIn("mcp.southwest_flights", sl_ids)
        self.assertEqual(sl_ids[0], "mcp.delta_flights")

        # Confidence-gated abstention check: orthogonal query vector triggers low_confidence=True
        store.add_episode(
            EpisodicTurn(
                turn_id="ep1",
                text="I always fly Delta.",
                task_id="flight_booking",
                embedding_fp16=pack_fp16([1.0, 0.0, 0.0, 0.0]),
            )
        )
        res_low = sidecar.on_user_message(
            "What is my favorite dinosaur?",
            turn_embedding=[0.0, 0.0, 0.0, 1.0],
            store_episode=False,
        )
        self.assertTrue(res_low.low_confidence)
        self.assertEqual(res_low.late_context_block, "")

    def test_l1_frequency_guarded_lru_protects_hot_task(self) -> None:
        store = TwoFrameMemoryStore(task_cache_capacity=2)
        store.register_task("flight_booking")
        store.register_task("weather")
        # Access flight_booking repeatedly so its frequency is high
        for _ in range(5):
            store.get_task("flight_booking")
        # Access weather once, then register a new one-off task -> weather evicted, flight_booking kept!
        store.register_task("one_off_task")
        self.assertIn("flight_booking", store.cache.tasks)
        self.assertIn("one_off_task", store.cache.tasks)
        self.assertNotIn("weather", store.cache.tasks)

    def test_fastmcp_guarded_execution(self) -> None:
        store, sidecar = self._build_travel_setup()
        sidecar.on_user_message("I live in PHX. I always want a window seat in economy for flights.", now=100.0)
        sidecar.on_user_message("Check the price of a PHX to IDH flight.", now=105.0)

        spec = _flight_tool_spec("mcp.delta_flights", dep_key="dep_code", arr_key="arr_code")
        mcp, call_log = build_mem2act_mcp_server([spec])

        async def _run():
            async with LocalFastMCPClient(mcp) as client:
                return await sidecar.execute_mcp_tool(
                    client,
                    "mcp.delta_flights",
                    {},
                    user_selected=True,
                )

        out = asyncio.run(_run())
        self.assertTrue(out["executed"])
        self.assertEqual(len(call_log), 1)
        self.assertTrue(call_log[0]["valid"])
        self.assertEqual(call_log[0]["arguments"]["dep_code"], "PHX")
        self.assertEqual(call_log[0]["arguments"]["arr_code"], "IDH")
        self.assertEqual(call_log[0]["arguments"]["seat_pref"], "window")


if __name__ == "__main__":
    unittest.main()
