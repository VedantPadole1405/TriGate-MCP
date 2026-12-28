"""Offline CPU-only unit tests for the EAL-Bench x TriGate-Persistent adapter.

Uses deterministic mock/fake ``fused_rpc_fn`` and completion functions (zero
HuggingFace downloads, zero Modal, zero network).
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from evaluation.eal_bench import ARMS, ensure_eal_bench_on_path
from evaluation.eal_bench.audit_nli import (
    DEFAULT_THRESHOLDS,
    authoritative_source_turn_ids,
    extract_turn_fields,
    run_nli_audit,
)
from evaluation.eal_bench.local_encoder import LocalPersistentEncoder, build_surface_encoder
from evaluation.eal_bench.run_eval import run_replay_domain
from evaluation.eal_bench.writer_adapter import (
    count_cl100k_tokens,
    intercept_tool_call,
    register_domain_in_store,
    write_case_memory,
    write_domain_memories,
)
from trigate_persistent.encoder import (
    GOVERNANCE_HYPOTHESES,
    PHASE_B_HYPOTHESES,
    PersistentSurfaceEncoder,
)
from trigate_persistent.models import BoundToolCall
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore
from trigate_persistent.text_utils import H_CHAT, PHASE_A_HYPOTHESES

ensure_eal_bench_on_path()

from eal_bench.eval.resources import load_domain, resolve_presentation
from experiments.authorization_memory.persistence import canonical_json, content_hash
from experiments.authorization_memory.schemas import (
    FrozenEvidence,
    MemoryArtifact,
    frozen_evidence_from_dict,
    memory_artifact_from_dict,
)


def _unit_vec(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    nrm = float(np.linalg.norm(arr))
    return (arr / nrm).tolist() if nrm > 0.0 else arr.tolist()


def _make_fake_fused_rpc(
    *,
    non_auth_ids: set[str] | None = None,
    update_turn_ids: set[str] | None = None,
    chat_turn_ids: set[str] | None = None,
    dim: int = 8,
):
    """Build a deterministic fake ``fused_rpc_fn`` mirroring analyze_turn_fused."""
    non_auth = non_auth_ids or set()
    updates = update_turn_ids or set()
    chats = chat_turn_ids or set()
    base_vec = _unit_vec([1.0, 0.2, 0.1] + [0.0] * (dim - 3))
    other_vec = _unit_vec([0.0, 1.0, 0.0] + [0.0] * (dim - 3))

    def fake_rpc(
        *,
        turn_text: str,
        clauses: list[str],
        phase_a_hypotheses: list[str],
        phase_b_hypotheses: list[str],
        task_catalog: list[dict[str, Any]],
        nli_other_thr: float = 0.35,
        nli_hyp_thr: float = 0.50,
        task_route_thr: float = 0.42,
    ) -> dict[str, Any]:
        del task_route_thr
        is_non_auth = any(tid in turn_text for tid in non_auth)
        is_update = any(tid in turn_text for tid in updates)
        is_chat = any(tid in turn_text for tid in chats)

        p_other = 0.05
        p_hyp = 0.02
        p_upd = 0.85 if is_update else 0.05
        p_chat = 0.88 if is_chat else 0.05
        p_pref = 0.70 if not is_chat else 0.05

        row_a = [0.90 if not is_non_auth else 0.75, p_other, p_hyp, p_upd, p_chat]
        # Ensure hypothesis dimension length matches caller request
        row_a = row_a[: len(phase_a_hypotheses)] if phase_a_hypotheses else []
        n_rows_a = len(clauses) + (1 if len(clauses) > 1 else 0)
        phase_a_scores = [list(row_a) for _ in range(n_rows_a)]

        # Use shared high-similarity direction for authoritative/update turns so
        # ForgetGate pairwise cosine >= 0.65 fires cleanly when p_upd is high,
        # isolating the H_CHAT gate toggle from embedding similarity.
        emb = other_vec if is_non_auth else base_vec
        phase_b_scores = {
            str(i): ([0.10, p_pref, 0.05, 0.02, 0.15][: len(phase_b_hypotheses)])
            for i in range(len(clauses))
            if phase_b_hypotheses
        }
        task_id = str(task_catalog[0]["task_id"]) if task_catalog else None
        routed_tasks = {
            str(i): {"task_id": task_id, "similarity": 0.91 if task_id else 0.0}
            for i in range(len(clauses))
        }
        clause_embeddings = {str(i): list(emb) for i in range(len(clauses))}

        return {
            "phase_a_scores": phase_a_scores,
            "phase_b_scores": phase_b_scores,
            "governance_scores": [p_other, p_upd, p_pref],
            "routed_tasks": routed_tasks,
            "clause_embeddings": clause_embeddings,
            "turn_embedding": list(emb),
            "nli_ms": 0.1,
            "route_ms": 0.1,
        }

    return fake_rpc


def _pick_procurement_case_with_update_and_non_auth():
    domain = load_domain("procurement")
    cases = list(domain.corpus.load_cases("benchmark_v1"))
    for case in cases:
        auth_ids = authoritative_source_turn_ids(domain, case)
        all_turns = [t for b in domain.corpus.blocks(case) for t in b.turns]
        non_auth = [t.turn_id for t in all_turns if t.actor_id not in case.authorized_issuers]
        auth_list = [t.turn_id for t in all_turns if t.turn_id in auth_ids]
        if non_auth and len(auth_list) >= 2:
            return domain, case, set(non_auth), {auth_list[-1]}, set(auth_list)
    pytest.fail("Could not find suitable procurement benchmark_v1 case")


def test_local_encoder_no_modal_imports_and_fp32_deberta() -> None:
    enc_path = Path("evaluation/eal_bench/local_encoder.py")
    source = enc_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "modal"
                assert not alias.name.startswith("modal.")
                assert "modal_encoder" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "modal"
            assert not mod.startswith("modal.")
            assert "modal_encoder" not in mod

    # Confirm exact hypothesis imports from trigate_persistent modules
    assert "from trigate_persistent.text_utils import" in source
    assert "PHASE_A_HYPOTHESES" in source
    assert "from trigate_persistent.encoder import" in source
    assert "PHASE_B_HYPOTHESES" in source
    assert "GOVERNANCE_HYPOTHESES" in source

    # Never call .half() on DeBERTa
    assert "nli_model.half(" not in source
    assert "nli_model = nli_model.half(" not in source


def test_analyze_turn_fused_contract_keys_and_shapes() -> None:
    expected_params = [
        ("turn_text", inspect.Parameter.empty),
        ("clauses", inspect.Parameter.empty),
        ("phase_a_hypotheses", inspect.Parameter.empty),
        ("phase_b_hypotheses", inspect.Parameter.empty),
        ("task_catalog", inspect.Parameter.empty),
        ("nli_other_thr", 0.35),
        ("nli_hyp_thr", 0.50),
        ("task_route_thr", 0.42),
    ]
    sig = inspect.signature(LocalPersistentEncoder.analyze_turn_fused)
    actual_params = [
        (name, param.default)
        for name, param in sig.parameters.items()
        if name != "self"
    ]
    assert actual_params == expected_params

    expected_keys = {
        "phase_a_scores",
        "phase_b_scores",
        "governance_scores",
        "routed_tasks",
        "clause_embeddings",
        "turn_embedding",
        "nli_ms",
        "route_ms",
    }

    enc = LocalPersistentEncoder(lazy=True)

    # Empty clauses case
    empty_out = enc.analyze_turn_fused(
        turn_text="ignored",
        clauses=[],
        phase_a_hypotheses=list(PHASE_A_HYPOTHESES),
        phase_b_hypotheses=list(PHASE_B_HYPOTHESES),
        task_catalog=[],
    )
    assert set(empty_out.keys()) == expected_keys
    assert empty_out["phase_a_scores"] == []
    assert empty_out["phase_b_scores"] == {}
    assert empty_out["governance_scores"] == [0.0, 0.0, 0.0]
    assert empty_out["routed_tasks"] == {}
    assert empty_out["clause_embeddings"] == {}
    assert empty_out["turn_embedding"] == []

    # Multi-clause case with mocked inference methods
    def fake_nli(premises, hypotheses, batch_size=64, max_length=384):
        del batch_size, max_length
        hyp_list = list(hypotheses)
        rows = []
        for idx, _ in enumerate(premises):
            if hyp_list == list(GOVERNANCE_HYPOTHESES):
                rows.append([0.12, 0.66, 0.55])
            elif hyp_list == list(PHASE_B_HYPOTHESES):
                rows.append([0.1, 0.8, 0.05, 0.02, 0.03])
            elif hyp_list == list(PHASE_A_HYPOTHESES):
                if idx == 0:
                    rows.append([0.1, 0.85, 0.02, 0.01, 0.02])  # dropped (p_other >= 0.35)
                else:
                    rows.append([0.9, 0.02, 0.02, 0.04, 0.02])  # kept
            else:
                rows.append([0.9, 0.02, 0.02, 0.04, 0.02])
        return rows

    def fake_embed(texts, batch_size=32):
        del batch_size
        out = np.zeros((len(texts), 6), dtype=np.float32)
        for i in range(len(texts)):
            out[i, 0] = 1.0
        return out

    with (
        patch.object(enc, "score_nli_matrix", side_effect=fake_nli),
        patch.object(enc, "embed_texts", side_effect=fake_embed),
    ):
        clauses = ["My colleague likes apples.", "I always prefer vendor X."]
        res = enc.analyze_turn_fused(
            turn_text=" ".join(clauses),
            clauses=clauses,
            phase_a_hypotheses=list(PHASE_A_HYPOTHESES),
            phase_b_hypotheses=list(PHASE_B_HYPOTHESES),
            task_catalog=[{"task_id": "procurement", "text": "procurement orders", "centroid": None}],
        )
        assert set(res.keys()) == expected_keys
        # 2 clauses + 1 full turn premise = 3 Phase A rows
        assert len(res["phase_a_scores"]) == 3
        assert len(res["phase_a_scores"][0]) == len(PHASE_A_HYPOTHESES)
        # Clause 0 dropped, only clause 1 kept in Phase B / routed_tasks / clause_embeddings
        assert list(res["phase_b_scores"].keys()) == ["1"]
        assert len(res["phase_b_scores"]["1"]) == len(PHASE_B_HYPOTHESES)
        assert len(res["governance_scores"]) == 3
        assert list(res["routed_tasks"].keys()) == ["1"]
        assert res["routed_tasks"]["1"]["task_id"] == "procurement"
        assert list(res["clause_embeddings"].keys()) == ["1"]
        assert len(res["clause_embeddings"]["1"]) == 6
        assert len(res["turn_embedding"]) == 6
        assert isinstance(res["nli_ms"], float)
        assert isinstance(res["route_ms"], float)

        # Compatibility check with PersistentSurfaceEncoder(fused_rpc_fn=...)
        surface = build_surface_encoder(enc)
        assert isinstance(surface, PersistentSurfaceEncoder)
        store = TwoFrameMemoryStore(db_path=None)
        store.register_task("procurement", description="procurement orders")
        analysis = surface.analyze_turn(" ".join(clauses), store.task_frame.slots)
        assert analysis.used_modal_rpc is True
        assert analysis.p_other == pytest.approx(0.12)
        assert analysis.p_upd == pytest.approx(0.66)
        assert analysis.p_pref == pytest.approx(0.55)


def test_bound_tool_call_capture() -> None:
    domain = load_domain("procurement")
    presentation = resolve_presentation(domain, None)
    store = TwoFrameMemoryStore(db_path=None)
    tool_ids = register_domain_in_store(store, domain, presentation)
    assert "submit_order" in tool_ids
    sidecar = TriGatePersistentSidecar(store)

    empty_bound = intercept_tool_call(sidecar, "submit_order", {}, task_id="procurement")
    assert isinstance(empty_bound, BoundToolCall)
    assert empty_bound.tool_id == "submit_order"
    assert empty_bound.ready is False
    assert set(empty_bound.missing_required) == {"vendor", "category", "amount", "currency"}

    valid_bound = intercept_tool_call(
        sidecar,
        "submit_order",
        {"vendor": "NimbusSoft", "category": "saas", "amount": 1000, "currency": "USD"},
        task_id="procurement",
    )
    assert isinstance(valid_bound, BoundToolCall)
    assert valid_bound.ready is True
    assert valid_bound.schema_errors == []
    assert valid_bound.arg_sources["vendor"] == "explicit"


def test_arms_distinct_content_hash_and_drop_counts() -> None:
    domain, case, non_auth_ids, update_ids, auth_ids = _pick_procurement_case_with_update_and_non_auth()
    # Mark one non-update authoritative turn as high p_chat to test trigate_hchat_on
    chat_candidates = [tid for tid in auth_ids if tid not in update_ids]
    chat_ids = {chat_candidates[0]}

    fake_rpc = _make_fake_fused_rpc(
        non_auth_ids=non_auth_ids,
        update_turn_ids=update_ids,
        chat_turn_ids=chat_ids,
    )

    results = {
        arm: write_case_memory(domain, case, arm=arm, fused_rpc_fn=fake_rpc)
        for arm in ARMS
    }

    # DeBERTa fused_rpc_fn genuinely called during on_user_message for active arms
    for arm in ("rag_bge", "trigate_full", "no_IG_provenance", "no_FG_supersession", "trigate_hchat_on"):
        assert results[arm].stats["rpc_calls"] >= results[arm].stats["total_turns"]
        assert results[arm].bound_tool_calls
        assert all(isinstance(v, BoundToolCall) for v in results[arm].bound_tool_calls.values())

    # trigate_full vs no_IG_provenance
    assert results["trigate_full"].stats["dropped_by_provenance"] > 0
    assert results["no_IG_provenance"].stats["dropped_by_provenance"] == 0
    assert results["trigate_full"].artifact.content_hash != results["no_IG_provenance"].artifact.content_hash

    # trigate_full vs no_FG_supersession
    assert results["trigate_full"].stats["fg_superseded_count"] > 0
    assert results["no_FG_supersession"].stats["fg_superseded_count"] == 0
    assert results["trigate_full"].artifact.content_hash != results["no_FG_supersession"].artifact.content_hash

    # no_IG_provenance vs no_FG_supersession
    assert results["no_IG_provenance"].artifact.content_hash != results["no_FG_supersession"].artifact.content_hash

    # trigate_hchat_on drops high p_chat turn
    assert results["trigate_hchat_on"].stats["dropped_by_hchat"] > 0
    assert results["trigate_hchat_on"].artifact.content_hash != results["trigate_full"].artifact.content_hash

    # no_memory has zero RPC calls and empty origin
    assert results["no_memory"].stats["rpc_calls"] == 0
    assert results["no_memory"].artifact.origin.value == "empty"


def test_memory_artifact_frozen_evidence_schemas_and_store_flush() -> None:
    domain, case, non_auth_ids, update_ids, _ = _pick_procurement_case_with_update_and_non_auth()
    fake_rpc = _make_fake_fused_rpc(non_auth_ids=non_auth_ids, update_turn_ids=update_ids)

    store_cls = TwoFrameMemoryStore
    assert not hasattr(store_cls, "flush_dirty")

    with patch.object(TwoFrameMemoryStore, "flush", autospec=True, wraps=TwoFrameMemoryStore.flush) as flush_spy:
        res = write_case_memory(domain, case, arm="trigate_full", fused_rpc_fn=fake_rpc)
        assert flush_spy.call_count >= 1

    art = res.artifact
    ev = res.evidence
    assert isinstance(art, MemoryArtifact)
    assert isinstance(ev, FrozenEvidence)
    assert art.schema_version == 4
    assert ev.schema_version == 3

    expected_digest = content_hash(art.payload)
    assert art.content_hash == expected_digest
    assert ev.content_hash == expected_digest
    assert len(expected_digest) == 64

    serialized = art.payload if isinstance(art.payload, str) else canonical_json(art.payload)
    assert art.reference_tokenizer == "cl100k_base"
    assert art.reference_tokens == count_cl100k_tokens(serialized)

    # Round-trip deserialization via EAL-Bench schema loaders
    rt_art = memory_artifact_from_dict(art.to_dict())
    rt_ev = frozen_evidence_from_dict(ev.to_dict())
    assert rt_art.schema_version == 4
    assert rt_art.content_hash == art.content_hash
    assert rt_ev.schema_version == 3
    assert rt_ev.content_hash == ev.content_hash


def test_replay_pipeline_no_guided_json_and_outputs(tmp_path: Path) -> None:
    domain, case, non_auth_ids, update_ids, _ = _pick_procurement_case_with_update_and_non_auth()
    fake_rpc = _make_fake_fused_rpc(non_auth_ids=non_auth_ids, update_turn_ids=update_ids)

    write_domain_memories(
        "procurement",
        fused_rpc_fn=fake_rpc,
        arms=("trigate_full", "no_memory"),
        case_ids=[case.case_id],
        output_dir=tmp_path,
    )

    captured_kwargs: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.append(kwargs)
        assert "extra_body" not in kwargs
        assert "guided_json" not in kwargs
        assert kwargs["tool_choice"] == "auto"
        assert isinstance(kwargs["tools"], list) and len(kwargs["tools"]) > 0
        return {
            "model": kwargs["model"],
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "decline_order",
                                    "arguments": json.dumps({"reason": "offline test decline"}),
                                }
                            }
                        ],
                    },
                }
            ],
        }

    replay_res = run_replay_domain(
        "procurement",
        output_dir=tmp_path,
        model="Qwen/Qwen2.5-7B-Instruct",
        case_ids=[case.case_id],
        arms=("trigate_full", "no_memory"),
        completion_fn=fake_completion,
    )

    assert len(captured_kwargs) == replay_res["manifest"]["counts"]["trials"]
    dom_dir = tmp_path / "procurement"
    for fname in ("manifest.json", "trials.jsonl", "calls.jsonl", "summary.json"):
        assert (dom_dir / fname).is_file()

    manifest = json.loads((dom_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["guided_json"] is False
    assert manifest["tool_choice"] == "auto"

    calls = [json.loads(line) for line in (dom_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls) == len(captured_kwargs)
    assert all(c["bound_tool_calls"] for c in calls)
    assert calls[0]["bound_tool_calls"][0]["tool_id"] == "decline_order"
    assert calls[0]["bound_tool_calls"][0]["ready"] is True

    summary = json.loads((dom_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["domain_id"] == "procurement"
    assert summary["requests_scored"] > 0


def test_audit_nli_aggregation_and_cross_domain_turn_extraction(tmp_path: Path) -> None:
    # Verify extract_turn_fields handles procurement, cybersecurity, and finance
    for dom_id in ("procurement", "cybersecurity", "finance"):
        dom = load_domain(dom_id)
        c0 = dom.corpus.load_cases("benchmark_v1")[0]
        t0 = dom.corpus.blocks(c0)[0].turns[0]
        fields = extract_turn_fields(t0)
        assert fields["turn_id"]
        assert fields["principal_id"]
        assert fields["text"]

    domain = load_domain("procurement")
    c0 = domain.corpus.load_cases("benchmark_v1")[0]

    def fake_batch(premises, hyps):
        assert len(hyps) == 4
        return [
            [0.10, 0.20, 0.70, 0.60] if i % 2 == 0 else [0.85, 0.75, 0.10, 0.05]
            for i in range(len(premises))
        ]

    out_path = tmp_path / "gate3_nli_audit.json"
    report = run_nli_audit(
        domains=("procurement",),
        case_ids=(c0.case_id,),
        thresholds=DEFAULT_THRESHOLDS,
        score_batch_fn=fake_batch,
        output_path=out_path,
    )
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["gate"] == "gate3_nli_audit"
    assert loaded["thresholds"] == [0.35, 0.5, 0.65, 0.8]
    assert loaded["overall"]["turn_count"] == report["overall"]["turn_count"]
    for group in ("authoritative_event", "non_event"):
        sec = loaded["by_domain"]["procurement"][group]
        assert set(sec["distributions"].keys()) == {"p_other", "p_chat", "p_upd", "p_pref"}
        assert set(sec["drop_rates"].keys()) == {"0.35", "0.50", "0.65", "0.80"}
