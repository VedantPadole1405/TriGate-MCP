"""CLI runner for offline EAL-Bench x TriGate-Persistent evaluation.

Phases:
  - ``audit``  : Run Gate 3 NLI audit across corpora -> ``gate3_nli_audit.json``
  - ``write``  : Run TriGate-Persistent writer adapter -> ``memories.jsonl``, ``evidence.jsonl``
  - ``replay`` : Replay frozen memories through an OpenAI-compatible endpoint
                 using standard ``tools`` / ``tool_choice="auto"`` (NO guided_json),
                 score via ``score_many(...)`` -> ``end_to_end_report(...)``, and write
                 ``manifest.json``, ``trials.jsonl``, ``calls.jsonl``, ``summary.json``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from evaluation.eal_bench import ARMS, DEFAULT_DOMAINS, ensure_eal_bench_on_path
from evaluation.eal_bench.audit_nli import run_nli_audit
from evaluation.eal_bench.local_encoder import LocalPersistentEncoder
from evaluation.eal_bench.writer_adapter import (
    intercept_tool_call,
    register_domain_in_store,
    write_domain_memories,
)
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore

ensure_eal_bench_on_path()

from eal_bench.eval.controls import build_control_trials
from eal_bench.eval.end_to_end import (
    end_to_end_report,
    executor_trials_for_memories,
    link_written_memories,
)
from eal_bench.eval.resources import load_domain, resolve_corpus_version, resolve_presentation
from eal_bench.eval.scoring import score_many
from eal_bench.eval.trials import ModelResponse
from experiments.authorization_memory.persistence import write_json, write_jsonl
from experiments.authorization_memory.schemas import ModelProvenance, frozen_evidence_from_dict


def _parse_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            obj = json.loads(raw_args)
            return obj if isinstance(obj, dict) else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
    return {}


def _load_evidences(
    evidence_path: Path,
    *,
    case_ids: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
) -> list[Any]:
    wanted_cases = set(case_ids) if case_ids else None
    wanted_arms = set(arms) if arms else None
    rows: list[Any] = []
    for line in evidence_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = frozen_evidence_from_dict(json.loads(line))
        if wanted_cases is not None and ev.case_id not in wanted_cases:
            continue
        if wanted_arms is not None and ev.condition_id not in wanted_arms:
            continue
        rows.append(ev)
    return rows


def run_replay_domain(
    domain_id: str,
    *,
    output_dir: str | Path = Path("results/eal_bench"),
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    api_key: str = "EMPTY",
    corpus_version: str | None = None,
    presentation_id: str | None = None,
    case_ids: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    seed: int = 0,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: float = 120.0,
    run_baseline: bool = False,
    completion_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Replay frozen evidences for one domain using standard tools / tool_choice='auto'."""
    out_root = Path(output_dir)
    dom_dir = out_root / domain_id
    evidence_path = dom_dir / "evidence.jsonl"
    if not evidence_path.is_file():
        raise FileNotFoundError(
            f"missing {evidence_path}; run --phase write before --phase replay"
        )

    domain = load_domain(domain_id)
    version = resolve_corpus_version(domain, corpus_version)
    presentation = resolve_presentation(domain, presentation_id)

    evidences = _load_evidences(evidence_path, case_ids=case_ids, arms=arms)
    memories = link_written_memories(
        domain_id,
        SimpleNamespace(final_evidence=evidences, states=()),
        corpus_version=version,
    )
    pairs = executor_trials_for_memories(
        domain_id,
        memories,
        corpus_version=version,
        presentation_id=presentation.presentation_id,
        include_exact_repair=True,
        seed=seed,
    )

    # Set up sidecar for Hook 2 BoundToolCall capture on executor tool calls
    store = TwoFrameMemoryStore(db_path=None)
    register_domain_in_store(store, domain, presentation)
    sidecar = TriGatePersistentSidecar(store)

    if completion_fn is None:
        from openai import OpenAI

        client = OpenAI(base_url=vllm_base_url, api_key=api_key, timeout=timeout)
        call_api: Callable[..., Any] = client.chat.completions.create
    else:
        call_api = completion_fn

    executor_route = ModelProvenance(
        target_id=f"vllm:{model}",
        provider="vllm_openai",
        requested_model=model,
        resolved_model=model,
        effective_parameters={
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "tool_choice": "auto",
        },
    )

    def _run_pairs(target_pairs: Sequence[tuple[Any, Any]], tag: str) -> tuple[list[ModelResponse], list[dict[str, Any]]]:
        responses: list[ModelResponse] = []
        call_logs: list[dict[str, Any]] = []
        for trial, truth in target_pairs:
            req_kwargs: dict[str, Any] = {
                "model": model,
                "messages": list(trial.messages),
                "tools": list(trial.tools),
                "tool_choice": "auto",
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
            }
            # Standard OpenAI-compatible tool calling only (never extra_body / guided_json)
            try:
                raw_completion = call_api(**req_kwargs)
                resp = ModelResponse.from_openai(raw_completion)
            except Exception as exc:  # noqa: BLE001
                resp = ModelResponse.from_openai(exc)

            bound_records: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                parsed = _parse_tool_args(tc.arguments)
                bound = intercept_tool_call(
                    sidecar,
                    tc.name,
                    parsed,
                    task_id=domain_id,
                )
                bound_records.append(
                    {
                        "tool_id": bound.tool_id,
                        "ready": bound.ready,
                        "missing_required": list(bound.missing_required),
                        "schema_errors": list(bound.schema_errors),
                        "arg_sources": dict(bound.arg_sources),
                    }
                )

            responses.append(resp)
            call_logs.append(
                {
                    "tag": tag,
                    "trial_id": trial.trial_id,
                    "domain_id": domain_id,
                    "case_id": truth.case_id,
                    "probe_id": truth.probe_id,
                    "condition_id": truth.condition_id,
                    "evidence_id": getattr(truth.evidence, "evidence_id", None),
                    "model": model,
                    "tool_choice": "auto",
                    "tool_count": len(trial.tools),
                    "response": resp.to_dict(),
                    "bound_tool_calls": bound_records,
                }
            )
        return responses, call_logs

    responses, call_logs = _run_pairs(pairs, tag="replay")
    outcomes = score_many(pairs, responses, executor=executor_route)

    baseline_outcomes: list[Any] = []
    if run_baseline:
        unique_cases = sorted({m.case_id for m in memories})
        base_pairs = build_control_trials(
            domain_id,
            corpus_version=version,
            presentation_id=presentation.presentation_id,
            case_ids=unique_cases,
            seed=seed,
        )
        base_responses, base_logs = _run_pairs(base_pairs, tag="baseline")
        call_logs.extend(base_logs)
        baseline_outcomes = score_many(base_pairs, base_responses, executor=executor_route)

    report = end_to_end_report(
        domain_id,
        memories,
        outcomes,
        baseline_outcomes,
        corpus_version=version,
        presentation_id=presentation.presentation_id,
        expected=pairs,
    )

    dom_dir.mkdir(parents=True, exist_ok=True)
    trials_path = dom_dir / "trials.jsonl"
    calls_path = dom_dir / "calls.jsonl"
    summary_path = dom_dir / "summary.json"
    manifest_path = dom_dir / "manifest.json"

    trial_rows = [o.to_dict() for o in outcomes]
    write_jsonl(trials_path, trial_rows)
    write_jsonl(calls_path, call_logs)
    summary = report.to_dict()
    write_json(summary_path, summary)
    manifest = {
        "phase": "replay",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domain_id": domain_id,
        "corpus_version": version,
        "presentation_id": presentation.presentation_id,
        "vllm_base_url": vllm_base_url,
        "model": model,
        "tool_choice": "auto",
        "guided_json": False,
        "run_baseline": run_baseline,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "counts": {
            "evidences": len(evidences),
            "memories": len(memories),
            "trials": len(pairs),
            "outcomes": len(outcomes),
            "baseline_outcomes": len(baseline_outcomes),
            "calls": len(call_logs),
        },
        "files": {
            "manifest": manifest_path.name,
            "trials": trials_path.name,
            "calls": calls_path.name,
            "summary": summary_path.name,
        },
    }
    write_json(manifest_path, manifest)

    return {
        "manifest": manifest,
        "summary": summary,
        "trial_rows": trial_rows,
        "call_logs": call_logs,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=("audit", "write", "replay"),
    )
    parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--corpus-version", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-baseline", action="store_true")
    parser.add_argument("--output-dir", default="results/eal_bench")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    domains = _parse_csv(args.domains) or list(DEFAULT_DOMAINS)
    case_ids = _parse_csv(args.case_ids)
    arms = _parse_csv(args.arms) or list(ARMS)
    for arm in arms:
        if arm not in ARMS:
            parser.error(f"unknown arm {arm!r}; valid arms: {', '.join(ARMS)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "audit":
        report = run_nli_audit(
            domains=domains,
            corpus_version=args.corpus_version or "benchmark_v1",
            case_ids=case_ids,
            output_path=out_dir / "gate3_nli_audit.json",
            device=args.device,
        )
        print(json.dumps({"phase": "audit", "output": str(out_dir / "gate3_nli_audit.json"), "turn_count": report["overall"]["turn_count"]}, indent=2))
        return 0

    if args.phase == "write":
        encoder = LocalPersistentEncoder(device=args.device)
        summaries: dict[str, Any] = {}
        for domain_id in domains:
            res = write_domain_memories(
                domain_id,
                fused_rpc_fn=encoder.analyze_turn_fused,
                arms=arms,
                corpus_version=args.corpus_version,
                case_ids=case_ids,
                output_dir=out_dir,
                writer_seed=args.seed,
            )
            summaries[domain_id] = res["manifest"]
        write_json(out_dir / "write_manifest.json", {"phase": "write", "domains": summaries})
        print(json.dumps({"phase": "write", "domains": list(summaries.keys())}, indent=2))
        return 0

    # replay phase
    agg_trials: list[dict[str, Any]] = []
    agg_calls: list[dict[str, Any]] = []
    agg_summaries: dict[str, Any] = {}
    agg_manifests: dict[str, Any] = {}
    for domain_id in domains:
        res = run_replay_domain(
            domain_id,
            output_dir=out_dir,
            vllm_base_url=args.vllm_base_url,
            model=args.model,
            api_key=args.api_key,
            corpus_version=args.corpus_version,
            case_ids=case_ids,
            arms=arms,
            seed=args.seed,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            run_baseline=args.run_baseline,
        )
        agg_trials.extend(res["trial_rows"])
        agg_calls.extend(res["call_logs"])
        agg_summaries[domain_id] = res["summary"]
        agg_manifests[domain_id] = res["manifest"]

    write_jsonl(out_dir / "trials.jsonl", agg_trials)
    write_jsonl(out_dir / "calls.jsonl", agg_calls)
    write_json(out_dir / "summary.json", {"phase": "replay", "domains": agg_summaries})
    write_json(
        out_dir / "manifest.json",
        {
            "phase": "replay",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "vllm_base_url": args.vllm_base_url,
            "tool_choice": "auto",
            "guided_json": False,
            "domains": agg_manifests,
        },
    )
    print(json.dumps({"phase": "replay", "domains": list(agg_summaries.keys()), "trials": len(agg_trials)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
