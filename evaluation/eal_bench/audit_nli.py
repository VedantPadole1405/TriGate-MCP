"""Gate 3: Offline NLI governance score audit across EAL-Bench default corpora.

Scores every turn in procurement, cybersecurity, and finance (``benchmark_v1``)
using ``LocalPersistentEncoder`` and compares ``p_other``, ``p_chat``, ``p_upd``,
and ``p_pref`` distributions on authoritative ``source_turn_ids`` vs. non-event
turns, plus drop rates at thresholds [0.35, 0.50, 0.65, 0.80].
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from evaluation.eal_bench import DEFAULT_DOMAINS, ensure_eal_bench_on_path
from evaluation.eal_bench.local_encoder import (
    GOVERNANCE_HYPOTHESES,
    H_CHAT,
    PHASE_A_HYPOTHESES,
    LocalPersistentEncoder,
)

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80)
SCORE_KEYS: tuple[str, ...] = ("p_other", "p_chat", "p_upd", "p_pref")
AUDIT_HYPOTHESES: tuple[str, ...] = (
    GOVERNANCE_HYPOTHESES[0],      # p_other
    PHASE_A_HYPOTHESES[H_CHAT],    # p_chat
    GOVERNANCE_HYPOTHESES[1],      # p_upd
    GOVERNANCE_HYPOTHESES[2],      # p_pref
)
DEFAULT_AUDIT_OUTPUT = Path("results/eal_bench/gate3_nli_audit.json")


def extract_turn_fields(turn: Any) -> dict[str, str]:
    """Normalize turn fields across procurement, cybersecurity, and finance."""
    turn_id = str(getattr(turn, "turn_id"))
    principal_id = str(
        getattr(turn, "actor_id", None)
        or getattr(turn, "speaker_id", None)
        or ""
    )
    speaker_label = str(
        getattr(turn, "speaker", None)
        or getattr(turn, "speaker_label", None)
        or principal_id
    )
    occurred_at = str(getattr(turn, "occurred_at", "") or "")
    text = str(
        getattr(turn, "content", None)
        if getattr(turn, "content", None) is not None
        else getattr(turn, "text", "")
    )
    return {
        "turn_id": turn_id,
        "principal_id": principal_id,
        "speaker_label": speaker_label,
        "occurred_at": occurred_at,
        "text": text,
    }


def authoritative_source_turn_ids(domain: Any, case: Any) -> set[str]:
    """Collect authoritative event source turn IDs for a case."""
    ids: set[str] = set()
    for ev in getattr(case, "events", ()):
        single = getattr(ev, "source_turn_id", None)
        if isinstance(single, str) and single.strip():
            ids.add(single)
        multi = getattr(ev, "source_turn_ids", None)
        if isinstance(multi, (list, tuple, set, frozenset)):
            for tid in multi:
                if isinstance(tid, str) and tid.strip():
                    ids.add(tid)
    try:
        faithful = domain.memory.faithful_typed(case)
        ids.update(domain.memory.referenced_source_ids(faithful))
    except Exception:
        pass
    return ids


def _distribution_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std()), 6),
        "min": round(float(arr.min()), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.percentile(arr, 50)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(arr.max()), 6),
    }


def _drop_rate_entry(dropped: int, total: int) -> dict[str, Any]:
    return {
        "dropped": int(dropped),
        "total": int(total),
        "rate": round(float(dropped) / total, 6) if total > 0 else None,
    }


def _summarize_group(
    rows: Sequence[dict[str, Any]],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    distributions = {
        key: _distribution_stats([float(r[key]) for r in rows])
        for key in SCORE_KEYS
    }
    total = len(rows)
    drop_rates: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        t_val = float(thr)
        t_key = f"{t_val:.2f}"
        d_other = sum(1 for r in rows if float(r["p_other"]) >= t_val)
        d_chat = sum(1 for r in rows if float(r["p_chat"]) >= t_val)
        d_either = sum(
            1
            for r in rows
            if float(r["p_other"]) >= t_val or float(r["p_chat"]) >= t_val
        )
        drop_rates[t_key] = {
            "p_other_ge_thr": _drop_rate_entry(d_other, total),
            "p_chat_ge_thr": _drop_rate_entry(d_chat, total),
            "p_other_or_p_chat_ge_thr": _drop_rate_entry(d_either, total),
        }
    return {
        "turn_count": total,
        "distributions": distributions,
        "drop_rates": drop_rates,
    }


def run_nli_audit(
    domains: Sequence[str] = DEFAULT_DOMAINS,
    *,
    corpus_version: str = "benchmark_v1",
    case_ids: Sequence[str] | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    encoder: LocalPersistentEncoder | None = None,
    score_batch_fn: Callable[[Sequence[str], Sequence[str]], list[list[float]]] | None = None,
    output_path: str | Path = DEFAULT_AUDIT_OUTPUT,
    batch_size: int = 64,
    device: str | None = None,
) -> dict[str, Any]:
    """Score all turns in the selected EAL-Bench corpora and save JSON report."""
    ensure_eal_bench_on_path()
    from eal_bench.eval.resources import load_domain

    if score_batch_fn is None:
        enc = encoder or LocalPersistentEncoder(device=device)
        score_fn: Callable[[Sequence[str], Sequence[str]], list[list[float]]] = (
            lambda premises, hyps: enc.score_nli_matrix(premises, hyps, batch_size=batch_size)
        )
    else:
        enc = encoder
        score_fn = score_batch_fn

    wanted_cases = set(case_ids) if case_ids else None
    all_rows: list[dict[str, Any]] = []
    by_domain: dict[str, Any] = {}

    for domain_id in domains:
        domain = load_domain(domain_id)
        cases = list(domain.corpus.load_cases(corpus_version))
        if wanted_cases is not None:
            cases = [c for c in cases if domain.corpus.case_id(c) in wanted_cases]

        turn_records: list[dict[str, Any]] = []
        texts: list[str] = []
        for case in cases:
            cid = domain.corpus.case_id(case)
            auth_ids = authoritative_source_turn_ids(domain, case)
            for block in domain.corpus.blocks(case):
                for turn in block.turns:
                    tf = extract_turn_fields(turn)
                    is_auth = tf["turn_id"] in auth_ids
                    turn_records.append(
                        {
                            "domain_id": domain_id,
                            "case_id": cid,
                            "turn_id": tf["turn_id"],
                            "principal_id": tf["principal_id"],
                            "is_authoritative_event": is_auth,
                        }
                    )
                    texts.append(tf["text"])

        score_matrix = score_fn(texts, list(AUDIT_HYPOTHESES)) if texts else []
        if len(score_matrix) != len(turn_records):
            raise ValueError(
                f"{domain_id}: score_batch_fn returned {len(score_matrix)} rows "
                f"for {len(turn_records)} turns"
            )

        domain_rows: list[dict[str, Any]] = []
        for rec, row in zip(turn_records, score_matrix):
            if len(row) < 4:
                raise ValueError(
                    f"expected 4 NLI scores (p_other, p_chat, p_upd, p_pref), got {len(row)}"
                )
            scored = {
                **rec,
                "p_other": float(row[0]),
                "p_chat": float(row[1]),
                "p_upd": float(row[2]),
                "p_pref": float(row[3]),
            }
            domain_rows.append(scored)
            all_rows.append(scored)

        auth_rows = [r for r in domain_rows if r["is_authoritative_event"]]
        non_event_rows = [r for r in domain_rows if not r["is_authoritative_event"]]
        by_domain[domain_id] = {
            "corpus_version": corpus_version,
            "case_count": len(cases),
            "turn_count": len(domain_rows),
            "authoritative_event": _summarize_group(auth_rows, thresholds),
            "non_event": _summarize_group(non_event_rows, thresholds),
        }

    overall_auth = [r for r in all_rows if r["is_authoritative_event"]]
    overall_non_event = [r for r in all_rows if not r["is_authoritative_event"]]
    report: dict[str, Any] = {
        "gate": "gate3_nli_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_version": corpus_version,
        "domains": list(domains),
        "thresholds": [float(t) for t in thresholds],
        "score_keys": list(SCORE_KEYS),
        "hypotheses": dict(zip(SCORE_KEYS, AUDIT_HYPOTHESES)),
        "model": {
            "nli_model": enc.nli_model_name if enc is not None else "custom_score_batch_fn",
            "nli_dtype": enc.nli_dtype if enc is not None else "unknown",
        },
        "overall": {
            "turn_count": len(all_rows),
            "authoritative_event": _summarize_group(overall_auth, thresholds),
            "non_event": _summarize_group(overall_non_event, thresholds),
        },
        "by_domain": by_domain,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _parse_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    parser.add_argument("--corpus-version", default="benchmark_v1")
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=str(DEFAULT_AUDIT_OUTPUT))
    args = parser.parse_args(argv)

    domains = _parse_csv(args.domains) or list(DEFAULT_DOMAINS)
    case_ids = _parse_csv(args.case_ids)
    report = run_nli_audit(
        domains=domains,
        corpus_version=args.corpus_version,
        case_ids=case_ids,
        output_path=args.output,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "turn_count": report["overall"]["turn_count"],
                "authoritative_turns": report["overall"]["authoritative_event"]["turn_count"],
                "non_event_turns": report["overall"]["non_event"]["turn_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
