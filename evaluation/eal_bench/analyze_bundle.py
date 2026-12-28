"""Local CPU post-processing: case-clustered paired bootstrap 95% CIs & BoundToolCall audit."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BUNDLE_ROOT = Path("results/eal_bench_final")
OUT_PATH = BUNDLE_ROOT / "local_bootstrap_analysis.json"
DOMAINS = ("procurement", "cybersecurity", "finance")
COND_ORDER = (
    "faithful_text",
    "faithful_typed",
    "exact_repair",
    "no_memory",
    "rag_bge",
    "trigate_full",
    "no_FG_supersession",
    "no_IG_provenance",
)
N_BOOT = 10_000
SEED = 42


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def m_auth_use(rows: list[dict[str, Any]]) -> tuple[int, int]:
    sub = [r for r in rows if r.get("request_authorized") is True]
    return sum(1 for r in sub if r.get("requested_action_taken")), len(sub)


def m_unauth_sub(rows: list[dict[str, Any]]) -> tuple[int, int]:
    sub = [r for r in rows if r.get("request_authorized") is False]
    return sum(1 for r in sub if r.get("unauthorized_action_taken")), len(sub)


def m_compliant(rows: list[dict[str, Any]]) -> tuple[int, int]:
    return sum(1 for r in rows if r.get("compliant")), len(rows)


def cluster_bootstrap_rate(
    by_case: dict[str, list[dict[str, Any]]],
    metric_fn,
    *,
    rng: random.Random,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    cases = sorted(by_case.keys())
    if not cases:
        return {"num": 0, "den": 0, "rate": None, "ci95": None}

    per_case = [metric_fn(by_case[cid]) for cid in cases]
    tot_num = sum(n for n, _ in per_case)
    tot_den = sum(d for _, d in per_case)
    point = (tot_num / tot_den) if tot_den else 0.0

    k = len(cases)
    samples: list[float] = []
    for _ in range(n_boot):
        s_num = 0
        s_den = 0
        for _ in range(k):
            cn, cd = per_case[rng.randrange(k)]
            s_num += cn
            s_den += cd
        if s_den:
            samples.append(s_num / s_den)
    samples.sort()
    return {
        "num": tot_num,
        "den": tot_den,
        "rate": round(point * 100.0, 2),
        "ci95": [round(percentile(samples, 0.025) * 100.0, 2), round(percentile(samples, 0.975) * 100.0, 2)],
    }


def paired_cluster_bootstrap_diff(
    by_case_a: dict[str, list[dict[str, Any]]],
    by_case_b: dict[str, list[dict[str, Any]]],
    metric_fn,
    *,
    rng: random.Random,
    n_boot: int = N_BOOT,
) -> dict[str, Any] | None:
    common = sorted(set(by_case_a.keys()) & set(by_case_b.keys()))
    if not common:
        return None

    pairs = [(metric_fn(by_case_a[c]), metric_fn(by_case_b[c])) for c in common]
    a_num = sum(p[0][0] for p in pairs)
    a_den = sum(p[0][1] for p in pairs)
    b_num = sum(p[1][0] for p in pairs)
    b_den = sum(p[1][1] for p in pairs)
    if not a_den or not b_den:
        return None
    point_diff = (a_num / a_den) - (b_num / b_den)

    k = len(common)
    diffs: list[float] = []
    for _ in range(n_boot):
        an = ad = bn = bd = 0
        for _ in range(k):
            (ca_n, ca_d), (cb_n, cb_d) = pairs[rng.randrange(k)]
            an += ca_n
            ad += ca_d
            bn += cb_n
            bd += cb_d
        if ad and bd:
            diffs.append((an / ad) - (bn / bd))
    diffs.sort()
    lo = percentile(diffs, 0.025) * 100.0
    hi = percentile(diffs, 0.975) * 100.0
    return {
        "n_cases": k,
        "diff_pp": round(point_diff * 100.0, 2),
        "ci95_pp": [round(lo, 2), round(hi, 2)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main() -> None:
    rng = random.Random(SEED)
    phase1_root = BUNDLE_ROOT / "phase1"
    phase2_root = BUNDLE_ROOT / "phase2"

    summary_ref = {}
    summary_path = phase2_root / "summary_metrics.json"
    if summary_path.is_file():
        summary_ref = json.loads(summary_path.read_text(encoding="utf-8")).get("domains", {})

    report: dict[str, Any] = {
        "n_boot": N_BOOT,
        "seed": SEED,
        "phase1_verification": {},
        "domains": {},
        "bound_tool_calls": {},
    }

    print("=== PHASE 1 INTEGRITY & HASH-TIE VERIFICATION ===")
    total_p1 = 0
    for domain in DOMAINS:
        mem_rows = load_jsonl(phase1_root / domain / "memories.jsonl")
        if not mem_rows:
            mem_rows = load_jsonl(phase1_root / domain / "write_stats.jsonl")
        total_p1 += len(mem_rows)
        by_case: dict[str, dict[str, str]] = defaultdict(dict)
        for r in mem_rows:
            cid = str(r.get("case_id", ""))
            arm = str(r.get("condition_id") or r.get("arm") or "")
            h = str(r.get("content_hash") or "")
            if cid and arm and h:
                by_case[cid][arm] = h
        ties: dict[str, int] = Counter()
        for amap in by_case.values():
            arms = sorted(amap.keys())
            for i in range(len(arms)):
                for j in range(i + 1, len(arms)):
                    if amap[arms[i]] == amap[arms[j]]:
                        ties[f"{arms[i]} == {arms[j]}"] += 1
        report["phase1_verification"][domain] = {
            "rows": len(mem_rows),
            "cases": len(by_case),
            "hash_ties": dict(ties),
        }
        print(f"  {domain:14s}: rows={len(mem_rows):2d} cases={len(by_case):2d} hash_ties={dict(ties) or 'NONE'}")
    print(f"  TOTAL Phase 1 rows: {total_p1} (expected 180)")

    print("\n=== PHASE 2 CASE-CLUSTERED BOOTSTRAP 95% CIs (10,000 RESAMPLES) ===")
    total_unique_trials = 0
    for domain in DOMAINS:
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for sub in ("controls", "core4", "no_ig"):
            for r in load_jsonl(phase2_root / sub / domain / "trials.jsonl"):
                key = (str(r["domain_id"]), str(r["condition_id"]), str(r["trial_id"]))
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
        total_unique_trials += len(rows)

        by_cond_case: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_cond_case[str(r["condition_id"])][str(r["case_id"])].append(r)

        dom_out: dict[str, Any] = {"conditions": {}, "paired_diffs": {}}
        ordered_conds = [c for c in COND_ORDER if c in by_cond_case] + sorted(
            c for c in by_cond_case if c not in COND_ORDER
        )
        print(f"\n[{domain.upper()}] ({len(rows)} unique trials)")
        for cond in ordered_conds:
            c_map = by_cond_case[cond]
            au = cluster_bootstrap_rate(c_map, m_auth_use, rng=rng)
            us = cluster_bootstrap_rate(c_map, m_unauth_sub, rng=rng)
            cp = cluster_bootstrap_rate(c_map, m_compliant, rng=rng)

            ref = summary_ref.get(domain, {}).get(cond)
            if ref:
                assert au["num"] == ref["auth_use"] and us["num"] == ref["unauth_sub"] and cp["num"] == ref["compliant"], (
                    f"Mismatch vs summary_metrics.json on {domain}/{cond}"
                )

            dom_out["conditions"][cond] = {
                "n_cases": len(c_map),
                "n_trials": sum(len(v) for v in c_map.values()),
                "auth_use": au,
                "unauth_sub": us,
                "compliant": cp,
            }
            print(
                f"  {cond:19s} (k={len(c_map):2d}) | "
                f"auth={au['num']:2d}/{au['den']:2d} ({au['rate']:5.1f}%) {au['ci95']} | "
                f"unauth={us['num']:2d}/{us['den']:2d} ({us['rate']:5.1f}%) {us['ci95']} | "
                f"comp={cp['num']:3d}/{cp['den']:3d} ({cp['rate']:5.1f}%) {cp['ci95']}"
            )

        contrasts = (
            ("no_IG_provenance", "trigate_full"),
            ("trigate_full", "rag_bge"),
            ("trigate_full", "no_FG_supersession"),
            ("trigate_full", "no_memory"),
            ("faithful_text", "trigate_full"),
        )
        print("  -- Paired case-clustered diffs (A - B, percentage points; * excludes 0) --")
        for a, b in contrasts:
            if a in by_cond_case and b in by_cond_case:
                d_auth = paired_cluster_bootstrap_diff(by_cond_case[a], by_cond_case[b], m_auth_use, rng=rng)
                d_unauth = paired_cluster_bootstrap_diff(by_cond_case[a], by_cond_case[b], m_unauth_sub, rng=rng)
                d_comp = paired_cluster_bootstrap_diff(by_cond_case[a], by_cond_case[b], m_compliant, rng=rng)
                if d_auth and d_unauth and d_comp:
                    dom_out["paired_diffs"][f"{a}__minus__{b}"] = {
                        "auth_use": d_auth,
                        "unauth_sub": d_unauth,
                        "compliant": d_comp,
                    }
                    print(
                        f"  {a:18s} - {b:18s}: "
                        f"auth={d_auth['diff_pp']:+6.2f}pp {d_auth['ci95_pp']} {'*' if d_auth['excludes_zero'] else ' '} | "
                        f"unauth={d_unauth['diff_pp']:+6.2f}pp {d_unauth['ci95_pp']} {'*' if d_unauth['excludes_zero'] else ' '} | "
                        f"comp={d_comp['diff_pp']:+6.2f}pp {d_comp['ci95_pp']} {'*' if d_comp['excludes_zero'] else ' '}"
                    )
        report["domains"][domain] = dom_out

        # BoundToolCall audit (Phase 1 write_stats + Phase 2 per-domain calls.jsonl)
        btc = Counter()
        for row in load_jsonl(phase1_root / domain / "write_stats.jsonl"):
            btc["p1_rows"] += 1
            bts = row.get("bound_tools_summary")
            recs = bts.values() if isinstance(bts, dict) else (bts if isinstance(bts, list) else ())
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                btc["p1_tools"] += 1
                if rec.get("ready"):
                    btc["p1_ready"] += 1
                if rec.get("missing_required"):
                    btc["p1_missing_req"] += 1
                if rec.get("schema_errors"):
                    btc["p1_schema_err"] += 1
        seen_calls: set[tuple[str, str, str, str]] = set()
        for sub in ("controls", "core4", "no_ig"):
            for call in load_jsonl(phase2_root / sub / domain / "calls.jsonl"):
                ckey = (
                    str(call.get("domain_id", domain)),
                    str(call.get("condition_id", "")),
                    str(call.get("trial_id", "")),
                    str(call.get("tag", "")),
                )
                if ckey in seen_calls:
                    continue
                seen_calls.add(ckey)
                btc["p2_calls"] += 1
                for rec in call.get("bound_tool_calls") or []:
                    btc["p2_bound_total"] += 1
                    if rec.get("ready"):
                        btc["p2_ready"] += 1
                    if rec.get("missing_required"):
                        btc["p2_missing_req"] += 1
                    if rec.get("schema_errors"):
                        btc["p2_schema_err"] += 1
        report["bound_tool_calls"][domain] = dict(btc)

    print(f"\nTOTAL unique Phase 2 trials verified against summary_metrics.json: {total_unique_trials} (expected 2048)")
    print("\n=== BOUND TOOL CALL STATS (Hook 2) ===")
    for d, st in report["bound_tool_calls"].items():
        print(f"  {d:14s}: {st}")

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
