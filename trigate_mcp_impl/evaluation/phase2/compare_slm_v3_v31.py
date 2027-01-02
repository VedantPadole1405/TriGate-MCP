"""Offline paired v3 vs v3.1 comparison. No model/API calls."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean


def load(path):
    m = json.loads((path/"manifest.json").read_text(encoding="utf-8-sig"))
    if m.get("status") != "complete":
        raise ValueError(f"Run not complete: {path}")
    case_rows = [json.loads(s) for s in (path/"cases.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    done = {r["run_case_id"] for r in case_rows if r["status"] == "complete"}
    rows = {}
    with (path/"queries.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            if r["run_case_id"] not in done: continue
            key = tuple(r[k] for k in ("dataset","case_id","repeat","event_index"))
            if key in rows: raise ValueError(f"Duplicate key: {key}")
            rows[key] = r
    return rows


def bootstrap_delta(pairs, field):
    groups = defaultdict(list)
    for key, a, b in pairs:
        x,y = a.get(field),b.get(field)
        if isinstance(x, (int,float)) and isinstance(y, (int,float)):
            groups[key[:3]].append(y-x)
    if not groups: return None
    stats = [(sum(v),len(v)) for v in groups.values()]
    point = sum(s for s,n in stats)/sum(n for s,n in stats)
    rng = random.Random(42)
    draws = []
    for _ in range(2000):
        chosen = rng.choices(stats,k=len(stats))
        draws.append(sum(s for s,n in chosen)/sum(n for s,n in chosen))
    draws.sort()
    return point, draws[int(.025*len(draws))],draws[int(.975*len(draws))-1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,required=True)
    p.add_argument("--new",type=Path,required=True)
    args=p.parse_args()
    old,new=load(args.old),load(args.new)
    if set(old)!=set(new) or not old:
        raise ValueError(f"Different query cohorts: old={len(old)}, new={len(new)}, shared={len(set(old)&set(new))}")
    pairs=[]
    for key,a in old.items():
        b=new[key]
        for field in ("expected_tool","expected_action","gold_arguments","shortlist"):
            if a.get(field)!=b.get(field): raise ValueError(f"Different {field}: {key}")
        pairs.append((key,a,b))
    print(f"Paired queries: {len(pairs)}; identical gold labels and routed shortlist per query")
    print(f"{'Metric':31} {'v3':>10} {'v3.1':>10} {'delta':>10} {'paired 95% interval':>25}")
    for field in ("task_success","tool_selection_correct","parameter_exact_match","parameter_f1",
                  "memory_context_bytes","serialized_records_bytes","reader_input_tokens",
                  "retrieval_ms","write_completion_ms_since_query","internal_model_calls"):
        values=[(a[field],b[field]) for _,a,b in pairs
                if isinstance(a.get(field),(int,float)) and isinstance(b.get(field),(int,float))]
        if not values: continue
        x,y=mean(v[0] for v in values),mean(v[1] for v in values)
        point,lo,hi=bootstrap_delta(pairs,field)
        scale=100 if field in ("task_success","tool_selection_correct","parameter_exact_match","parameter_f1") else 1
        print(f"{field:31} {x*scale:10.2f} {y*scale:10.2f} {point*scale:10.2f} [{lo*scale:9.2f}, {hi*scale:9.2f}]")
    print("Accuracy metrics shown in percent; their delta and intervals are percentage points.")
    print("Intervals are paired case-cluster bootstrap estimates; not a substitute for a held-out confirmation.")

if __name__=="__main__":
    main()
