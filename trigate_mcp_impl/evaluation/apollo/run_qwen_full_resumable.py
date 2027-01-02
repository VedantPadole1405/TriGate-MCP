import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

dataset = (
    Path(os.environ["APOLLO_ROOT"])
    / "bench/task_data/task_tool8_turn4.json"
)

data = json.loads(dataset.read_text(encoding="utf-8"))

root = Path(os.environ["QWEN_FULL_OUT"])
root.mkdir(parents=True, exist_ok=True)

model = os.environ["QWEN_MODEL"]
batch_size = 25

total = sum(len(cases) for cases in data.values())

arms = ["trigate-slm", "full-history"]

def completed_cases(arm, domain):
    completed = set()

    for p in (root / arm / domain).rglob("queries.jsonl"):
        for line in p.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():
                continue

            try:
                r = json.loads(line)

                if r["arm"] == arm and r["model"] == model:
                    completed.add(r["case_index"])

            except (ValueError, KeyError):
                continue

    return completed

def progress():
    count = sum(
        len(completed_cases(arm, domain))
        for arm in arms
        for domain in data
    )

    print(
        f"\nOVERALL PROGRESS: "
        f"{count}/{total * 2} "
        f"({100 * count / (total * 2):.2f}%)",
        flush=True
    )

print("Qwen model:", model, flush=True)
print("Dataset cases:", total, flush=True)
print("Total executions:", total * 2, flush=True)
print("Output:", root, flush=True)

progress()

for arm in arms:

    for domain, cases in data.items():

        completed = completed_cases(arm, domain)

        remaining = [
            i for i in range(len(cases))
            if i not in completed
        ]

        print(
            f"\n{arm} | {domain} | "
            f"Completed: {len(completed)}/{len(cases)} | "
            f"Remaining: {len(remaining)}",
            flush=True
        )

        for start in range(0, len(remaining), batch_size):

            batch = remaining[start:start + batch_size]

            stamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            output = (
                root / arm / domain /
                f"batch_{batch[0]:05d}_{batch[-1]:05d}_{stamp}"
            )

            output.parent.mkdir(
                parents=True, exist_ok=True
            )

            command = [
                sys.executable,
                "-u",
                "-m",
                "evaluation.apollo.run_apollo_qwen7b",
                "--arm", arm,
                "--domain", domain,
                "--model", model,
                "--case-indices",
                *map(str, batch),
                "--output", str(output)
            ]

            print(
                f"\nRunning {arm} | {domain} | "
                f"Cases {batch[0]}-{batch[-1]}",
                flush=True
            )

            result = subprocess.run(command)

            if result.returncode != 0:
                print(
                    "\nBatch failed or interrupted. "
                    "Completed cases are preserved. "
                    "Rerun this script to resume.",
                    flush=True
                )
                sys.exit(result.returncode)

            progress()

print("\nQWEN BENCHMARK COMPLETED")
print("Results:", root)
