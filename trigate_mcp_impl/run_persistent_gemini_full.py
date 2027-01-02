import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime

IMPL = Path(__file__).resolve().parent
PROJECT = IMPL.parent

os.environ["APOLLO_ROOT"] = str(PROJECT / "APOLLO")
os.environ["PYTHONPATH"] = os.pathsep.join([
    str(PROJECT / "TriGate-MCP"),
    os.environ.get("PYTHONPATH", "")
])
os.environ["QWEN_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
os.environ["QWEN_MODEL"] = "gemini-2.5-flash"
if not os.environ.get("QWEN_API_KEY"):
    raise RuntimeError("Google API key is missing.")

DATASET = (
    PROJECT / "APOLLO" / "bench" /
    "task_data" / "task_tool8_turn4.json"
)

ROOT = IMPL / "results" / "apollo_persistent_v2_gemini_flash_complete"
ROOT.mkdir(parents=True, exist_ok=True)

DOMAINS = ["commute", "travel", "entertainment", "food"]
BATCH_SIZE = 5
MAX_RETRIES = 3

data = json.loads(DATASET.read_text(encoding="utf-8"))

def completed_from(path, domain):
    done = set()

    if not path.exists():
        return done

    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            idx = int(row["case_index"])

            if (
                row.get("arm") == "persistent-v2"
                and row.get("domain") == domain
                and row.get("model") == "gemini-2.5-flash"
                and isinstance(row.get("official_reward"), dict)
                and isinstance(row.get("action_reward"), dict)
                and 0 <= idx < len(data[domain])
            ):
                trace = path.parent / f"trace_{idx:04d}.json"
                json.loads(trace.read_text(encoding="utf-8"))
                done.add(idx)

        except (ValueError, KeyError, OSError, TypeError):
            continue

    return done

def completed_cases(domain):
    done = set()

    for path in ROOT.glob(f"{domain}_batch_*/queries.jsonl"):
        done.update(completed_from(path, domain))

    return done

print("\nFULL PERSISTENT V2 GEMINI BENCHMARK", flush=True)

for domain in DOMAINS:
    print(f"{domain}: {len(data[domain])} cases", flush=True)

print("TOTAL:", sum(len(data[d]) for d in DOMAINS), flush=True)

for domain in DOMAINS:

    total = len(data[domain])
    done = completed_cases(domain)
    start = 0
    remaining = sorted(set(range(start, total)) - done)

    print(f"\nDOMAIN: {domain}", flush=True)
    print(f"Completed: {len(done)}/{total}", flush=True)
    print(f"Remaining: {len(remaining)}", flush=True)

    for offset in range(0, len(remaining), BATCH_SIZE):

        pending = remaining[offset:offset+BATCH_SIZE]

        for attempt in range(1, MAX_RETRIES + 1):

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out = ROOT / f"{domain}_batch_{pending[0]}_{stamp}"

            print(
                f"\nRunning {domain}: {pending} | Attempt {attempt}",
                flush=True
            )

            command = [
                sys.executable,
                "-u",
                "-m",
                "evaluation.apollo.run_persistent_apollo_full",
                "--domain", domain,
                "--output", str(out),
                "--case-indices",
                *map(str, pending)
            ]

            result = subprocess.run(command, cwd=IMPL)

            done.update(
                completed_from(out / "queries.jsonl", domain)
            )

            pending = [idx for idx in pending if idx not in done]

            print(
                f"Progress: {len(done)}/{total}",
                flush=True
            )

            if not pending:
                break

            if attempt < MAX_RETRIES:
                print("Retrying incomplete cases in 30 seconds...")
                time.sleep(30)

        if pending:
            raise RuntimeError(
                f"Cases still incomplete: {domain} {pending}. "
                "Restart this launcher to resume."
            )

        time.sleep(15)

    if not set(range(start, total)).issubset(completed_cases(domain)):
        raise RuntimeError(f"Incomplete domain: {domain}")

    print(f"{domain} COMPLETE", flush=True)

print("\nALL PERSISTENT V2 EXPERIMENTS COMPLETED", flush=True)
