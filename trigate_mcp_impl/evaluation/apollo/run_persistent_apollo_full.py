import os
import json
import time
from pathlib import Path
from statistics import mean
from datetime import datetime

import modal
import numpy as np
from openai import OpenAI

from evaluation.apollo import run_apollo as runner
from trigate_persistent.encoder import PersistentSurfaceEncoder
from trigate_persistent.sidecar import TriGatePersistentSidecar
from trigate_persistent.store import TwoFrameMemoryStore

import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--domain",
    required=True,
    choices=["commute", "travel", "entertainment", "food"]
)
parser.add_argument("--case-indices", nargs="+", type=int, required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

DOMAIN = args.domain
CASES = args.case_indices
MODEL = os.getenv("QWEN_MODEL", "qwen2.5:7b")

ROOT = Path(os.environ["APOLLO_ROOT"])
DATASET = ROOT / "bench/task_data/task_tool8_turn4.json"

data = json.loads(DATASET.read_text(encoding="utf-8"))
assert len(CASES) == len(set(CASES))
assert all(0 <= i < len(data[DOMAIN]) for i in CASES)

DOMAIN_CONFIG = {
    "commute": (
        "Commuting, transportation, routes, schedules and travel preferences",
        ["commute", "transportation", "route", "transit"]
    ),
    "travel": (
        "Travel planning, flights, hotels, transportation, reservations, travel preferences and payments",
        ["flight", "hotel", "booking", "trip"]
    ),
    "entertainment": (
        "Entertainment, events, activities, reservations and user preferences",
        ["entertainment", "event", "activity", "reservation"]
    ),
    "food": (
        "Food, restaurants, dining, ordering and dietary preferences",
        ["food", "restaurant", "meal", "dining"]
    )
}

OUT = Path(args.output)
OUT.mkdir(parents=True, exist_ok=False)

service = modal.Cls.from_name(
    "trigate-persistent-gpu",
    "PersistentEncoderService"
)()

client = OpenAI(
    base_url=os.environ["QWEN_BASE_URL"],
    api_key=os.environ.get("QWEN_API_KEY", "ollama"),
    timeout=300,
    max_retries=2
)

runner.llm.local_client = client
runner.llm.api_client = client

if MODEL.startswith("gpt-6"):
    from evaluation.apollo import run_apollo_gpt62 as gpt62_adapter

    gpt62_adapter.client = client
    runner.tc.completion_func = gpt62_adapter.completion_func

    print("GPT-6.2 Responses API adapter enabled", flush=True)

encoder = PersistentSurfaceEncoder(
    fused_rpc_fn=service.analyze_turn_fused.remote
)


def embed(texts):
    result = service.embed_batch.remote(texts)

    return np.frombuffer(
        result["embeddings_fp16"],
        dtype=np.float16
    ).reshape(
        result["count"],
        result["dim"]
    ).astype(np.float32)


class PersistentAgent(runner.tc.ToolCallingAgent):

    def _message_template(
        self, history, query_date, query, user_info
    ):
        start = time.perf_counter()

        self.case_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        store = TwoFrameMemoryStore(
            self.case_dir / "memory.sqlite"
        )

        try:
            tools = [
                t.get("function", t)
                for t in self.tools_info
            ]

            task_description, task_aliases = DOMAIN_CONFIG[DOMAIN]

            texts = [task_description] + [
                t["name"] + " " +
                str(t.get("description", ""))
                for t in tools
            ]

            vectors = embed(texts)

            store.register_task(
                DOMAIN,
                description=task_description,
                aliases=task_aliases,
                centroid=vectors[0].tolist()
            )

            for i, tool in enumerate(tools):
                store.register_tool(
                    {
                        "name": tool["name"],
                        "description": tool.get(
                            "description", ""
                        ),
                        "inputSchema": tool.get(
                            "parameters",
                            {"type": "object"}
                        )
                    },
                    linked_task_id=DOMAIN,
                    embedding=vectors[i + 1]
                )

            sidecar = TriGatePersistentSidecar(
                store=store,
                encoder=encoder
            )

            messages = list(
                runner.user_turns(history)
            )

            admitted = 0
            write_start = time.perf_counter()

            for i, message in enumerate(messages):
                result = sidecar.on_user_message(
                    message,
                    role="user",
                    session_id="apollo",
                    store_episode=True,
                    now=float(i + 1)
                )

                if not result.analysis.used_modal_rpc:
                    raise RuntimeError(
                        "Unexpected offline encoder fallback"
                    )

                admitted += int(
                    result.episode_admitted
                )

                sidecar.on_turn_complete(
                    now=float(i + 1)
                )

                if (i + 1) % 10 == 0:
                    print(
                        f"  Memory ingestion: "
                        f"{i+1}/{len(messages)}",
                        flush=True
                    )

            write_ms = (
                time.perf_counter() - write_start
            ) * 1000

            retrieval_start = time.perf_counter()

            result = sidecar.on_user_message(
                query,
                role="user",
                session_id="apollo",
                store_episode=False,
                retrieve_top_k=10,
                now=float(len(messages) + 1)
            )

            if not result.analysis.used_modal_rpc:
                raise RuntimeError(
                    "Unexpected offline query fallback"
                )

            memory = (
                result.late_context_block
                + "\n\n[Memory Usage Instructions]\n"
                + "Use relevant historical user preferences "
                  "to resolve missing tool arguments.\n"
                + "The current request overrides historical "
                  "task-specific details.\n"
                + "When the user requests a purchase or booking, "
                  "complete all necessary tool calls.\n"
                + "Do not ask for information already available "
                  "in memory or tool results.\n"
                + "Do not invent missing preferences.\n"
                + "Only output [Finish] after the requested "
                  "task has been completed."
            )

            retrieval_ms = (
                time.perf_counter() - retrieval_start
            ) * 1000

            self.memory_metrics = {
                "user_turns": len(messages),
                "admitted_episodes": admitted,
                "stored_episodes": len(store.episodes),
                "retrieved_episodes": len(
                    result.retrieved_episodes
                ),
                "memory_context_bytes": len(
                    memory.encode("utf-8")
                ),
                "full_history_bytes": len(
                    history.encode("utf-8")
                ),
                "write_ms": write_ms,
                "retrieval_ms": retrieval_ms,
                "memory_total_ms": (
                    time.perf_counter() - start
                ) * 1000,
                "top_bge_sim": result.top_bge_sim,
                "low_confidence": result.low_confidence
            }

            (self.case_dir / "memory_context.txt").write_text(
                memory,
                encoding="utf-8"
            )

            print(
                "  Memory metrics:",
                self.memory_metrics,
                flush=True
            )

            return super()._message_template(
                memory,
                query_date,
                query,
                user_info
            )

        finally:
            store.close()


def main():

    rows = []

    print("PersistentMem V2 APOLLO full benchmark")
    print("Model:", MODEL)
    print("Cases:", CASES)
    print("Output:", OUT.resolve())

    for position, idx in enumerate(CASES, 1):

        print(
            f"\n[{position}/{len(CASES)}] Case {idx}",
            flush=True
        )

        started = time.perf_counter()

        env = runner.get_env(
            str(DATASET),
            DOMAIN,
            task_index=idx
        )

        agent = PersistentAgent(
            tools_info=env.tools_info,
            wiki=env.wiki,
            model=MODEL,
            temperature=0
        )

        agent.case_dir = OUT / f"case_{idx:04d}"

        result = agent.solve(
            env=env,
            task_index=idx,
            max_num_steps=10
        )

        official = result.reward.model_dump()
        action = env.calculate_reward().model_dump()

        row = {
            "case_index": idx,
            "arm": "persistent-v2",
            "domain": DOMAIN,
            "model": MODEL,
            "official_reward": official,
            "action_reward": action,
            "elapsed_ms": (
                time.perf_counter() - started
            ) * 1000,
            **agent.memory_metrics
        }

        rows.append(row)

        with (OUT / "queries.jsonl").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(row, default=str) + "\n"
            )

        (OUT / f"trace_{idx:04d}.json").write_text(
            json.dumps(
                result.model_dump(),
                indent=2,
                default=str
            ),
            encoding="utf-8"
        )

        print(
            "Official reward:",
            official,
            flush=True
        )

        print(
            "Action reward:",
            action,
            flush=True
        )

    summary = {
        "completed": len(rows),
        "model": MODEL,
        "cases": CASES,
        "mean_memory_bytes": mean(
            r["memory_context_bytes"] for r in rows
        ),
        "mean_full_history_bytes": mean(
            r["full_history_bytes"] for r in rows
        ),
        "mean_elapsed_ms": mean(
            r["elapsed_ms"] for r in rows
        )
    }

    for field in ("official_reward", "action_reward"):
        for metric in ("accuracy", "f1"):
            values = [
                r[field][metric]
                for r in rows
                if metric in r[field]
            ]

            if values:
                summary[f"{field}_{metric}"] = mean(values)

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


