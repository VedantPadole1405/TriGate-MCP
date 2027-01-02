import os
import sys
import re
import json
import time
import argparse
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

APOLLO = Path(os.environ["APOLLO_ROOT"])
sys.path.insert(0, str(APOLLO / "bench"))

from openai import OpenAI
from envs import get_env
import agents.llm as llm
import agents.tool_calling_agent as tc

from evaluation.phase2.phase3_v3_bridge import create_backend


def user_turns(history):
    pattern = re.compile(
        r"(?m)^(@\d{4}-\d{2}-\d{2}T[^\n]*|User:|Assistant:|Tool:)"
    )

    matches = list(pattern.finditer(history))

    for i, match in enumerate(matches):
        if match.group() != "User:":
            continue

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(history)
        )

        message = history[match.end():end].strip()

        if message:
            yield message


class ApolloTriGateAgent(tc.ToolCallingAgent):

    def _message_template(
        self, history, query_date, query, user_info
    ):
        catalog = [
            SimpleNamespace(
                name=t["function"]["name"],
                description=t["function"].get("description", ""),
                input_schema=t["function"]["parameters"]
            )
            for t in self.tools_info
        ]

        backend = create_backend(
            full_catalog=catalog,
            path=self.case_dir,
            top_k=int(os.getenv("APOLLO_TOP_K", "10")),
            ig_threshold=float(os.getenv("APOLLO_IG_THRESHOLD", "0.60"))
        )

        write_calls = 0
        write_started = time.perf_counter()

        try:
            backend.set_tools(catalog)

            messages = list(user_turns(history))

            if not messages:
                raise RuntimeError("No historical user turns parsed")

            now = time.time() - len(messages)

            for i, message in enumerate(messages):
                usage = backend.add(message, now + i)

                calls = usage["internal_model_calls"]
                write_calls += calls

                if calls != 0:
                    raise RuntimeError(
                        "Unexpected generative memory-writing call"
                    )

            write_ms = (
                time.perf_counter() - write_started
            ) * 1000

            started = time.perf_counter()

            context, usage = backend.retrieve(
                query, now + len(messages)
            )

            retrieval_ms = (
                time.perf_counter() - started
            ) * 1000

            memory = (
                context if isinstance(context, str)
                else json.dumps(context, ensure_ascii=False)
            )

            self.memory_metrics = {
                "user_turns": len(messages),
                "memory_write_model_calls": write_calls,
                "memory_context_bytes": len(memory.encode("utf-8")),
                "full_history_bytes": len(history.encode("utf-8")),
                "write_ms": write_ms,
                "retrieval_ms": retrieval_ms,
                "snapshot": backend.snapshot()
            }

        finally:
            backend.close()

        return super()._message_template(
            memory, query_date, query, user_info
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--arm", choices=[
        "full-history", "trigate-slm"
    ], required=True)

    parser.add_argument("--domain", default="travel")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--output", required=True)

    parser.add_argument("--case-indices", type=int, nargs="+")
    args = parser.parse_args()

    llm.api_client = OpenAI()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    dataset = APOLLO / "bench/task_data/task_tool8_turn4.json"

    data = json.loads(dataset.read_text(encoding="utf-8"))
    indices = args.case_indices or list(range(min(args.limit, len(data[args.domain]))))
    count = len(indices)
    assert len(set(indices)) == count
    assert all(0 <= i < len(data[args.domain]) for i in indices)

    rows = []

    for ordinal, idx in enumerate(indices, 1):

        print(f"\n{ordinal}/{count} {args.arm}", flush=True)

        env = get_env(
            str(dataset), args.domain, task_index=idx
        )

        cls = (
            ApolloTriGateAgent
            if args.arm == "trigate-slm"
            else tc.ToolCallingAgent
        )

        agent = cls(
            tools_info=env.tools_info,
            wiki=env.wiki,
            model=args.model,
            temperature=0.0
        )

        agent.case_dir = output / f"case_{idx:04d}"

        start = time.perf_counter()

        result = agent.solve(
            env=env,
            task_index=idx,
            max_num_steps=10
        )

        # Official score, including termination behavior.
        official = result.reward.model_dump()

        # Diagnostic score independent of termination.
        action_score = env.calculate_reward().model_dump()

        row = {
            "case_index": idx,
            "arm": args.arm,
            "model": args.model,
            "official_accuracy": official["accuracy"],
            "official_f1": official["f1"],
            "action_accuracy": action_score["accuracy"],
            "action_f1": action_score["f1"],
            "completion_tokens": result.completion_tokens,
            "elapsed_ms": (
                time.perf_counter() - start
            ) * 1000,
            **getattr(agent, "memory_metrics", {})
        }

        rows.append(row)

        with (output / "queries.jsonl").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        (output / f"trace_{idx:04d}.json").write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8"
        )

        print(json.dumps(row, indent=2), flush=True)

    print("\nFINAL SUMMARY")

    for metric in [
        "official_accuracy",
        "official_f1",
        "action_accuracy",
        "action_f1",
        "memory_context_bytes",
        "full_history_bytes",
        "memory_write_model_calls",
        "retrieval_ms"
    ]:
        values = [r[metric] for r in rows if metric in r]
        if values:
            print(f"{metric}: {sum(values) / len(values):.4f}")


if __name__ == "__main__":
    main()
