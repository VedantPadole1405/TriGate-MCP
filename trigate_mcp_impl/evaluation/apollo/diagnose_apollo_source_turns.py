import os
import json
import argparse
import time
from pathlib import Path
from statistics import mean
from evaluation.apollo import run_apollo_gpt62 as reader

runner = reader.runner
tc = runner.tc
tc.completion_func = reader.completion_func


class DiagnosticAgent(tc.ToolCallingAgent):

    def _message_template(
        self, history, query_date, query, user_info
    ):
        if self.view == "user-only":
            memory = "\n".join(
                runner.user_turns(history)
            )

        elif self.view == "source-turns":
            turns = list(runner.user_turns(history))

            def norm(text):
                return " ".join(text.casefold().split())

            selected = set()
            unmatched = []

            for snippet in self.context.get(
                "validated_source_snippets", []
            ):
                needle = norm(snippet)

                matches = [
                    i for i, turn in enumerate(turns)
                    if needle and needle in norm(turn)
                ]

                if len(matches) == 1:
                    selected.add(matches[0])
                else:
                    unmatched.append(snippet)

            memory = json.dumps({
                "historical_user_turns": [
                    turns[i] for i in sorted(selected)
                ],
                "unmatched_snippets": unmatched
            }, ensure_ascii=False)

        elif self.view == "snippets-only":
            memory = json.dumps({
                "validated_source_snippets":
                    self.context["validated_source_snippets"]
            }, ensure_ascii=False)

        elif self.view == "kv-only":
            memory = json.dumps({
                "validated_memory_kv":
                    self.context["validated_memory_kv"],
                "tool_hints":
                    self.context["tool_hints"]
            }, ensure_ascii=False)

        else:
            raise ValueError(self.view)

        self.context_bytes = len(memory.encode("utf-8"))
        self.history_bytes = len(history.encode("utf-8"))

        return super()._message_template(
            memory, query_date, query, user_info
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    pilot = Path(args.pilot)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    plan = json.loads(
        (pilot / "plan.json").read_text(encoding="utf-8-sig")
    )

    dataset = (
        Path(os.environ["APOLLO_ROOT"])
        / "bench/task_data/task_tool8_turn4.json"
    )

    rows = []

    for idx in plan["cases"]["travel"]:

        traces = list(
            (pilot / "travel/trigate-slm").rglob(
                f"trace_{idx:04d}.json"
            )
        )

        if len(traces) != 1:
            raise RuntimeError(
                f"Expected one saved trace for case {idx}: {traces}"
            )

        trace = json.loads(
            traces[0].read_text(encoding="utf-8-sig")
        )

        prompt = trace["messages"][1]["content"]

        context_text = prompt.split(
            "[Conversation History]\n", 1
        )[1].rsplit("\n\n[Request]\n", 1)[0]

        context = json.loads(context_text)

        for view in ["source-turns"]:

            print(f"\nCase {idx} | {view}", flush=True)

            env = runner.get_env(
                str(dataset), "travel", task_index=idx
            )

            agent = DiagnosticAgent(
                tools_info=env.tools_info,
                wiki=env.wiki,
                model="gpt-6.2-sol",
                temperature=0.0
            )

            agent.view = view
            agent.context = context

            start = time.perf_counter()

            result = agent.solve(
                env=env,
                task_index=idx,
                max_num_steps=10
            )

            action = env.calculate_reward()

            row = {
                "case_index": idx,
                "view": view,
                "official_accuracy": result.reward.accuracy,
                "official_f1": result.reward.f1,
                "action_accuracy": action.accuracy,
                "action_f1": action.f1,
                "context_bytes": agent.context_bytes,
                "full_history_bytes": agent.history_bytes,
                "completion_tokens": result.completion_tokens,
                "elapsed_ms": (time.perf_counter()-start)*1000
            }

            rows.append(row)

            with (output / "queries.jsonl").open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(row) + "\n")

            (output / f"{view}_{idx}.json").write_text(
                result.model_dump_json(indent=2),
                encoding="utf-8"
            )

            print(json.dumps(row, indent=2))

    print("\nSUMMARY")

    for view in ["source-turns"]:
        group = [r for r in rows if r["view"] == view]

        print(view, {
            "cases": len(group),
            "accuracy": mean(r["official_accuracy"] for r in group),
            "f1": mean(r["official_f1"] for r in group),
            "context_reduction": 1 - (
                sum(r["context_bytes"] for r in group)
                / sum(r["full_history_bytes"] for r in group)
            )
        })


if __name__ == "__main__":
    main()
