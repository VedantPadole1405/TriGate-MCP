"""Independent cross-family judge audit (microsoft/phi-4) on all 500 LongMemEval-S questions.

Evaluates saved hypotheses from all 4 arms (rag_bge, hybrid_only, coarse_fg, pairwise_fg)
using Microsoft Phi-4 (14B, MIT, non-gated) via offline vLLM batch inference on 1x A100-40GB,
eliminating reader-as-judge bias (Qwen2.5-32B judging Qwen2.5-32B).
"""
import json
from pathlib import Path
import re
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = "/root/.cache/huggingface"
hf_volume = modal.Volume.from_name("trigate-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.7.3", "huggingface_hub>=0.26")
    .env({"HF_HOME": HF_CACHE_DIR, "VLLM_LOGGING_LEVEL": "WARNING"})
)

app = modal.App("trigate-persistent-lme-judge-audit")


def _build_official_judge_messages(
    *,
    question_id: str,
    question_type: str,
    question: str,
    gold_answer: str,
    hypothesis: str,
) -> list[dict[str, str]]:
    """Exact mirror of eval_longmemeval.build_official_judge_messages."""
    is_abs = str(question_id).endswith("_abs")
    if is_abs:
        prompt = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies that the question cannot be answered "
            "or that the information is not available in past conversations (abstains), and no if the model "
            "hallucinates or guesses an answer.\n\n"
            f"Question: {question}\n"
            f"Explanation / Expected Abstention: {gold_answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "Does the model correctly abstain? Answer strictly with 'yes' or 'no'."
        )
    elif question_type == "temporal-reasoning":
        prompt = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. Do not penalize off-by-one errors "
            "for the number of days/weeks/months. If the response only contains a subset of the information "
            "required by the answer, answer no.\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {gold_answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer strictly with 'yes' or 'no'."
        )
    elif question_type == "knowledge-update":
        prompt = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct updated answer. Otherwise, answer no. "
            "If the response contains some previous/outdated information along with an updated answer, "
            "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {gold_answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer strictly with 'yes' or 'no'."
        )
    elif question_type == "single-session-preference":
        prompt = (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response rubric (respecting the user's "
            "stated personal preferences/constraints). Otherwise, answer no. The model does not need to reflect "
            "all the points in the rubric; it is correct as long as it recalls and utilizes the user's personal "
            "information correctly.\n\n"
            f"Question: {question}\n"
            f"Rubric: {gold_answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "Does the model response satisfy the rubric? Answer strictly with 'yes' or 'no'."
        )
    else:
        prompt = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no.\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {gold_answer}\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer strictly with 'yes' or 'no'."
        )
    return [
        {"role": "system", "content": "You are a strict, accurate benchmark evaluator. Respond with 'yes' or 'no'."},
        {"role": "user", "content": prompt},
    ]


def _parse_judge_yes_no(text: str) -> bool:
    clean = (text or "").strip().lower()
    if clean.startswith("yes"):
        return True
    if clean.startswith("no"):
        return False
    return bool(re.search(r"\byes\b", clean)) and not bool(re.search(r"\bno\b", clean))


@app.function(
    gpu="A100-40GB",
    image=vllm_image,
    volumes={HF_CACHE_DIR: hf_volume},
    timeout=1800,
)
def judge_all_arms_with_phi4(arms_records: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    from time import perf_counter
    from vllm import LLM, SamplingParams

    t0 = perf_counter()
    model_id = "microsoft/phi-4"
    print(f"[JudgeAudit] Loading {model_id} with vLLM on A100-40GB...", flush=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    hf_volume.commit()
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=12)

    out_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_name, recs in arms_records.items():
        prompts: list[str] = []
        for r in recs:
            msgs = _build_official_judge_messages(
                question_id=r["question_id"],
                question_type=r["question_type"],
                question=r["question"],
                gold_answer=r["gold_answer"],
                hypothesis=r["hypothesis"],
            )
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        t_a = perf_counter()
        outputs = llm.generate(prompts, sampling)
        judged: list[dict[str, Any]] = []
        for r, o in zip(recs, outputs):
            raw = (o.outputs[0].text if o.outputs else "").strip()
            judged.append({
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "qwen_correct": bool(r["correct"]),
                "phi4_raw": raw,
                "phi4_correct": _parse_judge_yes_no(raw),
            })
        acc = sum(1 for x in judged if x["phi4_correct"]) / len(judged) * 100
        agree = sum(1 for x in judged if x["phi4_correct"] == x["qwen_correct"]) / len(judged) * 100
        print(f"  [{arm_name}] Phi-4 acc={acc:.2f}% | Qwen-Phi4 agree={agree:.2f}% ({perf_counter()-t_a:.1f}s)", flush=True)
        out_by_arm[arm_name] = judged

    print(f"[JudgeAudit] Done in {perf_counter()-t0:.1f}s", flush=True)
    return out_by_arm


@app.local_entrypoint()
def main(only_arm: str = "") -> None:
    rec_dir = ROOT / "results" / "trigate_persistent" / "longmemeval" / "records"
    arm_files = {
        "rag_bge": rec_dir / "rag_bge_500.json",
        "hybrid_only": rec_dir / "hybrid_only_500.json",
        "coarse_fg": rec_dir / "coarse_fg_500.json",
        "pairwise_fg": rec_dir / "pairwise_fg_500.json",
        "pairwise_fg_u68": rec_dir / "pairwise_fg_u68_500.json",
    }
    arms_records = {}
    for k, p in arm_files.items():
        if only_arm and k != only_arm:
            continue
        if p.exists():
            arms_records[k] = json.loads(p.read_text(encoding="utf-8"))
            print(f"Loaded {k}: {len(arms_records[k])} records")
    res = judge_all_arms_with_phi4.remote(arms_records)
    out_path = rec_dir / "phi4_judge_audit_500.json"
    merged = json.loads(out_path.read_text(encoding="utf-8")) if (only_arm and out_path.exists()) else {}
    merged.update(res)
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Saved Phi-4 judge audit ({list(merged.keys())}) to {out_path}")
