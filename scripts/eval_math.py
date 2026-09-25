"""Math evaluation (Appendix "Inference and Evaluation Protocol").

Decodes with temperature 0.6, top-p 0.95 and at most 8,192 new tokens. For each problem, pass@1 is
the fraction of the n samples that are correct, averaged over problems: n = 1 gives pass@1 and
n = 8 gives avg@8 (used for AIME 2025). A response is truncated when it hits the token cap before
emitting EOS.

Writes preds.jsonl and summary.json to --out_dir.
"""

import argparse
import json
import os
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from math_reward import extract_answer, math_equal, strip_string  # noqa: E402

# Same student system prompt as training (OpenRLHF/openrlhf/datasets/prompts_dataset.py).
SYSTEM_PROMPT = (
    "You are a helpful math assistant. You MUST reason inside a single "
    "<think>...</think> block before answering. Inside the block, think "
    "step by step but stay concise"
    "stop thinking as soon as you have a solution. Put the final result in \\boxed{}."
)


def build_prompt(tokenizer, question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="jsonl with 'question' and 'ground_truth_solution'")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n", type=int, default=1, help="samples per problem (1: pass@1, 8: avg@8)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--max_model_len", type=int, default=10240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu_mem", type=float, default=0.9)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.data, encoding="utf8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp,
        seed=args.seed,
    )
    sampling = SamplingParams(
        n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed
    )
    outputs = llm.generate([build_prompt(tokenizer, ex["question"]) for ex in examples], sampling)

    per_problem, n_generations, n_truncated = [], 0, 0
    with open(os.path.join(args.out_dir, "preds.jsonl"), "w", encoding="utf8") as fout:
        for ex, out in zip(examples, outputs):
            label = ex["ground_truth_solution"]
            gt = extract_answer(label) if "\\boxed" in label else strip_string(label)
            preds, oks, truncs = [], [], []
            for o in out.outputs:
                pred = extract_answer(o.text)
                preds.append(pred)
                oks.append(int(math_equal(pred, gt)))
                truncs.append(int(o.finish_reason == "length"))
            n_generations += len(oks)
            n_truncated += sum(truncs)
            per_problem.append(sum(oks) / len(oks))
            fout.write(json.dumps({"question": ex["question"], "gt": gt, "preds": preds, "oks": oks,
                                   "truncs": truncs}, ensure_ascii=False) + "\n")

    summary = {
        "model": args.model,
        "data": args.data,
        "n_problems": len(examples),
        "n_samples": args.n,
        "pass1": sum(per_problem) / max(len(per_problem), 1),
        "trunc_rate": n_truncated / max(n_generations, 1),
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
