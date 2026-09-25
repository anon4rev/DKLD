"""Aggregate evaluation results over training seeds (mean +- sample SD, in %).

    python scripts/summarize.py --eval_root $SCRATCH/eval --runs dkld_1.7B grpo_1.7B fkl_1.7B

For every run name R, reads $eval_root/R_seed{10,20,30}/<dataset>/summary.json. The per-seed
pass@1 is converted to a percentage first; the SD is the sample standard deviation (ddof = 1)
across seeds. "Avg." is the per-seed average over the benchmarks present for every seed.
"""

import argparse
import json
import os
import statistics

DATASETS = [("gsm8k", "GSM8K"), ("math500", "MATH-500"), ("hard_mini150", "Hard_mini150"),
            ("compmath700", "CompMath-700"), ("aime2025", "AIME 2025")]


def load(path, key):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf8") as f:
        return 100.0 * json.load(f)[key]


def fmt(values):
    if not values:
        return "--"
    mean = statistics.mean(values)
    if len(values) < 2:
        return f"{mean:.1f}"
    return f"{mean:.1f} +- {statistics.stdev(values):.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[10, 20, 30])
    p.add_argument("--metric", default="pass1", choices=["pass1", "trunc_rate"])
    args = p.parse_args()

    header = ["Run"] + [name for _, name in DATASETS] + ["Avg."]
    print(" | ".join(header))
    for run in args.runs:
        per_seed = {}
        for seed in args.seeds:
            per_seed[seed] = {
                key: load(os.path.join(args.eval_root, f"{run}_seed{seed}", key, "summary.json"), args.metric)
                for key, _ in DATASETS
            }
        cells = []
        for key, _ in DATASETS:
            cells.append(fmt([v[key] for v in per_seed.values() if v[key] is not None]))
        common = [key for key, _ in DATASETS if all(v[key] is not None for v in per_seed.values())]
        averages = [statistics.mean(v[k] for k in common) for v in per_seed.values()] if common else []
        print(" | ".join([run] + cells + [fmt(averages)]))


if __name__ == "__main__":
    main()
