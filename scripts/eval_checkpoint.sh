#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --account=<ACCOUNT>
#SBATCH --time=8:00:00
#SBATCH --mem=200G
#SBATCH --output=slurm_%x_%j.log

# Evaluate one checkpoint on the math benchmarks of Table "Mathematical reasoning results".
#
#   MODEL=$SCRATCH/dkld_1.7B_seed10/tmp_checkpoints/global_step50_hf TAG=dkld_1.7B_seed10 \
#       bash scripts/eval_checkpoint.sh
#
# Optional: DATASETS="math500 aime2025" restricts the benchmarks (default: all five).
# Results go to $SCRATCH/eval/$TAG/<dataset>/summary.json; aggregate seeds with scripts/summarize.py.
# Benchmarks are read from datasets/<name>.jsonl (fields: question, ground_truth_solution);
# missing files are skipped.

set -e
: "${REPO_ROOT:?set REPO_ROOT}" "${SCRATCH:?set SCRATCH}" "${MODEL:?set MODEL}" "${TAG:?set TAG}"
if [ -n "${VENV_PATH}" ]; then source "${VENV_PATH}/bin/activate"; fi
if [ -n "${HF_CACHE}" ]; then export HF_HOME=${HF_CACHE}; fi

# name : samples per problem (pass@1 = 1 sample, AIME 2025 = avg@8)
ALL_DATASETS="gsm8k:1 math500:1 hard_mini150:1 compmath700:1 aime2025:8"
DATASETS=${DATASETS:-gsm8k math500 hard_mini150 compmath700 aime2025}

for entry in $ALL_DATASETS; do
    name=${entry%%:*}
    n=${entry#*:}
    case " $DATASETS " in *" $name "*) ;; *) continue ;; esac
    data="${REPO_ROOT}/datasets/${name}.jsonl"
    if [ ! -f "$data" ]; then
        echo "[skip] $name: $data not found"
        continue
    fi
    python "${REPO_ROOT}/scripts/eval_math.py" \
        --model "$MODEL" \
        --data "$data" \
        --out_dir "${SCRATCH}/eval/${TAG}/${name}" \
        --n "$n" \
        --temperature 0.6 \
        --top_p 0.95 \
        --max_tokens 8192
done
