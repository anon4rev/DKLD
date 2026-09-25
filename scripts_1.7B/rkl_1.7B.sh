#!/bin/bash
#SBATCH --job-name=rkl_1.7B
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --account=<ACCOUNT>
#SBATCH --time=16:00:00
#SBATCH --mem=600G
#SBATCH --output=slurm_%x_%j.log

# Baseline RKL + GRPO: KL(p_S || p_T) on correct rollouts, uniform weight.
# Student Qwen/Qwen3-1.7B, teacher Qwen/Qwen3-8B.
# Usage: for s in 10 20 30; do SEED=$s sbatch scripts_1.7B/rkl_1.7B.sh; done
# Shared configuration: scripts/train_common.sh

STUDENT="Qwen/Qwen3-1.7B"
TEACHER="Qwen/Qwen3-8B"
EXP_NAME="rkl_1.7B"
METHOD_ARGS=(
    --kd_kl_type rkl
)

source "${REPO_ROOT}/scripts/train_common.sh"
