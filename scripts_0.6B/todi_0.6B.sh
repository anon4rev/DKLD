#!/bin/bash
#SBATCH --job-name=todi_0.6B
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --account=<ACCOUNT>
#SBATCH --time=16:00:00
#SBATCH --mem=600G
#SBATCH --output=slurm_%x_%j.log

# Baseline ToDi + GRPO (Jung et al., 2025), uniform weight.
# Student Qwen/Qwen3-0.6B, teacher Qwen/Qwen3-8B.
# Usage: for s in 10 20 30; do SEED=$s sbatch scripts_0.6B/todi_0.6B.sh; done
# Shared configuration: scripts/train_common.sh

STUDENT="Qwen/Qwen3-0.6B"
TEACHER="Qwen/Qwen3-8B"
EXP_NAME="todi_0.6B"
METHOD_ARGS=(
    --kd_kl_type todi
    --todi_tau 1.0
)

source "${REPO_ROOT}/scripts/train_common.sh"
