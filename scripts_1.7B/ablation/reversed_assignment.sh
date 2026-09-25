#!/bin/bash
#SBATCH --job-name=abl_swapped_1.7B
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --account=<ACCOUNT>
#SBATCH --time=16:00:00
#SBATCH --mem=600G
#SBATCH --output=slurm_%x_%j.log

# Component ablation 'Swapped regions': RKL on the Matched Region, FKL on the Mismatched Region, AWD gate on.
# Student Qwen/Qwen3-1.7B, teacher Qwen/Qwen3-8B.
# Usage: for s in 10 20 30; do SEED=$s sbatch scripts_1.7B/ablation/reversed_assignment.sh; done
# Shared configuration: scripts/train_common.sh

STUDENT="Qwen/Qwen3-1.7B"
TEACHER="Qwen/Qwen3-8B"
EXP_NAME="abl_swapped_1.7B"
METHOD_ARGS=(
    --kd_kl_type dkd
    --dkd_eps_mode dynamic  # eps_T = rho * max p_T, eps_S annealed eps_0 -> eps_1
    --dkd_rho 0.1
    --dkd_eps_start 0.01
    --dkd_eps_end 0.001
    --dkd_swap_kl
    --dkd_advantage_aware  # w = sigmoid(-A / tau), Eq. (awd)
    --dkd_advantage_tau 1.0
)

source "${REPO_ROOT}/scripts/train_common.sh"
