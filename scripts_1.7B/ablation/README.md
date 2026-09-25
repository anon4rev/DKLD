# Ablations (Qwen3-1.7B student, Qwen3-8B teacher)

Every script sources `scripts/train_common.sh`, so it shares the full configuration of
`scripts_1.7B/DKLD.sh` and changes only the flags listed below. Train each with seeds 10, 20 and 30:

```bash
for s in 10 20 30; do SEED=$s sbatch scripts_1.7B/ablation/<script>.sh; done
```

## Component ablation (`tab:ablation_components`, Hard_mini150 pass@1)

| Row in the paper | Script | Difference from DKLD |
|---|---|---|
| Full DKLD | `../DKLD.sh` | — |
| w/o AWD (uniform weight) | `awd_off.sh` | no `--dkd_advantage_aware` (w = 1) |
| w/o GRPO (KD only) | `wo_grpo.sh` | w = 1, `--ppo_coef 0 --init_kl_coef 0` |
| w/o Binary term | `wo_binary.sh` | `--dkd_disable_binary` |
| Plain FKL (uniform weight) | `../fkl_1.7B.sh` | `--kd_kl_type fkl`, w = 1 |
| Plain FKL (AWD gate) | `fkl_awd.sh` | `--kd_kl_type fkl` |
| Plain RKL (uniform weight) | `../rkl_1.7B.sh` | `--kd_kl_type rkl`, w = 1 |
| Plain RKL (AWD gate) | `rkl_awd.sh` | `--kd_kl_type rkl` |
| Swapped regions | `reversed_assignment.sh` | `--dkd_swap_kl` (RKL on M, FKL on G) |

Evaluate on Hard_mini150:

```bash
MODEL=<checkpoint> TAG=abl_wo_binary_1.7B_seed10 DATASETS=hard_mini150 bash scripts/eval_checkpoint.sh
```

## Threshold sensitivity (`tab:ablation_delta`, MATH-500 and AIME 2025)

The eps_T ∈ {0.01, 0.05, 0.50} rows replace the dynamic rule of Definition 1 with fixed absolute
thresholds (`--dkd_eps_mode fixed`), with eps_S = 0.005 and the AWD gate on. The eps_T = 0.10 row of
the paper is the main-result configuration (`../DKLD.sh`, dynamic rule with rho = 0.10), not a
fixed-threshold run; `delta_010.sh` is the corresponding fixed-threshold run and is not reported.

| eps_T | Script |
|---|---|
| 0.01 | `delta_001.sh` |
| 0.05 | `delta_005.sh` |
| 0.10 (main, dynamic) | `../DKLD.sh` |
| 0.50 | `delta_050.sh` |

The first and last rows of the table (G = V and G = ∅) are the RKL and FKL baselines of the main
results and need no extra run. Evaluate with `DATASETS="math500 aime2025"`.

## Training trajectories (`tab:collapse_traj`, `tab:step80`)

The FKL + GRPO and DKLD runs save a checkpoint every 5 training steps
(`$SCRATCH/<run>_seed<s>/tmp_checkpoints/global_step<N>_hf`). Evaluate each checkpoint on MATH-500
with `DATASETS=math500` and read `pass1` and `trunc_rate` from `summary.json`.
