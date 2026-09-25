<div align="center">

# DKLD: Decoupled On-Policy Distillation for LLM Reasoning

**FKL on the Matched Region, RKL on the Mismatched Region.**

Stable on-policy distillation that beats GRPO and prior KD baselines on math reasoning and code.

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?style=flat-square)](https://arxiv.org/abs/XXXX.XXXXX)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Model-DKLD__0.6B-ffd21e?style=flat-square)](https://huggingface.co/anonymouspaper123/DKLD_0.6B)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](OpenRLHF/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](#)

</div>

## Method at a Glance

In on-policy distillation with forward KL (FKL), a few candidate tokens that the teacher likes but
the student almost never samples take a large share of the loss and of the logit gradient. DKLD
splits the candidates at every position into two regions and uses a different divergence on each.

| Region | Definition | Divergence |
|:--|:--|:--|
| **Mismatched** $G$ | $`\{ v : p_T(v) > \epsilon_T,\ p_S(v) < \epsilon_S \}`$ | reverse KL |
| **Matched** $M$ | $`V \setminus G`$ | forward KL |

The teacher threshold is relative, $\epsilon_T = \rho \cdot \max_u p_T(u)$, and the student
threshold $\epsilon_S$ is annealed linearly from $\epsilon_0$ to $\epsilon_1$ over training.
Defaults: $`(\rho, \epsilon_0, \epsilon_1) = (0.1, 0.01, 0.001)`$.

FKL decomposes exactly into a binary KL between the two region masses plus one within-region KL
per region. DKLD keeps FKL for the binary term and the Matched Region, and switches the
Mismatched Region to reverse KL (RKL):

```math
\mathcal{L}_{\mathrm{DKLD}}
= \underbrace{\mathrm{KL}\big((r^T_M, r^T_G)\,\|\,(r^S_M, r^S_G)\big)}_{\text{binary, FKL}}
+ \underbrace{r^T_M\,\mathrm{KL}\big(\tilde p_M \,\|\, \tilde q_M\big)}_{\text{Matched, FKL}}
+ \underbrace{r^S_G\,\mathrm{KL}\big(\tilde q_G \,\|\, \tilde p_G\big)}_{\text{Mismatched, RKL}}
```

where $r^T_A$ and $r^S_A$ are the teacher and student masses of region $A$, and $`\tilde p_A`$,
$`\tilde q_A`$ are the teacher and student distributions renormalized within $A$.

DKLD is added to GRPO on the same student rollouts. KD is applied only to correct rollouts and is
scaled by the advantage-weighted gate $w(A) = \sigma(-A/\tau)$:

```math
\mathcal{L} = \mathcal{L}_{\mathrm{GRPO}}
+ \lambda_{\mathrm{KD}}\,\frac{1}{K}\sum_{i=1}^{K}
\mathbf{1}[r_i > 0]\; w(A_i)\; \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \mathcal{L}^{(t)}_{\mathrm{DKLD}}
```

## Pretrained Checkpoints

| Student | Teacher | Method | Checkpoint |
|:--|:--|:--|:--|
| Qwen3-0.6B | Qwen3-8B | DKLD | [anonymouspaper123/DKLD_0.6B](https://huggingface.co/anonymouspaper123/DKLD_0.6B) |

## Repository Layout

```
DKLD/
├── OpenRLHF/                          OpenRLHF fork with the KD losses added
│   └── openrlhf/trainer/ray/ppo_actor.py    DKLD / FKL / RKL / AKL / ToDi losses, AWD gate
├── math_reward.py                     binary 0/1 correctness reward (\boxed{} answer matching)
├── scripts/
│   ├── train_common.sh                shared training configuration for every method
│   ├── eval_checkpoint.sh             evaluate one checkpoint on the math benchmarks
│   ├── eval_math.py                   vLLM evaluation: pass@1 / avg@n and truncation rate
│   └── summarize.py                   mean ± SD over seeds 10, 20, 30
├── scripts_0.6B/                      Qwen3-0.6B student, Qwen3-8B teacher
│   ├── DKLD.sh
│   └── {grpo,fkl,rkl,akl,todi}_0.6B.sh      baselines
├── scripts_1.7B/                      Qwen3-1.7B student, Qwen3-8B teacher
│   ├── DKLD.sh
│   ├── {grpo,fkl,rkl,akl,todi}_1.7B.sh      baselines
│   └── ablation/                      one script per ablation row (see ablation/README.md)
└── datasets/
    ├── math_student_teacher.jsonl     math training set (2,531 OpenThoughts problems)
    └── math500.jsonl
```

## Quick Start

### 1. Set up paths

```bash
export REPO_ROOT=/path/to/DKLD               # this repo
export SCRATCH=/path/to/scratch              # checkpoints, logs, eval outputs
export VENV_PATH=/path/to/your/venv          # optional: python virtualenv to activate
export HF_CACHE=/path/to/huggingface_cache   # optional
```

For SLURM, replace `<ACCOUNT>` in the `#SBATCH --account` line of each script, or run the
scripts with plain `bash` on a node with 4 GPUs.

### 2. Install dependencies

```bash
python -m venv $VENV_PATH
source $VENV_PATH/bin/activate
pip install -e $REPO_ROOT/OpenRLHF
pip install vllm transformers ray flash-attn latex2sympy2 sympy regex
```

### 3. Train

Every configuration is trained with seeds 10, 20 and 30:

```bash
for s in 10 20 30; do SEED=$s bash $REPO_ROOT/scripts_1.7B/DKLD.sh; done
```

The baselines (`grpo_*.sh`, `fkl_*.sh`, `rkl_*.sh`, `akl_*.sh`, `todi_*.sh`) and the ablations
share the same configuration (`scripts/train_common.sh`) and differ only in their method flags.
Checkpoints are written every 5 steps to `$SCRATCH/<run>_seed<s>/tmp_checkpoints/global_step<N>_hf`.

### 4. Evaluate

Pick the checkpoint on your validation set, then:

```bash
MODEL=$SCRATCH/dkld_1.7B_seed10/tmp_checkpoints/global_step<N>_hf TAG=dkld_1.7B_seed10 \
    bash $REPO_ROOT/scripts/eval_checkpoint.sh
python $REPO_ROOT/scripts/summarize.py --eval_root $SCRATCH/eval --runs dkld_1.7B grpo_1.7B fkl_1.7B
```

Decoding uses temperature 0.6, top-p 0.95 and at most 8,192 new tokens. Math benchmarks report
pass@1, and AIME 2025 reports avg@8. Benchmarks are read from `datasets/<name>.jsonl`
(`gsm8k`, `math500`, `hard_mini150`, `compmath700`, `aime2025`) with the fields `question` and
`ground_truth_solution`.

## Hyperparameters

Shared by all methods (`scripts/train_common.sh`):

| Hyperparameter | Value | Flag |
|:--|:--|:--|
| Optimizer / schedule | AdamW, cosine | `--lr_scheduler cosine_with_min_lr` |
| Learning rate | 5e-7 | `--actor_learning_rate` |
| Episodes | 2 | `--num_episodes` |
| Batch size (train / rollout) | 32 / 32 | `--train_batch_size`, `--rollout_batch_size` |
| Micro batch size (train / rollout) | 1 / 1 | `--micro_train_batch_size`, `--micro_rollout_batch_size` |
| Rollouts per prompt $K$ | 8 | `--n_samples_per_prompt` |
| Rollout temperature | 1.0 | `--temperature` |
| Max sequence length / new tokens | 8,192 / 7,168 | `--max_len`, `--max_new_tokens` |
| Advantage | group-normalized (GRPO) | `--advantage_estimator group_norm` |
| KL penalty $\beta$ | 0.01 | `--init_kl_coef` |
| PPO clip | 0.2 | `--eps_clip` |
| Teacher top-k | 256 | `--kd_topk` |
| KD coefficient $\lambda_{\mathrm{KD}}$ | 0.1 | `--kd_kl_coef` |
| Precision / DeepSpeed | bf16 / ZeRO-2 | `--bf16`, `--zero_stage 2` |
| Hardware | 4× H100 80GB | |

DKLD-specific (`scripts_*/DKLD.sh`):

| Hyperparameter | Value | Flag |
|:--|:--|:--|
| KD loss | DKLD | `--kd_kl_type dkd` |
| Region thresholds | dynamic | `--dkd_eps_mode dynamic` |
| Teacher threshold ratio $\rho$ | 0.1 | `--dkd_rho` |
| Student threshold $\epsilon_0 \to \epsilon_1$ | 0.01 → 0.001 | `--dkd_eps_start`, `--dkd_eps_end` |
| AWD gate $w = \sigma(-A/\tau)$ | on | `--dkd_advantage_aware` |
| AWD temperature $\tau$ | 1.0 | `--dkd_advantage_tau` |

All teacher-based methods give the teacher the same answer-aware system prompt:

> *You are an expert math teacher. You have access to the correct answer for this problem. Use
> this knowledge to provide the most helpful guidance. Correct answer: \boxed{[label]}*

KD is computed over the teacher's top-k candidates, and both distributions are renormalized
over them.

## Acknowledgments

Built on top of [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF). The math training problems come
from OpenThoughts.


