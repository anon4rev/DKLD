#!/bin/bash
# Shared training launcher (Appendix "Implementation Details", Table "Full hyperparameter and
# training configuration").
#
# Every method script sets
#   STUDENT      student checkpoint, e.g. Qwen/Qwen3-1.7B
#   TEACHER      teacher checkpoint for KD methods (leave empty for GRPO)
#   EXP_NAME     run name; the seed is appended automatically
#   METHOD_ARGS  bash array with the method-specific flags
# and then sources this file. All methods therefore share one configuration and differ only in
# METHOD_ARGS; flags in METHOD_ARGS come last and override the shared defaults.
#
# Seeds: the paper trains every configuration with seeds 10, 20 and 30, e.g.
#   for s in 10 20 30; do SEED=$s sbatch scripts_1.7B/DKLD.sh; done

set -ex

: "${REPO_ROOT:?set REPO_ROOT to the repository root}"
: "${SCRATCH:?set SCRATCH to a directory for checkpoints and logs}"
: "${STUDENT:?}" "${EXP_NAME:?}"
SEED=${SEED:-10}
NUM_GPUS=${NUM_GPUS:-4}  # 4x H100 80GB

if [ -n "${VENV_PATH}" ]; then source "${VENV_PATH}/bin/activate"; fi
if [ -n "${HF_CACHE}" ]; then
    export HF_HOME=${HF_CACHE}
    export HF_DATASETS_CACHE=${HF_CACHE}/datasets
fi
if [ -n "${TORCH_CACHE}" ]; then export TORCH_HOME=${TORCH_CACHE}; fi
export VLLM_USE_V1=0
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_TIMEOUT_S=1800
export NCCL_DEBUG=WARN

EXP_PATH="${SCRATCH}/${EXP_NAME}_seed${SEED}"
mkdir -p "$EXP_PATH/tmp_checkpoints" "$EXP_PATH/tensorboard"
if [ -f "${BASH_SOURCE[1]}" ]; then cp "${BASH_SOURCE[1]}" "$EXP_PATH/backup.sh"; fi

# ---- Private Ray cluster on this node ----
export RAY_TMPDIR=/tmp/ray_${USER}_${EXP_NAME}_${SEED}_$$
mkdir -p "$RAY_TMPDIR"
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}
RAY_PORT=$(find_free_port)
cleanup_ray() {
    ray stop --force 2>/dev/null || true
    rm -rf "$RAY_TMPDIR" 2>/dev/null || true
}
trap cleanup_ray EXIT

ray start --head \
    --num-gpus=$NUM_GPUS \
    --node-ip-address=127.0.0.1 \
    --temp-dir=$RAY_TMPDIR \
    --port=$RAY_PORT \
    --ray-client-server-port=$(find_free_port) \
    --node-manager-port=$(find_free_port) \
    --object-manager-port=$(find_free_port) \
    --dashboard-agent-listen-port=$(find_free_port) \
    --include-dashboard=false
export RAY_ADDRESS="127.0.0.1:${RAY_PORT}"
for i in $(seq 1 30); do
    if ray status --address=$RAY_ADDRESS &>/dev/null; then break; fi
    sleep 2
done

# ---- Teacher (KD methods only) ----
TEACHER_ARGS=()
if [ -n "${TEACHER}" ]; then
    TEACHER_ARGS=(
        --teacher "$TEACHER"
        --teacher_nodes 1
        --teacher_num_gpus_per_node $NUM_GPUS
        --token_level_kl         # teacher returns top-k log-probs at every response position
        --kd_topk 256            # top-k teacher logits
        --kd_kl_coef 0.1         # lambda_KD, shared by every KD method
    )
fi

cd "$REPO_ROOT/OpenRLHF"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/OpenRLHF:$PYTHONPATH"

python3 -m openrlhf.cli.train_ppo_ray \
    --student_nodes 1 \
    --student_num_gpus_per_node $NUM_GPUS \
    --ref_num_nodes 1 \
    --ref_num_gpus_per_node $NUM_GPUS \
    --vllm_num_engines 2 \
    --vllm_tensor_parallel_size $((NUM_GPUS / 2)) \
    --vllm_gpu_memory_utilization 0.3 \
    --vllm_sync_backend nccl \
    --vllm_enable_sleep \
    --colocate_all_models \
    \
    --pretrain "$STUDENT" \
    --remote_rm_url "${REPO_ROOT}/math_reward.py" \
    --prompt_data "${REPO_ROOT}/datasets/math_student_teacher.jsonl" \
    --apply_chat_template \
    --input_key question \
    --label_key ground_truth_solution \
    --seed $SEED \
    \
    `# ---- Optimization ----` \
    --actor_learning_rate 5e-7 \
    --lr_scheduler cosine_with_min_lr \
    --lr_warmup_ratio 0 \
    --num_episodes 2 \
    --max_epochs 1 \
    --train_batch_size 32 \
    --rollout_batch_size 32 \
    --micro_train_batch_size 1 \
    --micro_rollout_batch_size 1 \
    \
    `# ---- Rollout and sequence ----` \
    --n_samples_per_prompt 8 \
    --temperature 1.0 \
    --max_len 8192 \
    --max_new_tokens 7168 \
    \
    `# ---- GRPO (Eq. grpo): group-normalized advantages, PPO clip, KL penalty to the reference ----` \
    --advantage_estimator group_norm \
    --eps_clip 0.2 \
    --use_kl_loss \
    --init_kl_coef 0.01 \
    --kl_estimator k3 \
    \
    `# ---- System ----` \
    --zero_stage 2 \
    --bf16 \
    --flash_attn \
    --gradient_checkpointing \
    --ref_reward_offload \
    \
    `# ---- Checkpoints and monitoring (MATH-500 every 5 steps) ----` \
    --save_path "$EXP_PATH/checkpoints" \
    --ckpt_path "$EXP_PATH/tmp_checkpoints" \
    --save_hf_ckpt \
    --save_steps 5 \
    --max_ckpt_num 100 \
    --eval_steps 5 \
    --eval_dataset "${REPO_ROOT}/datasets/math500.jsonl" \
    --eval_temperature 0.6 \
    --eval_n_samples_per_prompt 1 \
    --metrics_log "$EXP_PATH/metrics.txt" \
    --use_tensorboard "$EXP_PATH/tensorboard" \
    --logging_steps 1 \
    \
    "${TEACHER_ARGS[@]}" \
    "${METHOD_ARGS[@]}"
