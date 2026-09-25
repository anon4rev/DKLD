import itertools
import time
from datetime import timedelta
from typing import List, Tuple

import ray
import torch

from openrlhf.models.utils import compute_approx_kl, compute_reward, masked_mean
from openrlhf.trainer.ppo_utils.experience import Experience
from openrlhf.trainer.ppo_utils.length_penalty import apply_length_penalties
from openrlhf.trainer.ray.launcher import RayActorGroup
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.seqlen_balancing import get_minimum_num_micro_batch_size, get_seqlen_balanced_partitions

logger = init_logger(__name__)

# Answer-aware teacher system prompt h_T(x) (Appendix: Answer-Aware Teacher Prompting).
TEACHER_SYSTEM_PROMPT = (
    "You are an expert math teacher. You have access to the correct answer for this problem. "
    "Use this knowledge to provide the most helpful guidance. Correct answer: \\boxed{{{answer}}}"
)


def _last_boxed_content(text: str):
    """Content of the last \\boxed{...} in `text` (brace-matched), or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def _final_answer(label: str) -> str:
    """Final answer from a label that may be a full reference solution."""
    boxed = _last_boxed_content(label)
    return (boxed if boxed is not None else label).strip()


def _user_turn(prompt_text: str) -> str:
    """Question x from a chat-templated student prompt (last user turn, ChatML format)."""
    marker = "<|im_start|>user\n"
    start = prompt_text.rfind(marker)
    if start < 0:
        return prompt_text
    start += len(marker)
    end = prompt_text.find("<|im_end|>", start)
    return prompt_text[start : end if end >= 0 else None].strip()


class RemoteExperienceMaker:
    def __init__(
        self,
        student_model_group: RayActorGroup,
        critic_model_group: RayActorGroup,
        reward_model_group: RayActorGroup,
        initial_model_group: RayActorGroup,
        teacher_model_group: RayActorGroup,
        kl_controller,
        strategy,
        tokenizer,
        **kwargs,
    ):
        super().__init__()

        self.strategy = strategy
        self.args = strategy.args
        self.advantage_estimator = strategy.args.advantage_estimator

        self.student_model_group = student_model_group
        self.critic_model_group = critic_model_group
        self.reward_model_group = reward_model_group
        self.initial_model_group = initial_model_group
        self.teacher_model_group = teacher_model_group
        self.tokenizer = tokenizer
        self.apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
        self.kl_ctl = kl_controller

    def split_rollout_samples(self, rollout_samples):
        for i, sample in enumerate(rollout_samples):
            sample.index = [i]

        samples_list = []
        if self.args.use_dynamic_batch:
            total_lengths = [int(s.total_length.item()) for s in rollout_samples]
            effective_actor_num = (
                self.args.student_nodes
                * self.args.student_num_gpus_per_node
                // self.args.ring_attn_size
                // self.args.ds_tensor_parallel_size
            )
            minimum_batch_num = get_minimum_num_micro_batch_size(
                total_lengths,
                self.args.rollout_max_tokens_per_gpu,
                self.args.ring_attn_size,
                self.args.ds_tensor_parallel_size,
            )
            minimum_batch_num = minimum_batch_num // effective_actor_num * effective_actor_num
            num_batch = max(minimum_batch_num, effective_actor_num)
            batch_indexes = get_seqlen_balanced_partitions(total_lengths, num_batch, False)
            for micro_index in batch_indexes:
                micro_batch = [rollout_samples[idx] for idx in micro_index]
                concat_samples = Experience.concat_experiences(micro_batch, self.tokenizer.pad_token_id)
                samples_list.append(concat_samples)
        else:
            batch_size = self.args.micro_rollout_batch_size
            for i in range(0, len(rollout_samples), batch_size):
                concat_samples = Experience.concat_experiences(
                    rollout_samples[i : i + batch_size], self.tokenizer.pad_token_id
                )
                samples_list.append(concat_samples)
        return samples_list

    @torch.no_grad()
    def make_experience_batch(self, rollout_samples) -> List[Experience]:
        """
        Make a list of experience with the micro_rollout_batch_size.

        This method will first calculate the response sequences and rewards for the given prompts.
        Then, if we need certain processing for the rewards or do certain filtering, we can process the rollout as a whole.
        After that, we will calculate the advantages and returns for each experience.
        """
        # Each batch of samples will be scheduled to a effective Ray Actor (i.e, a DP rank)
        samples_list = self.split_rollout_samples(rollout_samples)

        # Make experiences (models forward: logprobs, values, rewards, and kl divergence)
        experiences = self.make_experience(samples_list)

        # Process experiences (reward shaping, etc.)
        experiences = self.compute_advantages_and_returns(experiences)
        return experiences

    # ── Teacher answer-aware sequence builder ──

    def _build_teacher_sequences(self, samples: Experience):
        """Build the teacher inputs (h_T(x), x, y) for a batch of student rollouts (Eq. (opd)).

        The teacher sees the answer-aware system prompt h_T(x) and the question x in its own chat
        template, followed by the student's response tokens y. The student's system prompt is not
        shown to the teacher.

        Alignment: action_mask spans every sequence column except the first (width A = T - 1),
        and both models slice logits[:, :-1][:, -A:]. Each teacher row is therefore laid out so
        that response token y_t sits `shift` columns to the right of its student column, where the
        teacher row has T + shift columns. After slicing, teacher and student then score the
        same response token at the same action index. Left padding is masked out.
        """
        pad_id = self.tokenizer.pad_token_id or 0
        sequences = samples.sequences  # (B, T), right-padded
        attention_mask = samples.attention_mask  # (B, T)
        action_mask = samples.action_mask  # (B, T - 1); action index j scores token j + 1
        batch_size, seq_len = sequences.shape

        prompt_ids, response_starts = [], []
        for i in range(batch_size):
            label = samples.labels[i] if i < len(samples.labels) else ""
            # First response token: action index j scores token j + 1.
            action_cols = torch.nonzero(action_mask[i], as_tuple=False)
            response_start = int(action_cols[0].item()) + 1 if len(action_cols) else seq_len
            student_prompt_text = self.tokenizer.decode(sequences[i, :response_start], skip_special_tokens=False)
            messages = [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT.format(answer=_final_answer(label))},
                {"role": "user", "content": _user_turn(student_prompt_text)},
            ]
            # enable_thinking=True to match the student template. With enable_thinking=False,
            # Qwen3 pre-injects an empty <think></think> into the assistant turn; appending the
            # student's own <think>...</think> after that produces a double-think sequence that
            # the teacher's distribution has never seen, corrupting KD logits inside thinking.
            try:
                teacher_prompt = self.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
            except TypeError:
                teacher_prompt = self.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer(teacher_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            prompt_ids.append(ids.squeeze(0))
            response_starts.append(response_start)

        # The teacher prompt of row i must fit in front of column shift + response_start.
        shift = max(0, max(len(p) - s for p, s in zip(prompt_ids, response_starts)))
        teacher_ids = torch.full((batch_size, seq_len + shift), pad_id, dtype=torch.long)
        teacher_mask = torch.zeros((batch_size, seq_len + shift), dtype=torch.long)
        for i, (p, s) in enumerate(zip(prompt_ids, response_starts)):
            begin = shift + s - len(p)
            teacher_ids[i, begin : shift + s] = p
            teacher_mask[i, begin : shift + s] = 1
            teacher_ids[i, shift + s :] = sequences[i, s:]
            teacher_mask[i, shift + s :] = attention_mask[i, s:]
        return teacher_ids, teacher_mask

    # ── Remote model dispatch helpers ──

    def _dispatch_forward(self, group, sync_condition, **kwargs):
        """Dispatch a batched forward call and optionally sync + empty cache."""
        ref = group.async_run_method_batch(method_name="forward", **kwargs)
        if sync_condition:
            ray.get(ref)
            ray.get(group.async_run_method(method_name="empty_cache"))
        return ref

    def _flatten_results(self, refs, duplicate_factor):
        """Gather ray refs and flatten results, deduplicating ring_attn/tp copies."""
        return list(itertools.chain.from_iterable(ray.get(refs)[::duplicate_factor]))

    @torch.no_grad()
    def make_experience(self, samples_list: List[Experience]) -> List[Experience]:
        """Turn samples into experience by calculating logprobs, values, rewards, and kl divergence."""
        start_time = time.time()
        logger.info(f"🚀 Starting experience making with {sum([len(s.sequences) for s in samples_list])} samples")

        args = self.strategy.args
        device = "cpu"
        duplicate_factor = args.ring_attn_size * args.ds_tensor_parallel_size
        dummy_ref = ray.put([[None]] * (len(samples_list) * duplicate_factor))

        # Extract tensors for batch processing
        sequences_list = [s.sequences for s in samples_list]
        attention_mask_list = [s.attention_mask for s in samples_list]
        action_mask_list = [s.action_mask for s in samples_list]
        forward_kwargs = dict(
            sequences=sequences_list, action_mask=action_mask_list, attention_mask=attention_mask_list
        )

        # ── Dispatch all model forward calls ──

        # Reward model
        use_reward_model = samples_list[0].rewards is None
        if use_reward_model:
            if self.reward_model_group is None:
                raise ValueError("reward_model_group is required when rewards are not precomputed")
            r_refs = self._dispatch_forward(
                self.reward_model_group,
                args.colocate_all_models,
                sequences=sequences_list,
                attention_mask=attention_mask_list,
                pad_sequence=[True] * len(samples_list),
            )
        else:
            r_refs = None

        # Actor model
        action_log_probs_ref = self._dispatch_forward(
            self.student_model_group,
            args.colocate_all_models or args.colocate_actor_ref,
            **forward_kwargs,
        )
        
        # Teacher model (answer-aware: teacher sees correct answer in system prompt)
        if self.teacher_model_group is not None:
            teacher_seq_list = []
            teacher_mask_list = []
            for samples in samples_list:
                t_seq, t_mask = self._build_teacher_sequences(samples)
                teacher_seq_list.append(t_seq)
                teacher_mask_list.append(t_mask)
            teacher_forward_kwargs = dict(
                sequences=teacher_seq_list,
                action_mask=action_mask_list,  # same action_mask (response positions)
                attention_mask=teacher_mask_list,
            )
            action_log_probs_teacher = self._dispatch_forward(
                self.teacher_model_group,
                args.colocate_all_models or args.colocate_actor_ref,
                **teacher_forward_kwargs,
            )
        else:
            action_log_probs_teacher = dummy_ref

        # Critic model
        if self.critic_model_group is not None:
            if args.colocate_critic_reward and r_refs is not None:
                ray.get(r_refs)
                ray.get(self.reward_model_group.async_run_method(method_name="empty_cache"))

            value_ref = self._dispatch_forward(
                self.critic_model_group,
                args.colocate_all_models or args.colocate_critic_reward,
                **forward_kwargs,
            )
        else:
            value_ref = dummy_ref

        # Reference model
        if self.initial_model_group is not None:
            base_action_log_probs_ref = self._dispatch_forward(
                self.initial_model_group,
                args.colocate_all_models or args.colocate_actor_ref,
                **forward_kwargs,
            )
        else:
            base_action_log_probs_ref = dummy_ref

        # ── Gather and flatten results ──

        teacher_log_probs_list = self._flatten_results(action_log_probs_teacher, duplicate_factor)
        
        
        action_log_probs_list = self._flatten_results(action_log_probs_ref, duplicate_factor)
        base_action_log_probs_list = self._flatten_results(base_action_log_probs_ref, duplicate_factor)
        value_list = self._flatten_results(value_ref, duplicate_factor)

        if use_reward_model:
            rewards_list = self._flatten_results(r_refs, duplicate_factor)
            for i, samples in enumerate(samples_list):
                samples.rewards = rewards_list[i]
                samples.info["reward"] = rewards_list[i]

        assert (
            len(samples_list) == len(action_log_probs_list) == len(base_action_log_probs_list) == len(value_list)
        ), f"len(samples_list): {len(samples_list)}, len(action_log_probs_list): {len(action_log_probs_list)}, len(base_action_log_probs_list): {len(base_action_log_probs_list)}, len(value_list): {len(value_list)}"

        # ── Compute KL and attach results to experiences ──

        for i, (samples, action_log_probs, base_action_log_probs, value, teacher_log_probs) in enumerate(
            zip(samples_list, action_log_probs_list, base_action_log_probs_list, value_list, teacher_log_probs_list)
        ):
            if (self.initial_model_group is not None) and (not args.use_kl_loss):
                kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.strategy.args.kl_estimator,
                )
                logprobs_diff = action_log_probs.float() - base_action_log_probs.float()
            else:
                kl = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)
                logprobs_diff = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)
            kl_mean = masked_mean(kl, samples.action_mask, dim=-1)
            logprobs_diff_mean = masked_mean(logprobs_diff, samples.action_mask, dim=-1)

            if not args.use_kl_loss:
                base_action_log_probs = None

            # Update experience with new information
            samples.action_log_probs = action_log_probs
            samples.base_action_log_probs = base_action_log_probs
            samples.values = value
            samples.kl = kl
            samples.info["kl"] = kl_mean
            samples.info["logprobs_diff"] = logprobs_diff_mean

            # Teacher KD
            if teacher_log_probs is not None:
                topk_vals, topk_ids = teacher_log_probs
                samples.teacher_topk_logprobs = topk_vals
                samples.teacher_topk_ids = topk_ids

        end_time = time.time()
        duration = end_time - start_time
        time_str = str(timedelta(seconds=duration)).split(".")[0]
        logger.info(f"✨ Experience making completed in {time_str}")
        return samples_list

    # ── Advantage and return computation ──

    @torch.no_grad()
    def compute_advantages_and_returns(self, experiences: List[Experience]) -> List[Experience]:
        """Compute shaped rewards, advantages, and returns for a batch of experiences."""
        args = self.strategy.args

        # ── Length penalties (DAPO overlong / ProRL stop properly) ──
        apply_length_penalties(experiences, args)

        # ── Reward shaping (baseline subtraction) ──
        exp_len = [len(experience.index) for experience in experiences]
        indices = torch.tensor(list(itertools.chain.from_iterable(experience.index for experience in experiences)))
        raw_rewards = torch.cat([experience.rewards for experience in experiences], dim=0)
        rewards = torch.empty_like(raw_rewards)
        rewards[indices] = raw_rewards  # sorted by original prompt order

        rewards = rewards.reshape(-1, args.n_samples_per_prompt)

        if args.n_samples_per_prompt > 1:
            group_reward_stds = (
                rewards.std(-1, keepdim=True).repeat(1, args.n_samples_per_prompt).reshape(-1)[indices].split(exp_len)
            )
            for experience, group_reward_std in zip(experiences, group_reward_stds):
                experience.info["group_reward_std"] = group_reward_std

        if args.advantage_estimator == "rloo":
            baseline = (rewards.sum(-1, keepdim=True) - rewards) / (args.n_samples_per_prompt - 1)
            rewards = rewards - baseline
        elif args.advantage_estimator in ["reinforce_baseline", "dr_grpo"]:
            rewards = rewards - rewards.mean(-1, keepdim=True)
        elif args.advantage_estimator == "group_norm":
            rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)

        rewards = rewards.reshape(-1)[indices].split(exp_len)

        # ── Per-token advantages and returns ──
        for experience, reward in zip(experiences, rewards):
            reward = compute_reward(
                reward,
                self.kl_ctl.value,
                experience.kl,
                action_mask=experience.action_mask,
                reward_clip_range=args.reward_clip_range,
            )

            if self.advantage_estimator == "gae":
                experience.advantages, experience.returns = self.get_advantages_and_returns(
                    experience.values,
                    reward,
                    experience.action_mask,
                    args.gamma,
                    args.lambd,
                )
            elif self.advantage_estimator in ["reinforce", "rloo", "reinforce_baseline", "group_norm", "dr_grpo"]:
                if args.gamma != 1.0 and self.advantage_estimator in [
                    "rloo",
                    "reinforce_baseline",
                    "group_norm",
                    "dr_grpo",
                ]:
                    logger.warning("gamma is set to 1.0 for rloo, reinforce_baseline, and group_norm")
                    args.gamma = 1.0

                experience.returns = self.get_cumulative_returns(
                    reward,
                    experience.action_mask,
                    args.gamma,
                )
                experience.advantages = experience.returns.clone()
            else:
                raise Exception(f"Unkown advantage_estimator {self.advantage_estimator}")

            experience.info["return"] = reward.sum(dim=-1)
            experience.kl = None

        # ── Normalize advantages across all experiences ──
        if args.advantage_estimator in ["gae", "reinforce", "reinforce_baseline"]:
            all_advantages = torch.cat([exp.advantages.flatten() for exp in experiences], dim=0).float()
            all_action_masks = torch.cat([exp.action_mask.flatten() for exp in experiences], dim=0)
            num_actions = all_action_masks.sum()

            mean = (all_advantages * all_action_masks).sum() / num_actions
            if not args.no_advantage_std_norm:
                var = ((all_advantages - mean).pow(2) * all_action_masks).sum() / num_actions
                rstd = var.clamp(min=1e-8).rsqrt()
            else:
                rstd = 1

            for exp in experiences:
                exp.advantages = (exp.advantages - mean) * rstd

        return experiences

    @torch.no_grad()
    def get_advantages_and_returns(
        self,
        values: torch.Tensor,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
        lambd: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Function that computes advantages and returns from rewards and values.
        Calculated as in the original PPO paper: https://arxiv.org/abs/1707.06347
        Note that rewards may include a KL divergence loss term.

        Advantages looks like this:
        Adv1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
              - V1 + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Returns looks like this:
        Ret1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
                   + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Input:
        - values: Tensor of shape (batch_size, response_size)
        - rewards: Tensor of shape (batch_size, response_size)

        Output:
        - advantages: Tensor of shape (batch_size, response_size)
        - returns: Tensor of shape (batch_size, response_size)
        """
        lastgaelam = 0
        advantages_reversed = []
        response_length = rewards.size(1)

        # Mask invalid responses
        if action_mask is not None:
            values = action_mask * values
            rewards = action_mask * rewards

        for t in reversed(range(response_length)):
            nextvalues = values[:, t + 1] if t < response_length - 1 else 0.0
            delta = rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lambd * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values
        return advantages.detach(), returns

    @torch.no_grad()
    def get_cumulative_returns(
        self,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Function that computes advantages and returns from rewards using REINFORCE.
        REINFORCE uses cumulative returns without the GAE (Generalized Advantage Estimation).

        Input:
        - rewards: Tensor of shape (batch_size, response_size)
        - action_mask: Tensor of shape (batch_size, response_size), binary mask
        - gamma: discount factor

        Output:
        - returns: Tensor of shape (batch_size, response_size)
        """
        response_length = rewards.size(1)
        returns = torch.zeros_like(rewards)
        cumulative_return = torch.zeros(rewards.size(0), device=rewards.device)

        # Mask invalid responses if action_mask is provided
        if action_mask is not None:
            rewards = action_mask * rewards

        # Calculate returns by accumulating discounted rewards
        for t in reversed(range(response_length)):
            cumulative_return = rewards[:, t] + gamma * cumulative_return
            returns[:, t] = cumulative_return

        return returns
