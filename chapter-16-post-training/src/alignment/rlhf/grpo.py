"""
GRPO (Group Relative Policy Optimization) - DeepSeekMath
Sem value function, usa baseline do grupo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict


class GRPOTrainer:
    def __init__(self, policy_model, ref_model, reward_model, tokenizer, config):
        self.policy = policy_model
        self.ref_model = ref_model
        self.reward_model = reward_model
        self.tokenizer = tokenizer
        self.config = config

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=config.get('learning_rate', 1e-6)
        )

    def grpo_loss(self, prompts: List[str], num_generations: int = 8) -> Dict:
        """
        GRPO: Gera G respostas por prompt, usa média do grupo como baseline
        """
        B = len(prompts)
        G = num_generations

        # Repeat prompts G times
        repeated_prompts = [p for p in prompts for _ in range(G)]

        # Generate G responses per prompt
        rollouts = self.generate_rollouts(repeated_prompts)

        # Compute rewards
        rewards = self.reward_model(rollouts['sequences'])
        rewards = rewards.view(B, G)  # (B, G)

        # Group baseline: mean reward per prompt
        group_baseline = rewards.mean(dim=1, keepdim=True)  # (B, 1)
        advantages = rewards - group_baseline  # (B, G)

        # Normalize advantages within group
        adv_std = advantages.std(dim=1, keepdim=True) + 1e-8
        advantages = advantages / adv_std

        # Flatten for loss computation
        advantages = advantages.view(-1)

        # Get logprobs
        logprobs = self._get_logprobs(rollouts['sequences'])
        old_logprobs = logprobs.detach()

        # GRPO Loss (similar to PPO mas sem value function)
        # L = -E[min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)] + KL_penalty
        ratio = torch.exp(logprobs - old_logprobs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.config.get('clip_ratio', 0.2),
                            1 + self.config.get('clip_ratio', 0.2)) * advantages

        policy_loss = -torch.min(surr1, surr2).mean()

        # KL penalty vs reference
        with torch.no_grad():
            ref_logprobs = self._get_ref_logprobs(rollouts['sequences'])

        kl_div = (logprobs - ref_logprobs).sum(dim=-1)
        kl_loss = self.config.get('kl_coef', 0.05) * kl_div.mean()

        total_loss = policy_loss + kl_loss

        return {
            'loss': total_loss,
            'policy_loss': policy_loss.item(),
            'kl_loss': kl_loss.item(),
            'mean_reward': rollouts['rewards'].mean().item(),
        }

    def generate_rollouts(self, prompts: List[str]) -> Dict:
        """Gera rollouts com policy atual"""
        self.policy.eval()

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)

        with torch.no_grad():
            outputs = self.policy.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
                output_logits=True,
            )

        sequences = outputs.sequences
        logits = outputs.logits

        logprobs = self._compute_logprobs(logits, sequences)

        with torch.no_grad():
            reward_scores = self.reward_model(
                sequences,
                attention_mask=torch.ones_like(sequences)
            )

        return {
            'sequences': sequences,
            'logprobs': logprobs,
            'rewards': reward_scores,
        }

    def _compute_logprobs(self, logits, sequences) -> torch.Tensor:
        """Computa log probabilities das sequências"""
        logprobs = []
        for i, step_logits in enumerate(logits):
            step_probs = F.log_softmax(step_logits, dim=-1)
            token_ids = sequences[:, i + 1]
            step_logprob = step_probs.gather(1, token_ids.unsqueeze(-1)).squeeze(-1)
            logprobs.append(step_logprob)
        return torch.stack(logprobs, dim=1)

    def _get_ref_logprobs(self, sequences: torch.Tensor) -> torch.Tensor:
        """Computa logprobs do modelo de referência"""
        self.ref_model.eval()
        with torch.no_grad():
            outputs = self.ref_model(sequences)
            logits = outputs.logits
            log_probs = F.log_softmax(logits, dim=-1)
            shift_logits = log_probs[..., :-1, :].contiguous()
            shift_labels = sequences[..., 1:].contiguous()
            token_logprobs = shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
            return token_logprobs.sum(dim=-1)
