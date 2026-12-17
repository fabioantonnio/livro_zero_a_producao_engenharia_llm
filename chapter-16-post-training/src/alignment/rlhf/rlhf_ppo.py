"""
RLHF com PPO: GAE, KL Penalty, Reward Hacking Prevention
"""

import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import Dict, List, Tuple
import torch.nn.functional as F


@dataclass
class PPOConfig:
    # PPO hyperparameters
    clip_ratio: float = 0.2
    value_clip_ratio: float = 0.2
    kl_coef: float = 0.05          # KL penalty coefficient
    target_kl: float = 0.1         # Target KL divergence
    gamma: float = 1.0             # Discount factor
    gae_lambda: float = 0.95       # GAE lambda
    entropy_coef: float = 0.01     # Entropy bonus
    value_coef: float = 0.5        # Value loss coefficient

    # Training
    ppo_epochs: int = 4
    mini_batch_size: int = 32
    max_grad_norm: float = 1.0
    learning_rate: float = 1e-6

    # Reward normalization
    reward_norm: bool = True
    reward_clip: float = 10.0


class PPOTrainer:
    def __init__(self, policy_model, ref_model, reward_model,
                 tokenizer, config: PPOConfig):
        self.policy = policy_model
        self.ref_model = ref_model  # Frozen reference
        self.reward_model = reward_model
        self.tokenizer = tokenizer
        self.config = config

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

        # Value head (pode ser compartilhado ou separado)
        self.value_head = nn.Linear(config.hidden_size, 1)

    def generate_rollouts(self, prompts: List[str], max_new_tokens: int = 512) -> Dict:
        """Gera rollouts com policy atual"""
        self.policy.eval()

        # Tokenize prompts
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)

        with torch.no_grad():
            outputs = self.policy.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
                output_logits=True,
            )

        sequences = outputs.sequences  # (B, L_prompt + L_gen)
        logits = outputs.logits  # Tuple of (B, V) per step

        # Compute logprobs
        logprobs = self._compute_logprobs(logits, sequences)

        # Split prompt / generation
        prompt_len = self.tokenizer(prompts[0], return_tensors="pt").input_ids.shape[1]
        prompt_ids = sequences[:, :prompt_len]
        gen_ids = sequences[:, prompt_len:]

        # Compute rewards for the rollouts
        with torch.no_grad():
            reward_scores = self.reward_model(
                sequences,
                attention_mask=torch.ones_like(sequences)
            )

        return {
            'sequences': sequences,
            'prompt_ids': prompt_ids,
            'generation_ids': gen_ids,
            'logprobs': logprobs,
            'prompt_len': prompt_len,
            'rewards': reward_scores,
        }

    def _compute_logprobs(self, logits, sequences) -> torch.Tensor:
        """Computa log probabilities das sequências geradas"""
        logprobs = []
        for i, step_logits in enumerate(logits):
            step_probs = F.log_softmax(step_logits, dim=-1)
            token_ids = sequences[:, i + 1]
            step_logprob = step_probs.gather(1, token_ids.unsqueeze(-1)).squeeze(-1)
            logprobs.append(step_logprob)
        return torch.stack(logprobs, dim=1)  # (B, L_gen)

    def compute_rewards(self, rollouts: Dict) -> Dict:
        """Calcula rewards: RM + KL penalty"""
        # Reward model score
        reward_scores = self.reward_model(
            rollouts['sequences'],
            attention_mask=torch.ones_like(rollouts['sequences'])
        )

        # KL penalty vs reference model
        with torch.no_grad():
            ref_logprobs = self._get_ref_logprobs(rollouts['sequences'])

        policy_logprobs = rollouts['logprobs']
        kl_div = (policy_logprobs - ref_logprobs).sum(dim=-1)  # Per sequence

        # Total reward = RM - kl_coef * KL
        total_rewards = reward_scores - self.config.kl_coef * kl_div

        return {
            'reward_scores': reward_scores,
            'kl_div': kl_div,
            'total_rewards': total_rewards,
        }

    def _get_ref_logprobs(self, sequences: torch.Tensor) -> torch.Tensor:
        """Computa logprobs do modelo de referência"""
        self.ref_model.eval()
        with torch.no_grad():
            outputs = self.ref_model(sequences)
            logits = outputs.logits
            log_probs = F.log_softmax(logits, dim=-1)
            # Shift: predict next token
            shift_logits = log_probs[..., :-1, :].contiguous()
            shift_labels = sequences[..., 1:].contiguous()
            token_logprobs = shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
            return token_logprobs.sum(dim=-1)

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                    dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generalized Advantage Estimation (GAE)"""
        advantages = torch.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t + 1 < len(values) else 0
            delta = rewards[t] + self.config.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values[:-1]
        return advantages, returns


# ---------------------------------------------------------
# DEBUGGING RLHF: Reward Hacking, KL Collapse
# ---------------------------------------------------------
class RLHFMonitor:
    def __init__(self, reward_model, tokenizer):
        self.rm = reward_model
        self.tokenizer = tokenizer

    def check_reward_hacking(self, policy_model, prompts: List[str]) -> Dict:
        """Detecta reward hacking comparando RM score vs human eval"""
        import numpy as np

        # Gera amostras
        generations = self._generate(policy_model, prompts)

        # RM scores
        rm_scores = self._get_rm_scores(generations)

        # Heurísticas de hacking
        lengths = [len(g.split()) for g in generations]
        avg_len = sum(lengths) / len(lengths)

        # Correlação length-reward
        length_reward_corr = np.corrcoef(lengths, rm_scores)[0, 1]

        # Repetição
        rep_ratio = self._check_repetition(generations)

        return {
            'mean_reward': float(np.mean(rm_scores)),
            'avg_length': float(avg_len),
            'length_reward_correlation': float(length_reward_corr),
            'repetition_ratio': float(rep_ratio),
            'hacking_suspected': bool(length_reward_corr > 0.7 or rep_ratio > 0.3),
        }

    def _generate(self, policy_model, prompts: List[str]) -> List[str]:
        """Gera respostas para os prompts"""
        generations = []
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                outputs = policy_model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                )
            gen = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generations.append(gen)
        return generations

    def _get_rm_scores(self, generations: List[str]) -> List[float]:
        """Obtém scores do RM para gerações"""
        import numpy as np
        scores = []
        for gen in generations:
            inputs = self.tokenizer(gen, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                score = self.rm(inputs['input_ids'], inputs['attention_mask'])
            scores.append(float(score.item()))
        return scores

    def _check_repetition(self, texts: List[str]) -> float:
        """Verifica repetição de palavras nos textos"""
        import numpy as np
        ratios = []
        for t in texts:
            words = t.split()
            if len(words) < 10:
                continue
            unique = len(set(words))
            ratios.append(1 - unique / len(words))
        return float(np.mean(ratios)) if ratios else 0.0

    def adaptive_kl_control(self, current_kl: float, target_kl: float = 0.1) -> float:
        """Ajusta kl_coef dinamicamente"""
        if current_kl > 1.5 * target_kl:
            return 2.0  # Aumentar penalty
        elif current_kl < 0.5 * target_kl:
            return 0.5  # Diminuir penalty
        return 1.0
