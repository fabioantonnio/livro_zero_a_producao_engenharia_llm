"""
DPO (Direct Preference Optimization) - Implementação Completa
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict


@dataclass
class DPOConfig:
    beta: float = 0.1              # Temperature (controla força da preferência)
    label_smoothing: float = 0.0   # Label smoothing
    loss_type: str = "sigmoid"     # sigmoid, hinge, ipo, kto
    reference_free: bool = False   # Se True, não usa reference model


class DPOTrainer:
    def __init__(self, policy_model, ref_model, tokenizer, config: DPOConfig):
        self.policy = policy_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=5e-7, weight_decay=0.01
        )

    def dpo_loss(self, policy_chosen_logps: torch.Tensor,
                 policy_rejected_logps: torch.Tensor,
                 ref_chosen_logps: torch.Tensor,
                 ref_rejected_logps: torch.Tensor) -> torch.Tensor:
        """
        DPO Loss Function
        """
        # Log ratios
        policy_chosen_logratios = policy_chosen_logps - ref_chosen_logps
        policy_rejected_logratios = policy_rejected_logps - ref_rejected_logps

        # Logits: β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x))
        logits = self.config.beta * (policy_chosen_logratios - policy_rejected_logratios)

        # Loss
        if self.config.loss_type == "sigmoid":
            losses = -F.logsigmoid(logits)
        elif self.config.loss_type == "hinge":
            losses = torch.relu(1 - logits)
        elif self.config.loss_type == "ipo":
            # IPO: (logits - 1/(2β))^2
            losses = (logits - 1/(2*self.config.beta)) ** 2
        elif self.config.loss_type == "kto":
            # KTO: Kahneman-Tversky Optimization
            losses = self._kto_loss(logits)
        else:
            raise ValueError(f"Unknown loss type: {self.config.loss_type}")

        # Label smoothing
        if self.config.label_smoothing > 0:
            losses = (1 - self.config.label_smoothing) * losses + \
                     self.config.label_smoothing * (-F.logsigmoid(-logits))

        return losses.mean()

    def _kto_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """KTO Loss (Kahneman-Tversky Optimization)"""
        # KTO uses asymmetric loss for chosen vs rejected
        # Simplified version
        chosen_loss = -F.logsigmoid(logits)
        rejected_loss = -F.logsigmoid(-logits)
        return (chosen_loss + rejected_loss) / 2

    def compute_logprobs(self, model, input_ids, attention_mask, labels):
        """Computa logprobs dos tokens de resposta (assistant only)"""
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, L, V)

        # Shift para next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Log softmax
        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Gather logprobs dos labels
        label_logprobs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Mask padding
        mask = (labels != -100)[..., 1:].float()
        label_logprobs = label_logprobs * mask

        # Soma logprobs dos tokens válidos
        logprobs = label_logprobs.sum(dim=-1) / (mask.sum(dim=-1) + 1e-8)

        return logprobs

    def training_step(self, batch: Dict) -> Dict:
        """
        batch: {
            'chosen_input_ids', 'chosen_attention_mask', 'chosen_labels',
            'rejected_input_ids', 'rejected_attention_mask', 'rejected_labels'
        }
        """
        # Policy logprobs
        policy_chosen_logps = self.compute_logprobs(
            self.policy, batch['chosen_input_ids'],
            batch['chosen_attention_mask'], batch['chosen_labels']
        )
        policy_rejected_logps = self.compute_logprobs(
            self.policy, batch['rejected_input_ids'],
            batch['rejected_attention_mask'], batch['rejected_labels']
        )

        # Reference logprobs (no grad)
        with torch.no_grad():
            ref_chosen_logps = self.compute_logprobs(
                self.ref_model, batch['chosen_input_ids'],
                batch['chosen_attention_mask'], batch['chosen_labels']
            )
            ref_rejected_logps = self.compute_logprobs(
                self.ref_model, batch['rejected_input_ids'],
                batch['rejected_attention_mask'], batch['rejected_labels']
            )

        loss = self.dpo_loss(
            policy_chosen_logps, policy_rejected_logps,
            ref_chosen_logps, ref_rejected_logps
        )

        # Metrics
        chosen_rewards = (policy_chosen_logps - ref_chosen_logps).detach()
        rejected_rewards = (policy_rejected_logps - ref_rejected_logps).detach()
        reward_accuracies = (chosen_rewards > rejected_rewards).float().mean()
        reward_margins = (chosen_rewards - rejected_rewards).mean()

        return {
            'loss': loss,
            'reward_accuracy': reward_accuracies.item(),
            'reward_margin': reward_margins.item(),
            'chosen_reward': chosen_rewards.mean().item(),
            'rejected_reward': rejected_rewards.mean().item(),
        }
