"""
Reward Model: Bradley-Terry, Preference Data, Calibration
"""

from dataclasses import dataclass
from typing import List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import random


@dataclass
class PreferenceExample:
    prompt: str
    chosen: str      # Resposta preferida
    rejected: str    # Resposta rejeitada
    metadata: Dict = None


# ---------------------------------------------------------
# REWARD MODEL ARCHITECTURE
# ---------------------------------------------------------
class RewardModel(nn.Module):
    def __init__(self, base_model, hidden_size: int = None):
        super().__init__()
        self.base_model = base_model
        hidden_size = hidden_size or base_model.config.hidden_size

        # Head de regressão (single scalar output)
        self.reward_head = nn.Linear(hidden_size, 1, bias=False)

        # Inicialização
        nn.init.normal_(self.reward_head.weight, std=0.01)

    def forward(self, input_ids, attention_mask=None):
        # Forward do base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # Último hidden state do último token (ou pool)
        last_hidden = outputs.hidden_states[-1]  # (B, L, H)

        # Pool: último token não-padding
        if attention_mask is not None:
            last_idx = attention_mask.sum(dim=1) - 1  # (B,)
            batch_indices = torch.arange(last_idx.size(0), device=last_hidden.device)
            pooled = last_hidden[batch_indices, last_idx]  # (B, H)
        else:
            pooled = last_hidden[:, -1]  # (B, H)

        # Reward score
        reward = self.reward_head(pooled).squeeze(-1)  # (B,)
        return reward


# ---------------------------------------------------------
# BRADLEY-TERRY LOSS (Pairwise)
# ---------------------------------------------------------
def bradley_terry_loss(chosen_rewards: torch.Tensor,
                       rejected_rewards: torch.Tensor,
                       margin: float = 0.0) -> torch.Tensor:
    """
    L = -log(sigmoid(r_chosen - r_rejected - margin))
    """
    diff = chosen_rewards - rejected_rewards - margin
    loss = -F.logsigmoid(diff).mean()
    return loss


def reward_model_loss(model, batch: Dict) -> torch.Tensor:
    """
    batch: {
        'chosen_input_ids': (B, L),
        'chosen_attention_mask': (B, L),
        'rejected_input_ids': (B, L),
        'rejected_attention_mask': (B, L),
    }
    """
    chosen_rewards = model(
        batch['chosen_input_ids'],
        batch['chosen_attention_mask']
    )
    rejected_rewards = model(
        batch['rejected_input_ids'],
        batch['rejected_attention_mask']
    )

    loss = bradley_terry_loss(chosen_rewards, rejected_rewards)

    # Accuracy (para logging)
    accuracy = (chosen_rewards > rejected_rewards).float().mean()

    return loss, accuracy


# ---------------------------------------------------------
# MARGIN LOSS (Alternativa)
# ---------------------------------------------------------
def margin_loss(chosen_rewards, rejected_rewards, margin: float = 0.1):
    """
    L = max(0, margin - (r_chosen - r_rejected))
    """
    diff = chosen_rewards - rejected_rewards
    loss = F.relu(margin - diff).mean()
    return loss


# ---------------------------------------------------------
# CALIBRAÇÃO DO REWARD MODEL
# ---------------------------------------------------------
class RewardModelCalibrator:
    """Calibra RM para probabilidades bem-comportadas"""

    def __init__(self, reward_model):
        self.rm = reward_model
        self.temperature = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None):
        raw_reward = self.rm(input_ids, attention_mask)
        # Temperature scaling + bias
        calibrated = (raw_reward - self.bias) / (self.temperature + 1e-8)
        return calibrated

    def calibrate(self, validation_data: List[Dict], lr: float = 1e-3, steps: int = 100):
        """Treina temperature + bias em validation set"""
        optimizer = torch.optim.Adam([self.temperature, self.bias], lr=lr)

        for step in range(steps):
            # Sample batch
            batch = random.sample(validation_data, 32)

            chosen_rewards = self.forward(batch['chosen_input_ids'], batch['chosen_attention_mask'])
            rejected_rewards = self.forward(batch['rejected_input_ids'], batch['rejected_attention_mask'])

            # Binary cross-entropy: chosen should be > rejected
            logits = chosen_rewards - rejected_rewards
            targets = torch.ones_like(logits)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return self.temperature.item(), self.bias.item()


# ---------------------------------------------------------
# ENSEMBLE DE REWARD MODELS (Robustez)
# ---------------------------------------------------------
class EnsembleRewardModel(nn.Module):
    def __init__(self, models: List[nn.Module], weights: List[float] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = weights or [1.0 / len(models)] * len(models)

    def forward(self, input_ids, attention_mask=None):
        rewards = []
        for model in self.models:
            r = model(input_ids, attention_mask)
            rewards.append(r)

        # Weighted average
        stacked = torch.stack(rewards, dim=0)  # (N_models, B)
        weights = torch.tensor(self.weights, device=stacked.device).view(-1, 1)
        return (stacked * weights).sum(dim=0)
