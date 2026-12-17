"""
IPO, KTO, ORPO, SimPO - Variantes de Preference Optimization
"""

import torch.nn.functional as F
from typing import Dict


# ---------------------------------------------------------
# IPO (Identity Preference Optimization) - Azar et al., 2023
# ---------------------------------------------------------
def ipo_loss(policy_chosen_logps, policy_rejected_logps,
             ref_chosen_logps, ref_rejected_logps, beta: float = 0.1):
    """
    IPO Loss: (logits - 1/(2β))²
    Evita overfitting do sigmoid saturado
    """
    policy_chosen_logratios = policy_chosen_logps - ref_chosen_logps
    policy_rejected_logratios = policy_rejected_logps - ref_rejected_logps

    logits = policy_chosen_logratios - policy_rejected_logratios
    target = 1 / (2 * beta)

    losses = (logits - target) ** 2
    return losses.mean()


# ---------------------------------------------------------
# KTO (Kahneman-Tversky Optimization) - Ethayarajh et al., 2024
# ---------------------------------------------------------
def kto_loss(policy_logps, ref_logps, labels: torch.Tensor,
             beta: float = 0.1, alpha: float = 1.0):
    """
    KTO: Kahneman-Tversky Optimization
    Usa feedback binário (desirable/undesirable) em vez de pares
    labels: 1 = desirable, 0 = undesirable
    """
    logratios = policy_logps - ref_logps

    # Utility function (Kahneman-Tversky value function)
    def utility(x):
        return torch.where(x >= 0, x, alpha * x)  # α > 1 para loss aversion

    # KTO loss
    desirable = (labels == 1).float()
    undesirable = (labels == 0).float()

    loss = -(
        desirable * F.logsigmoid(beta * logratios) +
        undesirable * F.logsigmoid(-beta * logratios)
    )

    return loss.mean()


# ---------------------------------------------------------
# ORPO (Odds Ratio Preference Optimization) - Hong et al., 2024
# ---------------------------------------------------------
def orpo_loss(policy_chosen_logps, policy_rejected_logps,
              ref_chosen_logps, ref_rejected_logps,
              beta: float = 0.1, alpha: float = 1.0):
    """
    ORPO: Odds Ratio Preference Optimization
    Combina SFT loss + ORPO loss em um passo
    """
    # SFT loss (standard cross-entropy on chosen)
    sft_loss = -policy_chosen_logps.mean()

    # ORPO loss
    policy_chosen_odds = policy_chosen_logps - ref_chosen_logps
    policy_rejected_odds = policy_rejected_logps - ref_rejected_logps

    log_odds_ratio = policy_chosen_odds - policy_rejected_odds

    orpo_loss = -F.logsigmoid(beta * log_odds_ratio)

    total_loss = sft_loss + alpha * orpo_loss.mean()
    return total_loss


# ---------------------------------------------------------
# SimPO (Simple Preference Optimization) - Meng et al., 2024
# ---------------------------------------------------------
def simpo_loss(policy_chosen_logps, policy_rejected_logps,
               ref_chosen_logps, ref_rejected_logps,
               beta: float = 0.1, gamma: float = 1.0):
    """
    SimPO: Length-normalized preference optimization
    Normaliza logprobs por comprimento da resposta
    """
    # Length normalization placeholder
    # Em produção, você precisaria dos comprimentos das respostas
    # para normalizar os logprobs por número de tokens

    logits = policy_chosen_logps - policy_rejected_logps - ref_chosen_logps + ref_rejected_logps
    logits = beta * logits - gamma

    losses = -F.logsigmoid(logits)
    return losses.mean()
