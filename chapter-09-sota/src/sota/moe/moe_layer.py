"""
Camada MoE completa: Router + Experts.

Combina o roteamento com a execução dos experts selecionados.
"""

import torch
import torch.nn as nn
from .router import MoERouter
from .expert import ExpertLayer


class MoELayer(nn.Module):
    """
    Camada Mixture of Experts.

    Args:
        d_model: dimensão do modelo.
        num_experts: número total de experts.
        top_k: número de experts selecionados por entrada.
        d_ff: dimensão intermediária da FFN.
        dropout: taxa de dropout.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        d_ff: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_ff = d_ff or 4 * d_model

        self.router = MoERouter(d_model, num_experts, top_k)
        self.experts = ExpertLayer(num_experts, d_model, self.d_ff, dropout)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: tensor de entrada (batch_size, seq_len, d_model)

        Returns:
            output: saída da camada MoE (batch_size, seq_len, d_model)
            router_logits: logits do router para loss de balanceamento
        """
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)  # (batch_size * seq_len, d_model)

        # Router: seleciona top-k experts
        top_k_indices, top_k_weights, router_logits = self.router(x_flat)

        # Executar experts selecionados
        expert_outputs = self.experts(x_flat, top_k_indices)

        # Combinar outputs com pesos do router
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_idx = top_k_indices[:, k]  # (batch_size * seq_len,)
            weight = top_k_weights[:, k]  # (batch_size * seq_len,)
            for i in range(batch_size * seq_len):
                output[i] += weight[i] * expert_outputs[i, expert_idx[i].item()]

        output = output.view(batch_size, seq_len, d_model)
        return output, router_logits

    def get_load_balancing_loss(self, router_logits: torch.Tensor, top_k_indices: torch.Tensor) -> torch.Tensor:
        """
        Retorna a loss de balanceamento do router.
        """
        return self.router.load_balancing_loss(router_logits, top_k_indices)