"""
Expert individual para Mixture of Experts (MoE).

Cada expert é uma rede Feed-Forward Network (FFN) idêntica à usada em
Transformers padrão, mas processada apenas quando selecionada pelo router.
"""

import torch
import torch.nn as nn


class Expert(nn.Module):
    """
    Expert individual: uma camada Feed-Forward com duas lineares e ativação.

    Args:
        d_model: dimensão do modelo (entrada e saída).
        d_ff: dimensão intermediária (hidden dimension da FFN).
        dropout: taxa de dropout (default=0.1).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor de entrada (batch_size, d_model)

        Returns:
            tensor de saída (batch_size, d_model)
        """
        x = self.w1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.w2(x)
        return x


class ExpertLayer(nn.ModuleList):
    """
    Camada de experts: uma lista de Expert individuais.

    Args:
        num_experts: número de experts na camada.
        d_model: dimensão do modelo.
        d_ff: dimensão intermediária.
        dropout: taxa de dropout.
    """

    def __init__(self, num_experts: int, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        for _ in range(num_experts):
            self.append(Expert(d_model, d_ff, dropout))

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        """
        Executa apenas os experts selecionados para cada entrada.

        Args:
            x: entrada (batch_size, d_model)
            expert_indices: índices dos experts por entrada (batch_size, top_k)

        Returns:
            saída agregada (batch_size, d_model)
        """
        batch_size = x.shape[0]
        top_k = expert_indices.shape[1]
        output = torch.zeros_like(x)

        for k in range(top_k):
            expert_idx = expert_indices[:, k]  # (batch_size,)
            for i in range(batch_size):
                expert = self[expert_idx[i].item()]
                output[i] += expert(x[i].unsqueeze(0)).squeeze(0)

        return output / top_k