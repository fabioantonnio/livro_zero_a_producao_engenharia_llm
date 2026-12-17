"""
Router/Gate para Mixture of Experts (MoE).

Responsabilidade: decidir quais experts devem processar cada entrada
usando um mecanismo de softmax sobre scores calculados por uma camada linear.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoERouter(nn.Module):
    """
    Router que calcula scores para cada expert e seleciona os top-k.

    Args:
        d_model: dimensão do modelo (entrada).
        num_experts: número total de experts disponíveis.
        top_k: número de experts selecionados por entrada (default=2).
    """

    def __init__(self, d_model: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # Camada linear que mapeia a entrada para scores de cada expert
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: tensor de entrada (batch_size, seq_len, d_model)

        Returns:
            top_k_indices: índices dos experts selecionados (batch_size, seq_len, top_k)
            top_k_weights: pesos normalizados dos experts (batch_size, seq_len, top_k)
            router_logits: logits brutos antes do softmax (batch_size, seq_len, num_experts)
        """
        # Logits para cada expert: (batch_size, seq_len, num_experts)
        router_logits = self.gate(x)

        # Converter logits em probabilidades com softmax
        router_probs = F.softmax(router_logits, dim=-1)

        # Selecionar os top-k experts com maior probabilidade
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )

        # Normalizar pesos dos top-k para somarem 1
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        return top_k_indices, top_k_weights, router_logits

    def load_balancing_loss(self, router_logits: torch.Tensor, top_k_indices: torch.Tensor) -> torch.Tensor:
        """
        Calcula loss de balanceamento de carga para evitar que o router
        favoreça apenas alguns experts.

        Args:
            router_logits: logits brutos do router (batch_size, seq_len, num_experts)
            top_k_indices: índices dos experts selecionados (batch_size, seq_len, top_k)

        Returns:
            loss de balanceamento (escalar)
        """
        batch_size, seq_len, _ = router_logits.shape

        # Contar quantas vezes cada expert foi selecionado
        expert_counts = torch.zeros(self.num_experts, device=router_logits.device)
        for k in range(self.top_k):
            expert_counts += torch.bincount(
                top_k_indices[:, :, k].flatten(),
                minlength=self.num_experts
            )

        # Proporção de tokens atribuídos a cada expert
        expert_props = expert_counts / expert_counts.sum()

        # Probabilidade média de cada expert ser selecionado (dos logits)
        router_probs = F.softmax(router_logits, dim=-1)
        mean_router_probs = router_probs.mean(dim=(0, 1))

        # Loss = número_de_experts * soma(mean_router_probs * expert_props)
        # Isso penaliza quando alguns experts têm alta probabilidade mas são pouco selecionados
        # ou vice-versa
        loss = self.num_experts * torch.sum(mean_router_probs * expert_props)

        return loss