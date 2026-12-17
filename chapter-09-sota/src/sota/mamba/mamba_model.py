"""
Modelo Mamba completo: múltiplos blocos Mamba com embeddings e saída.
"""

import torch
import torch.nn as nn
from .mamba_block import MambaConfig, MambaBlock


class MambaModel(nn.Module):
    """
    Modelo Mamba completo.

    Args:
        config: configuração do Mamba.
        vocab_size: tamanho do vocabulário.
        num_layers: número de blocos Mamba.
    """

    def __init__(
        self,
        config: MambaConfig,
        vocab_size: int,
        num_layers: int = 2,
    ):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.num_layers = num_layers

        # Embedding de tokens
        self.embeddings = nn.Embedding(vocab_size, config.d_model)

        # Blocos Mamba
        self.layers = nn.ModuleList(
            [MambaBlock(config) for _ in range(num_layers)]
        )

        # Normalização final
        self.norm_f = nn.LayerNorm(config.d_model)

        # Projeção de saída para vocabulário
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)

        # Peso compartilhado entre embeddings e lm_head
        self.lm_head.weight = self.embeddings.weight

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor = None
    ):
        """
        Args:
            input_ids: IDs de tokens (batch_size, seq_len)
            targets: IDs alvo para cálculo de loss (batch_size, seq_len)

        Returns:
            logits: (batch_size, seq_len, vocab_size)
            loss: valor de perda se targets fornecidos
        """
        x = self.embeddings(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.vocab_size), targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = None,
    ):
        """
        Gera texto autoregressivamente.

        Args:
            input_ids: IDs iniciais (1, seq_len)
            max_new_tokens: número máximo de tokens novos
            temperature: temperatura de amostragem
            top_k: amostragem top-k (opcional)

        Returns:
            generated: IDs gerados (1, seq_len + max_new_tokens)
        """
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # Pegar apenas o último token para predição
            logits, _ = self.forward(generated[:, -1:])
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                # Top-k filtering
                top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
                logits = torch.full_like(logits, float("-inf"))
                logits.scatter_(1, top_k_indices, top_k_logits)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)

        return generated