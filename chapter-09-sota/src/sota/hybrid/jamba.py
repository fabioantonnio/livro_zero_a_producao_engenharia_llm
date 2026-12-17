"""
Bloco Híbrido Mamba + Transformer (estilo Jamba).

Combina camadas Mamba (contexto longo) com camadas de atenção (qualidade).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..mamba.mamba_block import MambaConfig, MambaBlock


class HybridBlock(nn.Module):
    """
    Bloco híbrido: alternância entre camada Mamba e camada de atenção.

    Args:
        d_model: dimensão do modelo.
        d_state: dimensão do estado SSM.
        d_conv: tamanho do kernel Conv1D.
        expand: fator de expansão.
        dt_rank: rank de dt.
        n_heads: número de cabeças de atenção.
        use_mamba: se True, usa Mamba; se False, usa Attention.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 32,
        n_heads: int = 8,
        use_mamba: bool = True,
    ):
        super().__init__()
        self.use_mamba = use_mamba
        self.d_model = d_model

        if use_mamba:
            config = MambaConfig(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dt_rank=dt_rank,
            )
            self.block = MambaBlock(config)
        else:
            # Camada de atenção padrão
            self.attention = nn.MultiheadAttention(
                d_model, n_heads, batch_first=True
            )
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor de entrada (batch_size, seq_len, d_model)

        Returns:
            tensor de saída (batch_size, seq_len, d_model)
        """
        if self.use_mamba:
            return self.block(x)
        else:
            # Atenção padrão com resíduo
            attn_out, _ = self.attention(x, x, x)
            x = self.norm1(x + attn_out)
            ff_out = self.ff(x)
            x = self.norm2(x + ff_out)
            return x


class HybridModel(nn.Module):
    """
    Modelo híbrido Mamba + Transformer.

    Args:
        vocab_size: tamanho do vocabulário.
        d_model: dimensão do modelo.
        num_layers: número de blocos.
        mamba_layers: índices das camadas Mamba (resto é atenção).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        num_layers: int = 6,
        mamba_layers: list = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        if mamba_layers is None:
            # Alternar Mamba e Atenção
            mamba_layers = [i for i in range(num_layers) if i % 2 == 0]

        self.embeddings = nn.Embedding(vocab_size, d_model)

        self.layers = nn.ModuleList(
            [
                HybridBlock(
                    d_model=d_model,
                    use_mamba=(i in mamba_layers),
                )
                for i in range(num_layers)
            ]
        )

        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.weight

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor = None
    ):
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