"""
Adapters: Bottleneck, Parallel, IA3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict
import math


class BottleneckAdapter(nn.Module):
    """
    Adapter classico: Down-projection -> Non-linearity -> Up-projection
    Inserido APOS sub-layer (attention/FFN) com residual
    """

    def __init__(
        self,
        hidden_size: int,
        adapter_size: int = 64,
        activation: str = "gelu",
        dropout: float = 0.0,
        init_scale: float = 1e-3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.adapter_size = adapter_size

        self.down_proj = nn.Linear(hidden_size, adapter_size, bias=False)
        self.up_proj = nn.Linear(adapter_size, hidden_size, bias=False)

        self.activation = getattr(F, activation)
        self.dropout = nn.Dropout(dropout)

        # Near-zero initialization (near-identity)
        nn.init.normal_(self.down_proj.weight, std=init_scale)
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, H)
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        return residual + x


class ParallelAdapter(nn.Module):
    """
    Adapter paralelo: Branch paralela ao transformer block
    x -> Transformer + Adapter(x) -> Output
    """

    def __init__(self, hidden_size: int, adapter_size: int = 64, **kwargs):
        super().__init__()
        self.adapter = BottleneckAdapter(hidden_size, adapter_size, **kwargs)

    def forward(self, x: torch.Tensor, residual=None):
        # x: output do transformer block
        # residual: input original do block (para residual connection)
        if residual is None:
            residual = x
        adapter_out = self.adapter(x)
        return residual + adapter_out


class IA3Adapter(nn.Module):
    """
    IA3: Infused Adapter by Inhibiting and Amplifying Inner Activations
    Liu et al., 2022

    Em vez de bottleneck, usa vetores de scaling aprendidos:
    - l_k: scaling para keys
    - l_v: scaling para values
    - l_ff: scaling para FFN activations
    """

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int):
        super().__init__()

        # Scaling vectors (inicializados com 1.0)
        self.l_k = nn.Parameter(torch.ones(hidden_size))  # ou (num_heads, head_dim)
        self.l_v = nn.Parameter(torch.ones(hidden_size))
        self.l_ff = nn.Parameter(torch.ones(hidden_size))

        # Para attention
        self.num_heads = num_heads
        self.head_dim = head_dim

    def forward_attention(self, q, k, v):
        """Aplica IA3 em attention"""
        # k: (B, H, L, D), v: (B, H, L, D)
        # Reshape scaling vectors
        l_k = self.l_k.view(1, self.num_heads, 1, -1)
        l_v = self.l_v.view(1, self.num_heads, 1, -1)

        k = k * l_k
        v = v * l_v
        return q, k, v

    def forward_ffn(self, x):
        """Aplica em FFN"""
        return x * self.l_ff


def inject_adapters(model, adapter_type: str = "bottleneck",
                   adapter_size: int = 64, **kwargs):
    """
    Injeta adapters no modelo
    """
    adapter_classes = {
        "bottleneck": BottleneckAdapter,
        "parallel": ParallelAdapter,
        "ia3": IA3Adapter,
    }

    adapter_class = adapter_classes[adapter_type]

    for name, module in model.named_modules():
        # Inject apos attention
        if "attention" in name.lower() and "output" in name.lower():
            adapter = adapter_class(module.out_features, adapter_size, **kwargs)
            # Wrap forward
            original_forward = module.forward
            def new_forward(x, *args, **kwargs):
                out = original_forward(x, *args, **kwargs)
                return out + adapter(out)
            module.forward = new_forward

        # Inject em FFN
        if "mlp" in name.lower() or "feed_forward" in name.lower():
            adapter = adapter_class(hidden_size, adapter_size, **kwargs)
            original_forward = module.forward
            def new_forward(x, *args, **kwargs):
                out = original_forward(x, *args, **kwargs)
                return out + adapter(out)
            module.forward = new_forward

    return model
