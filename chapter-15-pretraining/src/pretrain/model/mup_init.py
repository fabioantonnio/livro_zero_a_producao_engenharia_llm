"""
μP Initialization para escalabilidade de hyperparameters
"""

import torch
import torch.nn as nn
import math


def mup_init_linear(
    layer: nn.Linear,
    fan_in: int,
    fan_out: int,
    is_output: bool = False,
    is_attention: bool = False,
):
    """
    μP initialization para camadas lineares
    """
    if is_output:
        # Output projection: 1/sqrt(d_model)
        std = 1.0 / math.sqrt(fan_in)
    elif is_attention:
        # Q, K, V projections: 1/sqrt(d_head)
        std = 1.0 / math.sqrt(fan_out)
    else:
        # MLP up/down, outras: 1/sqrt(fan_in)
        std = 1.0 / math.sqrt(fan_in)
    
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def mup_init_embedding(embedding: nn.Embedding, d_model: int):
    """Input embedding: 1 (não scaled)"""
    nn.init.normal_(embedding.weight, mean=0.0, std=1.0)


def mup_init_layernorm(ln: nn.LayerNorm):
    nn.init.ones_(ln.weight)
    nn.init.zeros_(ln.bias)
