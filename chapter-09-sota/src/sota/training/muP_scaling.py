"""
μP (Maximal Update Parameterization) - inicialização e learning rate.

Permite treinar modelos pequenos e transferir hiperparâmetros para modelos grandes.
"""

import math
import torch.nn as nn


def mup_init_linear(
    layer: nn.Linear,
    fan_in: int,
    fan_out: int,
    is_output: bool = False,
    is_attention: bool = False,
):
    """
    Inicialização μP para camadas lineares.

    Regras:
    - Output layer: std = 1/sqrt(fan_in)
    - Attention: std = 1/sqrt(fan_out)
    - Outras: std = 1/sqrt(fan_in)
    """
    if is_output:
        std = 1.0 / math.sqrt(fan_in)
    elif is_attention:
        std = 1.0 / math.sqrt(fan_out)
    else:
        std = 1.0 / math.sqrt(fan_in)
    nn.init.normal_(layer.weight, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def mup_init_embedding(layer: nn.Embedding, vocab_size: int, d_model: int):
    """Inicialização μP para embeddings."""
    std = 1.0 / math.sqrt(d_model)
    nn.init.normal_(layer.weight, std=std)


BASE_LR = 3e-4  # Learning rate constante independente do tamanho do modelo