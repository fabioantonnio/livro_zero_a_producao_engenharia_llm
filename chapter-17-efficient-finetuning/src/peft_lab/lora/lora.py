"""
LoRA: Low-Rank Adaptation Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict
import math


class LoRALinear(nn.Module):
    """LoRA wrapper para nn.Linear"""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        fan_in_fan_out: bool = False,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fan_in_fan_out = fan_in_fan_out

        # Freeze base layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        # LoRA parameters
        in_features = base_layer.in_features
        out_features = base_layer.out_features

        if fan_in_fan_out:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        else:
            self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
            self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

        self.reset_parameters()

    def reset_parameters(self):
        # LoRA initialization
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward (frozen)
        base_output = self.base_layer(x)

        # LoRA path
        if self.fan_in_fan_out:
            lora_output = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        else:
            lora_output = (self.dropout(x) @ self.lora_A) @ self.lora_B

        return base_output + lora_output * self.scaling

    def merge(self):
        """Merge LoRA weights into base layer (para inferencia)"""
        with torch.no_grad():
            if self.fan_in_fan_out:
                delta = (self.lora_B @ self.lora_A) * self.scaling
            else:
                delta = (self.lora_A @ self.lora_B).t() * self.scaling
            self.base_layer.weight.data += delta

    def unmerge(self):
        """Unmerge (se merge foi chamado)"""
        # Requer guardar delta original
        pass


def apply_lora_to_model(
    model: nn.Module,
    target_modules: List[str] = None,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    fan_in_fan_out: bool = False,
) -> nn.Module:
    """
    Aplica LoRA a modulos alvo do modelo
    """
    target_modules = target_modules or [
        "q_proj", "v_proj", "k_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj",     # MLP (LLaMA style)
        "fc1", "fc2",                            # MLP (BERT style)
    ]

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if module name matches target
            if any(target in name for target in target_modules):
                # Replace with LoRALinear
                parent = get_parent_module(model, name)
                attr_name = name.split('.')[-1]
                lora_layer = LoRALinear(
                    module, rank=rank, alpha=alpha,
                    dropout=dropout, fan_in_fan_out=fan_in_fan_out
                )
                setattr(parent, attr_name, lora_layer)

    return model


def get_parent_module(model: nn.Module, name: str) -> nn.Module:
    """Get parent module of a named submodule"""
    parts = name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent


# ---------------------------------------------------------
# LoRA CONFIGURATION HELPERS
# ---------------------------------------------------------
from dataclasses import dataclass

@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: List[str] = None
    fan_in_fan_out: bool = False
    bias: str = "none"  # "none", "all", "lora_only"

    # QLoRA specific
    quantization: bool = False
    quant_type: str = "nf4"  # "fp4", "nf4"
    double_quant: bool = True
    quant_storage: torch.dtype = torch.bfloat16


def print_trainable_parameters(model: nn.Module):
    """Print trainable vs total parameters"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} | Total: {total:,} | %: {100 * trainable / total:.2f}%")
