"""
QLoRA: 4-bit Quantization + LoRA (Dettmers et al., 2023)
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
import bitsandbytes as bnb


class QLoRALinear(bnb.nn.Linear4bit):
    """
    QLoRA Linear usando bitsandbytes 4-bit
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_type: str = "nf4",  # "nf4" ou "fp4"
        compute_dtype: torch.dtype = torch.bfloat16,
        quant_storage: torch.dtype = torch.uint8,
        double_quant: bool = True,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ):
        # Initialize 4-bit linear
        super().__init__(
            in_features, out_features, bias,
            quant_type=quant_type,
            compute_dtype=compute_dtype,
            quant_storage=quant_storage,
            double_quant=double_quant,
        )

        # LoRA adapters (em BF16)
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / lora_rank

        self.lora_A = nn.Linear(in_features, lora_rank, bias=False, dtype=torch.bfloat16)
        self.lora_B = nn.Linear(lora_rank, out_features, bias=False, dtype=torch.bfloat16)

        if lora_dropout > 0:
            self.lora_dropout = nn.Dropout(lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        # Init
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base 4-bit forward (dequantize on-the-fly)
        base_output = super().forward(x)

        # LoRA path (em BF16)
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x.to(torch.bfloat16))))
        lora_output = lora_output.to(x.dtype)

        return base_output + lora_output * self.scaling
