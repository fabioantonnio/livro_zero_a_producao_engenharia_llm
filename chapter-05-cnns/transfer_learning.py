"""
Transfer Learning patterns: Feature Extraction, Fine-tuning, Adapters, LoRA
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Callable
from copy import deepcopy


class FeatureExtractor(nn.Module):
    """Congela backbone, treina apenas head"""
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, x):
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            feats = self.backbone(x)
        if was_training:
            self.backbone.train()
        return self.head(feats.detach())

    def unfreeze_backbone(self, layers: int = -1):
        """Descongela últimas N camadas (layers=-1 = todas)"""
        if layers == -1:
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            children = list(self.backbone.children())
            for child in children[-layers:]:
                for param in child.parameters():
                    param.requires_grad = True


class FineTuner(nn.Module):
    """Fine-tuning com learning rates diferenciados"""
    def __init__(self, backbone: nn.Module, head: nn.Module,
                 backbone_lr_mult: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.backbone_lr_mult = backbone_lr_mult

    def get_param_groups(self, base_lr: float):
        return [
            {'params': self.backbone.parameters(), 'lr': base_lr * self.backbone_lr_mult},
            {'params': self.head.parameters(), 'lr': base_lr},
        ]

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)


class ConvAdapter(nn.Module):
    """Adapter leve (Houlsby et al., 2019) para CNNs"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        nn.init.zeros_(self.adapter[-1].weight)

    def forward(self, x):
        return x + self.adapter(x)


class LoRAConv2d(nn.Module):
    """LoRA (Low-Rank Adaptation) para Conv2d - decompõe kernel 3x3 em low-rank"""
    def __init__(self, base_conv: nn.Conv2d, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base_conv = base_conv
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_ch, out_ch = base_conv.in_channels, base_conv.out_channels
        k = base_conv.kernel_size[0]

        self.lora_A = nn.Parameter(torch.empty(out_ch, rank))
        self.lora_B = nn.Parameter(torch.empty(rank, in_ch * k * k))

        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

        for p in self.base_conv.parameters():
            p.requires_grad = False

    def forward(self, x):
        base_out = self.base_conv(x)

        lora_weight = (self.lora_A @ self.lora_B).view(
            self.base_conv.out_channels, self.base_conv.in_channels,
            self.base_conv.kernel_size[0], self.base_conv.kernel_size[1]
        )
        lora_out = F.conv2d(x, lora_weight, bias=None,
                           stride=self.base_conv.stride,
                           padding=self.base_conv.padding,
                           dilation=self.base_conv.dilation,
                           groups=self.base_conv.groups)

        return base_out + lora_out * self.scaling