"""
YOLOv8 Head: Anchor-free, decoupled head (cls + reg + obj)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DFL(nn.Module):
    """Distribution Focal Loss para regressão de bbox"""
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        self.register_buffer('projection', torch.linspace(0, reg_max, reg_max + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x = x.view(b, 4, self.reg_max + 1, h, w).softmax(2)
        return (x * self.projection.view(1, 1, -1, 1, 1)).sum(2)


class YOLOv8Head(nn.Module):
    def __init__(
        self,
        num_classes: int = 80,
        in_channels: List[int] = [256, 512, 1024],
        reg_max: int = 16,
        strides: List[int] = [8, 16, 32],
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.reg_max = reg_max
        self.strides = strides

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()

        for ch in in_channels:
            cls_conv = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.BatchNorm2d(ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.BatchNorm2d(ch),
                nn.SiLU(inplace=True),
            )
            reg_conv = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.BatchNorm2d(ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1),
                nn.BatchNorm2d(ch),
                nn.SiLU(inplace=True),
            )
            self.cls_convs.append(cls_conv)
            self.reg_convs.append(reg_conv)

            self.cls_preds.append(nn.Conv2d(ch, num_classes, 1))
            self.reg_preds.append(nn.Conv2d(ch, 4 * (reg_max + 1), 1))

        self.dfl = DFL(reg_max)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.cls_preds:
            nn.init.constant_(m.bias, -4.6)

    def forward(self, features: List[torch.Tensor]) -> Tuple[List, List]:
        cls_logits = []
        bbox_preds = []

        for i, feat in enumerate(features):
            cls_feat = self.cls_convs[i](feat)
            reg_feat = self.reg_convs[i](feat)

            cls_logits.append(self.cls_preds[i](cls_feat))
            bbox_preds.append(self.dfl(self.reg_preds[i](reg_feat)))

        return cls_logits, bbox_preds