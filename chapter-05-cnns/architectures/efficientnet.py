"""
EfficientNet (Tan & Le, 2019): Compound Scaling
Depth (d), Width (w), Resolution (r) escalados juntos: d^α * w^β * r^γ ≈ 2
"""

import torch.nn as nn
from typing import List, Tuple
from ..blocks import InvertedResidual, ConvNormAct


MBConv_CONFIGS = [
    (1, 16, 1, 1, 3, 0.25),
    (6, 24, 2, 2, 3, 0.25),
    (6, 40, 2, 2, 5, 0.25),
    (6, 80, 3, 2, 3, 0.25),
    (6, 112, 3, 1, 5, 0.25),
    (6, 192, 4, 2, 5, 0.25),
    (6, 320, 1, 1, 3, 0.25),
]

COMPOUND_SCALING = {
    'b0': (1.0, 1.0, 224, 0.2),
    'b1': (1.1, 1.1, 240, 0.2),
    'b2': (1.2, 1.2, 260, 0.3),
    'b3': (1.4, 1.4, 300, 0.3),
    'b4': (1.8, 1.8, 380, 0.4),
    'b5': (2.2, 2.2, 456, 0.4),
    'b6': (2.6, 2.6, 528, 0.5),
    'b7': (3.1, 3.1, 600, 0.5),
}


def round_filters(filters: int, width_coeff: float, divisor: int = 8) -> int:
    filters *= width_coeff
    new_filters = max(divisor, int(filters + divisor / 2) // divisor * divisor)
    if new_filters < 0.9 * filters:
        new_filters += divisor
    return new_filters


def round_repeats(repeats: int, depth_coeff: float) -> int:
    return int(round(depth_coeff * repeats))


class EfficientNet(nn.Module):
    def __init__(
        self,
        model_name: str = 'b0',
        num_classes: int = 1000,
        in_channels: int = 3,
        drop_connect_rate: float = 0.2,
        norm_layer = nn.BatchNorm2d,
        act_layer = nn.SiLU,
    ):
        super().__init__()
        depth_coeff, width_coeff, img_size, dropout = COMPOUND_SCALING[model_name]
        self.img_size = img_size

        stem_channels = round_filters(32, width_coeff)
        self.stem = ConvNormAct(in_channels, stem_channels, 3, 1, 1,
                               norm_layer=norm_layer, act_layer=act_layer)

        in_channels = stem_channels
        blocks = []
        total_blocks = sum(round_repeats(c[2], depth_coeff) for c in MBConv_CONFIGS)
        block_idx = 0

        for expand_ratio, out_channels, repeats, stride, kernel_size, se_ratio in MBConv_CONFIGS:
            out_channels = round_filters(out_channels, width_coeff)
            repeats = round_repeats(repeats, depth_coeff)

            for i in range(repeats):
                stride_ = stride if i == 0 else 1
                drop_rate = drop_connect_rate * block_idx / total_blocks
                blocks.append(InvertedResidual(
                    in_channels, out_channels, stride_,
                    expand_ratio=expand_ratio, se_ratio=se_ratio,
                    norm_layer=norm_layer, act_layer=act_layer
                ))
                in_channels = out_channels
                block_idx += 1

        self.blocks = nn.Sequential(*blocks)

        head_channels = round_filters(1280, width_coeff)
        self.head = ConvNormAct(in_channels, head_channels, 1,
                               norm_layer=norm_layer, act_layer=act_layer)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(head_channels, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x