"""
ResNet (He et al., 2015) + variações modernas
Identity Mapping (pre-activation) vence original
"""

import torch.nn as nn
from typing import List, Type
from ..blocks import ResidualBlock, ConvNormAct


class ResNet(nn.Module):
    def __init__(
        self,
        block: Type[nn.Module],
        layers: List[int],
        num_classes: int = 1000,
        in_channels: int = 3,
        stem_channels: int = 64,
        norm_layer = nn.BatchNorm2d,
        act_layer = nn.ReLU,
        zero_init_residual: bool = True,
    ):
        super().__init__()
        self.in_channels = stem_channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3, bias=False),
            norm_layer(stem_channels),
            act_layer(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights(zero_init_residual)

    def _make_layer(self, block, out_channels: int, blocks: int, stride: int):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self, zero_init_residual):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResidualBlock):
                    if hasattr(m.conv2, 'norm'):
                        nn.init.zeros_(m.conv2.norm.weight)
                elif isinstance(m, Bottleneck):
                    if hasattr(m.conv3, 'norm'):
                        nn.init.zeros_(m.conv3.norm.weight)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18(**kwargs): return ResNet(ResidualBlock, [2, 2, 2, 2], **kwargs)
def resnet34(**kwargs): return ResNet(ResidualBlock, [3, 4, 6, 3], **kwargs)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, **kwargs):
        super().__init__()
        mid_channels = out_channels
        norm_layer = kwargs.get('norm_layer', nn.BatchNorm2d)
        act_layer = kwargs.get('act_layer', nn.ReLU)

        self.conv1 = ConvNormAct(in_channels, mid_channels, 1, norm_layer=norm_layer, act_layer=act_layer, pre_activation=True)
        self.conv2 = ConvNormAct(mid_channels, mid_channels, 3, stride, 1, norm_layer=norm_layer, act_layer=act_layer, pre_activation=True)
        self.conv3 = ConvNormAct(mid_channels, out_channels * self.expansion, 1, act_layer=None, norm_layer=norm_layer, pre_activation=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, 1, stride=stride, bias=False),
                norm_layer(out_channels * self.expansion)
            )
        self.act = act_layer(inplace=True)

    def forward(self, x):
        out = self.conv3(self.conv2(self.conv1(x)))
        out = out + self.shortcut(x)
        return self.act(out)


def resnet50(**kwargs): return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
def resnet101(**kwargs): return ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
def resnet152(**kwargs): return ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)