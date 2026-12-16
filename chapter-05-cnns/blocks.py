"""
Blocos reutilizáveis para CNNs modernas
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable

class ConvNormAct(nn.Module):
    """
    Conv2d + Normalização + Ativação.
    Ordem padrão: Conv -> Norm -> Act (padrão original).
    Pre-activation (Norm -> Act -> Conv): use pre_activation=True.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        norm_layer: Callable = nn.BatchNorm2d,
        act_layer: Callable = nn.ReLU,
        inplace: bool = True,
        pre_activation: bool = False,
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation

        self.pre_activation = pre_activation

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias
        )
        self.norm = norm_layer(out_channels) if norm_layer else nn.Identity()
        self.act = act_layer(inplace=inplace) if act_layer else nn.Identity()

        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if bias:
            nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_activation:
            x = self.norm(x)
            x = self.act(x)
            x = self.conv(x)
        else:
            x = self.conv(x)
            x = self.norm(x)
            x = self.act(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise + Pointwise (MobileNet, EfficientNet)
    Parâmetros: C_in * k^2 + C_in * C_out  vs  C_in * C_out * k^2
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, dilation: int = 1,
                 norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU):
        super().__init__()
        self.dw = ConvNormAct(
            in_channels, in_channels, kernel_size, stride, padding, dilation,
            groups=in_channels, norm_layer=norm_layer, act_layer=act_layer
        )
        self.pw = ConvNormAct(
            in_channels, out_channels, 1, 1, 0,
            norm_layer=norm_layer, act_layer=act_layer
        )

    def forward(self, x):
        return self.pw(self.dw(x))


class SqueezeExcitation(nn.Module):
    """SE Block: GlobalAvgPool -> FC -> ReLU -> FC -> Sigmoid -> Scale"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w.expand_as(x)


class InvertedResidual(nn.Module):
    """
    Inverted Residual (MobileNetV2, EfficientNet):
    Expand (1x1) -> Depthwise (3x3) -> Project (1x1, linear)
    Residual se stride=1 e in_channels=out_channels
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 expand_ratio: int = 4, se_ratio: float = 0.0,
                 norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU6,
                 drop_connect_rate: float = 0.0):
        super().__init__()
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels
        self.drop_connect_rate = drop_connect_rate
        hidden_dim = in_channels * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.append(ConvNormAct(in_channels, hidden_dim, 1,
                                     norm_layer=norm_layer, act_layer=act_layer))
        layers.append(ConvNormAct(hidden_dim, hidden_dim, 3, stride, 1,
                                 groups=hidden_dim, norm_layer=norm_layer, act_layer=act_layer))
        if se_ratio > 0:
            layers.append(SqueezeExcitation(hidden_dim, int(hidden_dim * se_ratio)))
        layers.append(ConvNormAct(hidden_dim, out_channels, 1, 1, 0,
                                 norm_layer=norm_layer, act_layer=None))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            if self.training and self.drop_connect_rate > 0:
                keep_prob = 1 - self.drop_connect_rate
                mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < keep_prob
                return x + self.conv(x) * mask / keep_prob
            return x + self.conv(x)
        return self.conv(x)


class ResidualBlock(nn.Module):
    """Basic ResNet block (pre-activation, Identity Mappings in Deep Residual Networks)"""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU):
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, 3, stride, 1,
                                norm_layer=norm_layer, act_layer=act_layer, pre_activation=True)
        self.conv2 = ConvNormAct(out_channels, out_channels, 3, 1, 1,
                                norm_layer=norm_layer, act_layer=None, pre_activation=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                norm_layer(out_channels)
            )

    def forward(self, x):
        return self.shortcut(x) + self.conv2(self.conv1(x))