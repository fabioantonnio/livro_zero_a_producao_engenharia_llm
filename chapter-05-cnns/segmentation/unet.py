"""
U-Net (Ronneberger et al., 2015): Segmentação biomédica → padrão universal
Encoder (downsample) + Decoder (upsample) + Skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..blocks import ConvNormAct


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        bilinear: bool = True,
        norm_layer = nn.BatchNorm2d,
        act_layer = nn.ReLU,
    ):
        super().__init__()
        self.depth = depth

        self.encoders = nn.ModuleList()
        ch = in_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.encoders.append(self._make_encoder_block(ch, out_ch, norm_layer, act_layer))
            ch = out_ch

        self.bottleneck = self._make_encoder_block(ch, ch * 2, norm_layer, act_layer)

        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            out_ch = base_channels * (2 ** i)
            self.decoders.append(self._make_decoder_block(ch * 2, out_ch, bilinear, norm_layer, act_layer))
            ch = out_ch

        self.final_conv = nn.Conv2d(ch, num_classes, 1)

    def _make_encoder_block(self, in_ch, out_ch, norm_layer, act_layer):
        return nn.Sequential(
            ConvNormAct(in_ch, out_ch, 3, norm_layer=norm_layer, act_layer=act_layer),
            ConvNormAct(out_ch, out_ch, 3, norm_layer=norm_layer, act_layer=act_layer),
        )

    def _make_decoder_block(self, in_ch, out_ch, bilinear, norm_layer, act_layer):
        if bilinear:
            up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(in_ch, out_ch, 1)
            )
        else:
            up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)

        conv = nn.Sequential(
            ConvNormAct(in_ch, out_ch, 3, norm_layer=norm_layer, act_layer=act_layer),
            ConvNormAct(out_ch, out_ch, 3, norm_layer=norm_layer, act_layer=act_layer),
        )
        return nn.ModuleDict({'up': up, 'conv': conv})

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        x = self.bottleneck(x)

        for i, dec in enumerate(self.decoders):
            x = dec['up'](x)
            skip = skips[-(i + 1)]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
            x = torch.cat([x, skip], dim=1)
            x = dec['conv'](x)

        return self.final_conv(x)