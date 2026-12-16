"""
DETR (Carion et al., 2020): Transformer para detecção
- Set prediction (bipartite matching via Hungarian)
- Sem NMS, sem anchors
- Encoder-Decoder Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou
from typing import List, Dict


class DETR(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 91,
        num_queries: int = 100,
        hidden_dim: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes

        self.backbone = backbone
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, 1)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.pos_encoding = PositionalEncoding(hidden_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, samples: torch.Tensor):
        features = self.backbone(samples)
        src = self.input_proj(features)
        b, c, h, w = src.shape
        src = src.flatten(2).permute(0, 2, 1)

        pos = self.pos_encoding(b, h, w, src.device)
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(b, 1, 1)

        tgt = torch.zeros_like(query_embed)
        hs = self.transformer(src, tgt)

        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid()

        out = {
            'pred_logits': outputs_class[-1],
            'pred_boxes': outputs_coord[-1],
            'aux_outputs': [
                {'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
            ]
        }
        return out


class PositionalEncoding(nn.Module):
    """Sine positional encoding 2D (DETR original)"""
    def __init__(self, d_model: int, temperature: float = 10000):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature

    def forward(self, bs: int, h: int, w: int, device: torch.device):
        y_embed = torch.arange(h, device=device).unsqueeze(1).repeat(1, w).float()
        x_embed = torch.arange(w, device=device).unsqueeze(0).repeat(h, 1).float()

        dim_t = torch.arange(self.d_model // 2, device=device).float()
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.d_model // 2))

        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack([pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()], dim=3).flatten(2)
        pos_y = torch.stack([pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()], dim=3).flatten(2)
        pos = torch.cat([pos_y, pos_x], dim=2)
        pos = pos.unsqueeze(0).repeat(bs, 1, 1, 1).flatten(1, 2)
        return pos


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim,
                                   output_dim if i == num_layers - 1 else hidden_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    b = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(b, dim=-1)