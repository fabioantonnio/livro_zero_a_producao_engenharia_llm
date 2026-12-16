"""
SAM (Kirillov et al., 2023): Foundation model para segmentação
- Image Encoder (ViT-H/L/B com adapters)
- Prompt Encoder (points, boxes, masks, text)
- Mask Decoder (lightweight transformer)
- Treinado em 1B masks (SA-1B dataset)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class SAM(nn.Module):
    def __init__(
        self,
        image_encoder: nn.Module,
        prompt_encoder: nn.Module,
        mask_decoder: nn.Module,
        pixel_mean: List[float] = [123.675, 116.28, 103.53],
        pixel_std: List[float] = [58.395, 57.12, 57.375],
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.prompt_encoder = prompt_encoder
        self.mask_decoder = mask_decoder

        self.register_buffer('pixel_mean', torch.tensor(pixel_mean).view(1, 3, 1, 1))
        self.register_buffer('pixel_std', torch.tensor(pixel_std).view(1, 3, 1, 1))

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(
        self,
        images: torch.Tensor,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        boxes: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
        multimask_output: bool = True,
    ):
        image_embeddings = self.image_encoder(images)

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=points, boxes=boxes, masks=masks
        )

        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )

        masks = self.postprocess_masks(low_res_masks, images.shape[-2:])

        return masks, iou_predictions, low_res_masks

    def postprocess_masks(self, low_res_masks: torch.Tensor, original_size: Tuple[int, int]):
        masks = F.interpolate(
            low_res_masks, size=(1024, 1024), mode='bilinear', align_corners=False
        )
        masks = masks[..., :original_size[0], :original_size[1]]
        return masks


class PositionalEncoding2D(nn.Module):
    """Sine positional encoding 2D (SAM / DETR style)"""
    def __init__(self, d_model: int, temperature: float = 10000):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature

    def forward(self, size: Tuple[int, int], device: torch.device) -> torch.Tensor:
        h, w = size
        y_embed = torch.arange(h, device=device).unsqueeze(1).repeat(1, w).float()
        x_embed = torch.arange(w, device=device).unsqueeze(0).repeat(h, 1).float()

        dim_t = torch.arange(self.d_model // 2, device=device).float()
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.d_model // 2))

        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack([pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()], dim=3).flatten(2)
        pos_y = torch.stack([pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()], dim=3).flatten(2)
        pos = torch.cat([pos_y, pos_x], dim=2)
        return pos.unsqueeze(0)


class PromptEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, image_embedding_size: Tuple[int, int] = (64, 64)):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_embedding_size = image_embedding_size

        self.point_embeddings = nn.Embedding(4, embed_dim)
        self.box_embeddings = nn.Embedding(2, embed_dim)

        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.GroupNorm(1, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(1, 32),
            nn.GELU(),
            nn.Conv2d(32, embed_dim, 1),
        )

        self.pe_layer = PositionalEncoding2D(embed_dim)

    def get_dense_pe(self):
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def forward(self, points=None, boxes=None, masks=None):
        device = self.point_embeddings.weight.device

        if points is not None:
            bs = points[0].shape[0]
        elif boxes is not None:
            bs = boxes.shape[0]
        elif masks is not None:
            bs = masks.shape[0]
        else:
            bs = 1

        sparse_embeddings = torch.empty(bs, 0, self.embed_dim, device=device)
        dense_embeddings = self.get_dense_pe().expand(bs, -1, -1)

        if points is not None:
            coords, labels = points
            point_embeddings = self._embed_points(coords, labels)
            sparse_embeddings = torch.cat([sparse_embeddings, point_embeddings], dim=1)

        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings], dim=1)

        if masks is not None:
            mask_embeddings = self.mask_encoder(masks)
            dense_embeddings = dense_embeddings + mask_embeddings

        return sparse_embeddings, dense_embeddings

    def _embed_points(self, coords, labels):
        coords = coords / 1024 * 64
        point_emb = self.point_embeddings(labels)
        pe = self.pe_layer.pe_for_points(coords, device=coords.device)
        return point_emb + pe

    def _embed_boxes(self, boxes):
        corners = boxes.view(-1, 2, 2)
        corners = corners / 1024 * 64
        bs = boxes.shape[0]
        box_emb = self.box_embeddings.weight.unsqueeze(0).expand(bs, -1, -1)
        pe = self.pe_layer.pe_for_points(corners.flatten(1, 2), device=boxes.device)
        return box_emb + pe


class MaskDecoder(nn.Module):
    def __init__(self, embed_dim: int = 256, num_multimask_outputs: int = 3):
        super().__init__()
        self.num_multimask_outputs = num_multimask_outputs

        self.transformer = TwoWayTransformer(
            depth=2, embed_dim=embed_dim, num_heads=8, mlp_dim=2048
        )

        self.iou_token = nn.Embedding(1, embed_dim)
        self.mask_tokens = nn.Embedding(num_multimask_outputs + 1, embed_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 4, 2, stride=2),
            nn.LayerNorm(embed_dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 4, embed_dim // 8, 2, stride=2),
            nn.LayerNorm(embed_dim // 8),
            nn.GELU(),
        )

        self.output_hypernetworks_mlps = nn.ModuleList([
            MLP(embed_dim, embed_dim, embed_dim // 8, 3)
            for _ in range(num_multimask_outputs + 1)
        ])
        self.iou_prediction_head = MLP(embed_dim, embed_dim, 1, 3)

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, multimask_output):
        tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        tokens = tokens.unsqueeze(0).expand(sparse_prompt_embeddings.shape[0], -1, -1)
        tokens = torch.cat([tokens, sparse_prompt_embeddings], dim=1)

        src = image_embeddings + dense_prompt_embeddings
        b, c, h, w = src.shape
        src = src.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        hs, src = self.transformer(src, image_pe, tokens)

        iou_token_out = hs[:, 0]
        mask_tokens_out = hs[:, 1:1 + self.num_multimask_outputs + 1]

        src = src.permute(0, 2, 1).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)

        b, c, h, w = upscaled_embedding.shape
        hyper_in = [mlp(mask_tokens_out[:, i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)]
        hyper_in = torch.stack(hyper_in, dim=1)

        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        iou_pred = self.iou_prediction_head(iou_token_out)

        if multimask_output:
            masks = masks[:, 1:]
            iou_pred = iou_pred[:, 1:]
        else:
            masks = masks[:, :1]
            iou_pred = iou_pred[:, :1]

        return masks, iou_pred


class TwoWayTransformer(nn.Module):
    def __init__(self, depth: int, embed_dim: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.layers = nn.ModuleList([
            TwoWayAttentionBlock(embed_dim, num_heads, mlp_dim)
            for _ in range(depth)
        ])

    def forward(self, src, pos, tokens):
        for layer in self.layers:
            tokens, src = layer(tokens, src, pos)
        return tokens, src


class TwoWayAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_dim):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, embed_dim, 2)

    def forward(self, tokens, src, pos):
        tokens2 = self.norm1(tokens)
        q = k = tokens2
        tokens = tokens + self.self_attn(q, k, tokens2)[0]

        tokens2 = self.norm2(tokens)
        src2 = self.norm2(src)
        tokens = tokens + self.cross_attn(tokens2, src2 + pos, src2)[0]

        tokens = tokens + self.mlp(self.norm3(tokens))
        return tokens, src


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