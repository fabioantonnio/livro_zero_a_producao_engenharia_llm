"""
Modelo CLIP simplificado: Contrastive Language-Image Pre-training.

Aprende a associar imagens e textos no mesmo espaço vetorial.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPModel(nn.Module):
    """
    CLIP simplificado: encoders de imagem e texto com projeção para espaço
    compartilhado e loss contrastiva.

    Args:
        embed_dim: dimensão do espaço de embeddings compartilhado.
        vocab_size: tamanho do vocabulário de texto.
        image_size: tamanho da imagem de entrada (assumindo quadrada).
        patch_size: tamanho do patch para embeddings de imagem.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        vocab_size: int = 49408,
        image_size: int = 224,
        patch_size: int = 32,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Encoder de texto
        self.text_embedding = nn.Embedding(vocab_size, embed_dim)
        self.text_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(embed_dim, nhead=8, batch_first=True),
            num_layers=6,
        )
        self.text_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Encoder de visão (simplificado: patches + transformer)
        self.patch_embed = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.vision_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(embed_dim, nhead=8, batch_first=True),
            num_layers=6,
        )
        self.vision_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Temperatura aprendível para loss contrastiva
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

    def encode_text(self, text_ids: torch.Tensor) -> torch.Tensor:
        """Codifica texto em embedding normalizado."""
        x = self.text_embedding(text_ids)  # (B, L, D)
        x = self.text_transformer(x)  # (B, L, D)
        x = x.mean(dim=1)  # Média sobre sequência (B, D)
        x = self.text_proj(x)  # (B, D)
        return F.normalize(x, dim=-1)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Codifica imagem em embedding normalizado."""
        batch_size = images.shape[0]
        x = self.patch_embed(images)  # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, D)

        # Adicionar CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches + 1, D)
        x = x + self.pos_embed

        x = self.vision_transformer(x)  # (B, num_patches + 1, D)
        x = x[:, 0]  # Usar CLS token (B, D)
        x = self.vision_proj(x)  # (B, D)
        return F.normalize(x, dim=-1)

    def forward(
        self, text_ids: torch.Tensor, images: torch.Tensor
    ):
        """
        Args:
            text_ids: IDs de tokens de texto (batch_size, seq_len)
            images: imagens (batch_size, 3, H, W)

        Returns:
            logits_per_image: (batch_size, batch_size)
            logits_per_text: (batch_size, batch_size)
        """
        text_embeds = self.encode_text(text_ids)  # (B, D)
        image_embeds = self.encode_image(images)  # (B, D)

        # Matriz de similaridade cosseno
        logit_scale = self.logit_scale.exp()
        logits_per_text = logit_scale * text_embeds @ image_embeds.T
        logits_per_image = logits_per_text.T

        return logits_per_image, logits_per_text

    def clip_loss(self, logits_per_image: torch.Tensor) -> torch.Tensor:
        """
        Calcula loss contrastiva CLIP (simétrica: imagem→texto e texto→imagem).

        Args:
            logits_per_image: matriz de similaridade (batch_size, batch_size)

        Returns:
            loss escalar
        """
        batch_size = logits_per_image.shape[0]
        labels = torch.arange(batch_size, device=logits_per_image.device)

        loss_i = nn.functional.cross_entropy(logits_per_image, labels)
        loss_t = nn.functional.cross_entropy(logits_per_image.T, labels)
        return (loss_i + loss_t) / 2