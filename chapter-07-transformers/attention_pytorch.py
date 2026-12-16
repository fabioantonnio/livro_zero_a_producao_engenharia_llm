"""
Multi-Head Attention em PyTorch — produção ready
Com FlashAttention e KV-Cache para inferência
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        use_flash: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.dropout = dropout
        self.causal = causal
        self.use_flash = use_flash and hasattr(F, 'scaled_dot_product_attention')
        
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        
        self.k_cache = None
        self.v_cache = None
        self.cache_enabled = False
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
            nn.init.zeros_(self.proj.bias)
    
    def enable_cache(self, enabled: bool = True):
        self.cache_enabled = enabled
        if not enabled:
            self.k_cache = None
            self.v_cache = None
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None, rope: tuple = None) -> torch.Tensor:
        B, L, _ = x.shape
        H, d_k = self.num_heads, self.d_k
        
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, L, 3, H, d_k).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]
        
        if rope is not None:
            cos, sin = rope
            Q = apply_rope(Q, cos, sin)
            K = apply_rope(K, cos, sin)
        
        if self.cache_enabled and self.k_cache is not None:
            K = torch.cat([self.k_cache, K], dim=2)
            V = torch.cat([self.v_cache, V], dim=2)
        
        if self.cache_enabled:
            self.k_cache = K.detach()
            self.v_cache = V.detach()
        
        if self.use_flash:
            output = F.scaled_dot_product_attention(
                Q, K, V,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.causal and mask is None,
            )
            attn_weights = None
        else:
            scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
            
            if mask is not None:
                scores = scores.masked_fill(~mask, -1e9)
            elif self.causal:
                causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_mask, -1e9)
            
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.attn_drop(attn_weights)
            output = torch.matmul(attn_weights, V)
        
        output = output.transpose(1, 2).reshape(B, L, self.d_model)
        output = self.proj(output)
        output = self.resid_drop(output)
        
        return output


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    x_rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rot.flatten(-2)


def build_rope_cache(seq_len: int, dim: int, base: int = 10000, device: str = 'cpu') -> tuple:
    assert dim % 2 == 0
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(seq_len, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin