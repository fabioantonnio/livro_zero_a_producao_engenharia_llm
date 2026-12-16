"""
KV-Cache implementation para inferência eficiente
"""

import torch
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class KVCache:
    """Cache de chaves (K) e valores (V) para inferência autoregressiva."""
    k_cache: Optional[torch.Tensor] = None
    v_cache: Optional[torch.Tensor] = None
    
    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Adiciona novas K, V ao cache e retorna K, V completas.
        k_new, v_new: (B, H, L_new, d_k)
        """
        if self.k_cache is None:
            self.k_cache = k_new
            self.v_cache = v_new
        else:
            self.k_cache = torch.cat([self.k_cache, k_new], dim=2)
            self.v_cache = torch.cat([self.v_cache, v_new], dim=2)
        return self.k_cache, self.v_cache
    
    def reset(self):
        """Limpa o cache."""
        self.k_cache = None
        self.v_cache = None
    
    def get_seq_len(self) -> int:
        """Retorna o comprimento atual da sequência em cache."""
        if self.k_cache is None:
            return 0
        return self.k_cache.shape[2]


class AttentionWithKVCache(nn.Module):
    """Multi-Head Attention com suporte a KV-Cache para inferência."""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.dropout = dropout
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        
        self.k_cache = KVCache()
        self.v_cache = KVCache()
        self.cache_enabled = False
    
    def enable_cache(self, enabled: bool = True):
        self.cache_enabled = enabled
        if not enabled:
            self.k_cache.reset()
            self.v_cache.reset()
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None, causal: bool = False) -> torch.Tensor:
        B, L, _ = x.shape
        H, d_k = self.num_heads, self.d_k
        
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, L, 3, H, d_k).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]
        
        if self.cache_enabled:
            k_cache, v_cache = self.k_cache.update(K, V)
            K, V = k_cache, v_cache
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
        
        if causal:
            causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_mask, -1e9)
        elif mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)
        output = torch.matmul(attn_weights, V)
        
        output = output.transpose(1, 2).reshape(B, L, self.d_model)
        output = self.proj(output)
        output = self.resid_drop(output)
        
        return output