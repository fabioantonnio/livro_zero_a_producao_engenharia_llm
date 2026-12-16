"""
Positional Encodings: Aprendido, Senoidal, RoPE, ALiBi
"""

import torch
import torch.nn as nn
import math


class LearnedPositionalEncoding(nn.Module):
    """Posição aprendida (BERT, GPT-1/2)"""
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_emb[:, :x.size(1)]


class SinusoidalPositionalEncoding(nn.Module):
    """Senoidal fixo (Transformer original, 'Attention Is All You Need')"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class RoPEPositionalEncoding(nn.Module):
    """Rotary Positional Embedding (RoPE) - usado em LLaMA, GPT-NeoX, PaLM"""
    def __init__(self, dim: int, max_len: int = 4096, base: int = 10000, device: torch.device = None):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.base = base
        self.device = device or torch.device('cpu')
        self._build_cache(max_len)
    
    def _build_cache(self, max_len: int):
        device = self.device
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))
        t = torch.arange(max_len, device=device)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer('cos_cached', freqs.cos())
        self.register_buffer('sin_cached', freqs.sin())
    
    def forward(self, x: torch.Tensor, seq_dim: int = 1) -> tuple:
        """
        Retorna (cos, sin) para apply_rope
        x: (..., L, dim) - usado apenas para shape
        """
        L = x.size(seq_dim)
        if L > self.max_len:
            self._build_cache(L * 2)
            self.max_len = L * 2
            if self.cos_cached.device != x.device:
                self.cos_cached = self.cos_cached.to(x.device)
                self.sin_cached = self.sin_cached.to(x.device)
                self.device = x.device
        return self.cos_cached[:L], self.sin_cached[:L]


class ALiBiPositionalEncoding(nn.Module):
    """ALiBi (Attention with Linear Biases) - Press et al., 2021
    Adiciona bias linear às scores de atenção: -m * |i-j|
    Não requer positional encoding no input!
    """
    def __init__(self, num_heads: int):
        super().__init__()
        slopes = torch.tensor([2 ** (-(8 / num_heads) * (i + 1)) for i in range(num_heads)])
        self.register_buffer('slopes', slopes)
        self._bias_cache = {}
    
    def get_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        cache_key = (seq_len, device)
        if cache_key not in self._bias_cache:
            slopes = self.slopes.to(device)
            pos = torch.arange(seq_len, device=device)
            dist = pos.unsqueeze(1) - pos.unsqueeze(0)
            dist = dist.abs()
            bias = -slopes.view(-1, 1, 1) * dist.unsqueeze(0)
            self._bias_cache[cache_key] = bias
        return self._bias_cache[cache_key]
    
    def forward(self, attn_scores: torch.Tensor) -> torch.Tensor:
        if attn_scores.dim() == 3:
            B_H, L, _ = attn_scores.shape
            H = self.slopes.shape[0]
            bias = self.get_bias(L, attn_scores.device).view(1, H, L, L)
            bias = bias.expand(B_H // H, H, L, L).reshape(B_H, L, L)
        else:
            B, H, L, _ = attn_scores.shape
            bias = self.get_bias(L, attn_scores.device).unsqueeze(0)
        return attn_scores + bias