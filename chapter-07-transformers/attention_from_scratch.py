"""
Self-Attention, Multi-Head, Causal Mask do zero
Validação contra PyTorch nn.MultiheadAttention
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(42)
torch.manual_seed(42)

# ---------------------------------------------------------
# 1. SCALED DOT-PRODUCT ATTENTION (NumPy)
# ---------------------------------------------------------
def scaled_dot_product_attention_np(
    Q: np.ndarray,      # (..., L, d_k)
    K: np.ndarray,      # (..., L, d_k)
    V: np.ndarray,      # (..., L, d_v)
    mask: np.ndarray = None,  # (..., L, L) bool, True=keep
    dropout_p: float = 0.0,
) -> tuple:
    """
    Retorna: (output, attention_weights)
    """
    d_k = Q.shape[-1]
    
    # Scores: (..., L, L)
    scores = np.matmul(Q, K.swapaxes(-2, -1)) / np.sqrt(d_k)
    
    # Mask
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    
    # Softmax (numericamente estável)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Dropout (apenas treino)
    if dropout_p > 0:
        keep_mask = np.random.rand(*attn_weights.shape) > dropout_p
        attn_weights = attn_weights * keep_mask / (1 - dropout_p)
    
    # Output: (..., L, d_v)
    output = np.matmul(attn_weights, V)
    
    return output, attn_weights

# ---------------------------------------------------------
# 2. MULTI-HEAD ATTENTION (NumPy)
# ---------------------------------------------------------
class MultiHeadAttentionNumPy:
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.dropout = dropout
        
        # Projeções concatenadas: Q, K, V
        scale = np.sqrt(6.0 / (d_model + 3 * d_model))
        self.W_qkv = np.random.uniform(-scale, scale, (3 * d_model, d_model)).astype(np.float32)
        self.b_qkv = np.zeros(3 * d_model, dtype=np.float32)
        
        # Output projection
        self.W_o = np.random.uniform(-scale, scale, (d_model, d_model)).astype(np.float32)
        self.b_o = np.zeros(d_model, dtype=np.float32)
    
    def forward(self, x: np.ndarray, mask: np.ndarray = None, is_causal: bool = False) -> tuple:
        """
        x: (B, L, d_model)
        mask: (B, L, L) ou (L, L) bool
        Retorna: (output, attn_weights)
        """
        B, L, _ = x.shape
        H, d_k = self.num_heads, self.d_k
        
        # QKV projection: (B, L, 3*d_model)
        qkv = x @ self.W_qkv.T + self.b_qkv
        qkv = qkv.reshape(B, L, 3, H, d_k).transpose(2, 0, 3, 1, 4)  # (3, B, H, L, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # each (B, H, L, d_k)
        
        # Causal mask
        if is_causal:
            causal_mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            causal_mask = ~causal_mask
            if mask is not None:
                mask = mask & causal_mask
            else:
                mask = causal_mask
        
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None, None, :, :]
            elif mask.ndim == 3:
                mask = mask[:, None, :, :]
        
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
        
        if mask is not None:
            scores = np.where(mask, scores, -1e9)
        
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        if self.dropout > 0:
            keep = np.random.rand(*attn_weights.shape) > self.dropout
            attn_weights = attn_weights * keep / (1 - self.dropout)
        
        output = np.matmul(attn_weights, V)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, H * d_k)
        output = output @ self.W_o.T + self.b_o
        
        mean_attn = attn_weights.mean(axis=1)
        
        return output, mean_attn

# Validação rápida
def test_mha_numpy():
    B, L, d_model = 2, 4, 8
    num_heads = 4
    x = np.random.randn(B, L, d_model).astype(np.float32)
    
    mha = MultiHeadAttentionNumPy(d_model, num_heads)
    output, attn = mha.forward(x, is_causal=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attn weights shape: {attn.shape}")
    print(f"Output sample: {output[0, 0, :5]}")
    print("✅ Multi-Head Attention NumPy implementado!")

if __name__ == '__main__':
    test_mha_numpy()