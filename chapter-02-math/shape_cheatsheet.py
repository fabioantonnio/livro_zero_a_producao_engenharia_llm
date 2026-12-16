"""
SHAPE CHEATSHEET - Cole no monitor
"""

# Convenção PyTorch (canais primeiro para imagens)
# Imagem:     (B, C, H, W)     ex: (32, 3, 224, 224)
# Sequência:  (B, L, D)        ex: (32, 128, 768)  -- L=seq_len, D=dim
# MLP:        (B, D)           ex: (32, 784)
# Atenção:    (B, H, L, L)     ex: (32, 12, 128, 128) -- H=heads

# Operações comuns e shapes resultantes:
# ---------------------------------------------------------
# Linear:        (B, D_in) @ (D_in, D_out) -> (B, D_out)
# Conv2d:        (B, C_in, H, W) -> (B, C_out, H_out, W_out)
# Attention:     Q @ K^T -> (B, H, L, L);  attn @ V -> (B, H, L, D_head)
# LayerNorm:     (..., D) -> (..., D)  # normaliza última dim
# BatchNorm:     (B, C, H, W) -> (B, C, H, W)  # normaliza (B, H, W)
# Softmax:       (..., L) -> (..., L)  # soma=1 na última dim
# CrossEntropy:  logits (B, C), targets (B,) -> scalar
# Embedding:     indices (B, L) -> (B, L, D)
# ---------------------------------------------------------

# BROADCASTING RULES (NumPy/PyTorch):
# 1. Alinhar shapes da DIREITA para ESQUERDA
# 2. Dimensões iguais ou 1 -> OK
# 3. Se uma shape tem menos dims, preenche com 1 à ESQUERDA
# 4. Resultado tem shape = max por dimensão

# EXEMPLOS:
# (3, 1, 5) + (2, 1)     -> (3, 2, 5)  # (3,1,5) + (1,2,1) -> (3,2,5)
# (10, 1, 64) * (1, 12, 64) -> (10, 12, 64)  # Multi-head attention bias
# (B, L, D) + (D,)       -> (B, L, D)  # Bias de camada
# (B, H, L, L) * (B, 1, 1, L) -> (B, H, L, L)  # Causal mask