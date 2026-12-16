import numpy as np
import torch

# ============================================================
# SETUP: Reprodutibilidade
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# 1. MULTIPLICAÇÃO DE MATRIZES: O CORAÇÃO DO DEEP LEARNING
# ============================================================

# Shapes: (B, D) @ (D, H) -> (B, H)
B, D, H = 32, 512, 1024
X = np.random.randn(B, D).astype(np.float32)
W = np.random.randn(D, H).astype(np.float32)

# NumPy
Y_np = X @ W  # ou np.matmul(X, W)
print(f"NumPy: X{X.shape} @ W{W.shape} = Y{Y_np.shape}")

# PyTorch
X_t = torch.from_numpy(X)
W_t = torch.from_numpy(W)
Y_t = X_t @ W_t
print(f"PyTorch: {Y_t.shape}")

# Verificação numérica
assert np.allclose(Y_np, Y_t.numpy(), rtol=1e-5)
print("✅ Match NumPy ≈ PyTorch")

# ============================================================
# 2. BROADCASTING: ADIÇÃO DE BIAS SEM LOOPS
# ============================================================

b = np.random.randn(H).astype(np.float32)  # (H,)
# Broadcasting: (B, H) + (H,) -> (B, H)  -- b é somado a cada linha
Y_bias = Y_np + b
print(f"Broadcast: (B, H) + (H,) = {Y_bias.shape}")

# Regra: alinhar da direita para esquerda, dimensões 1 expandem
# Ex: (3, 1, 5) + (2, 1) -> (3, 2, 5)

# ============================================================
# 3. NORMA E NORMALIZAÇÃO
# ============================================================

x = np.random.randn(100, 512).astype(np.float32)

# L2 norm por linha (embedding norm)
norms = np.linalg.norm(x, axis=1, keepdims=True)  # (100, 1)
x_normalized = x / (norms + 1e-8)  # evita div/0
print(f"Normas: min={norms.min():.4f}, max={norms.max():.4f}")
print(f"Normalizado: norma média = {np.linalg.norm(x_normalized, axis=1).mean():.6f}")

# LayerNorm manual (para entender o que nn.LayerNorm faz)
def layer_norm_np(x, eps=1e-5):
    # x: (..., D) - normaliza na última dimensão
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

ln_out = layer_norm_np(x)
print(f"LayerNorm: mean={ln_out.mean():.6f}, std={ln_out.std():.6f}")

# ============================================================
# 4. SVD (SINGULAR VALUE DECOMPOSITION) - PARA ENTENDER RANK, COMPRESSÃO
# ============================================================

# Matriz de pesos (ex: camada linear 512->1024)
W = np.random.randn(512, 1024).astype(np.float32)
U, S, Vt = np.linalg.svd(W, full_matrices=False)  # S: (512,)

print(f"Singular values: shape={S.shape}")
print(f"Top 10: {S[:10]}")
print(f"Bottom 10: {S[-10:]}")
print(f"Condition number (κ): {S[0]/S[-1]:.2f}")

# Rank efetivo: quantos valores singulares > threshold
effective_rank = (S > 1e-3 * S[0]).sum()
print(f"Rank efetivo (threshold 0.1%): {effective_rank}/512")

# Compressão low-rank: W ≈ U_k @ diag(S_k) @ Vt_k
k = 256
W_compressed = (U[:, :k] * S[:k]) @ Vt[:k, :]
compression_ratio = (512 * 1024) / (512 * k + k + k * 1024)
print(f"Compressão rank-{k}: {compression_ratio:.2f}x menor")
print(f"Erro de aproximação (Frobenius): {np.linalg.norm(W - W_compressed, 'fro'):.4f}")

# ============================================================
# 5. AUTOVALEORES/VECTORES - PARA ENTENDER HESSIANA, CONVERGÊNCIA
# ============================================================

# Matriz simétrica (ex: Hessiana aproximada, covariance)
A = np.random.randn(100, 100).astype(np.float32)
A_sym = (A + A.T) / 2  # Torna simétrica
eigvals, eigvecs = np.linalg.eigh(A_sym)  # 'eigh' para simétricas (mais estável)

print(f"Autovalores: min={eigvals.min():.4f}, max={eigvals.max():.4f}")
print(f"Positivos: {(eigvals > 0).sum()}, Negativos: {(eigvals < 0).sum()}, Zero: {(np.abs(eigvals) < 1e-10).sum()}")

# Definição: A @ v = λ v
v0 = eigvecs[:, 0]
l0 = eigvals[0]
print(f"Verificação Av=λv: {np.allclose(A_sym @ v0, l0 * v0)}")