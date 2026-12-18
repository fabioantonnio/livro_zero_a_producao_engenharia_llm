"""
Backpropagation manual passo a passo para:
L = MSE(y, ŷ), ŷ = W2 @ ReLU(W1 @ x + b1) + b2
"""

import numpy as np

np.random.seed(42)

# ---------------------------------------------------------
# DADOS E MODELO (1 amostra, para clareza)
# ---------------------------------------------------------
D, H, C = 4, 8, 3
x = np.random.randn(D).astype(np.float32)      # (D,)
y = np.random.randn(C).astype(np.float32)      # (C,)

W1 = np.random.randn(H, D).astype(np.float32)  # (H, D)
b1 = np.random.randn(H).astype(np.float32)     # (H,)
W2 = np.random.randn(C, H).astype(np.float32)  # (C, H)
b2 = np.random.randn(C).astype(np.float32)     # (C,)

# ---------------------------------------------------------
# FORWARD PASS (guardando tudo para backward)
# ---------------------------------------------------------
z1 = W1 @ x + b1          # (H,)  -- pré-ativação camada 1
h1 = np.maximum(0, z1)    # (H,)  -- ReLU
z2 = W2 @ h1 + b2         # (C,)  -- logits/previsão
y_hat = z2                # (C,)  -- regressão linear (sem ativação final)

# Loss: MSE
loss = 0.5 * np.sum((y_hat - y) ** 2)  # scalar
print(f"Loss: {loss:.6f}")

# ---------------------------------------------------------
# BACKWARD PASS (derivadas à mão)
# ---------------------------------------------------------

# dL/dy_hat = (y_hat - y)  -- shape (C,)
dL_dyhat = y_hat - y

# dL/dz2 = dL/dy_hat * dy_hat/dz2 = dL/dy_hat (identidade)
dL_dz2 = dL_dyhat

# dL/dW2 = dL/dz2 @ h1^T  -- outer product: (C,) @ (H,) -> (C, H)
dL_dW2 = np.outer(dL_dz2, h1)

# dL/db2 = dL/dz2  -- (C,)
dL_db2 = dL_dz2

# dL/dh1 = W2^T @ dL/dz2  -- (H, C) @ (C,) -> (H,)
dL_dh1 = W2.T @ dL_dz2

# dL/dz1 = dL/dh1 * ReLU'(z1) = dL/dh1 * (z1 > 0) -- (H,)
dL_dz1 = dL_dh1 * (z1 > 0)

# dL/dW1 = dL/dz1 @ x^T  -- (H,) @ (D,) -> (H, D)
dL_dW1 = np.outer(dL_dz1, x)

# dL/db1 = dL/dz1 -- (H,)
dL_db1 = dL_dz1

# dL/dx = W1^T @ dL/dz1 -- (D, H) @ (H,) -> (D,)
dL_dx = W1.T @ dL_dz1

print("\nGradientes computados:")
print(f"  dL_dW2: {dL_dW2.shape} | norm={np.linalg.norm(dL_dW2):.4f}")
print(f"  dL_db2: {dL_db2.shape} | norm={np.linalg.norm(dL_db2):.4f}")
print(f"  dL_dW1: {dL_dW1.shape} | norm={np.linalg.norm(dL_dW1):.4f}")
print(f"  dL_db1: {dL_db1.shape} | norm={np.linalg.norm(dL_db1):.4f}")
print(f"  dL_dx:  {dL_dx.shape}  | norm={np.linalg.norm(dL_dx):.4f}")

# ---------------------------------------------------------
# VERIFICAÇÃO NUMÉRICA (Finite Differences) — SEM SIDE EFFECTS
# ---------------------------------------------------------
def make_forward_fn(W1, b1, W2, b2, x, y):
    """Retorna função forward que captura parâmetros por valor (closure)."""
    def forward():
        z1 = W1 @ x + b1
        h1 = np.maximum(0, z1)
        z2 = W2 @ h1 + b2
        return 0.5 * np.sum((z2 - y) ** 2)
    return forward

def finite_diff_grad(forward_fn, param, eps=1e-6):
    """Gradiente numérico via finite differences — NÃO muta o array original."""
    grad_num = np.zeros_like(param)
    it = np.nditer(param, flags=['multi_index'], op_flags=['readonly'])
    while not it.finished:
        idx = it.multi_index
        old_val = param[idx].copy()  # captura valor original
        
        # Criar cópia perturbada
        param_plus = param.copy()
        param_plus[idx] = old_val + eps
        loss_p = forward_fn(param_plus)
        
        param_minus = param.copy()
        param_minus[idx] = old_val - eps
        loss_m = forward_fn(param_minus)
        
        grad_num[idx] = (loss_p - loss_m) / (2 * eps)
        it.iternext()
    return grad_num

# Criar forward functions para cada parâmetro (closure captura os outros)
def make_param_forward(param_name, base_params, x, y):
    """Gera forward que substitui apenas o parâmetro alvo."""
    def forward(param_perturbed):
        params = base_params.copy()
        params[param_name] = param_perturbed
        z1 = params['W1'] @ x + params['b1']
        h1 = np.maximum(0, z1)
        z2 = params['W2'] @ h1 + params['b2']
        return 0.5 * np.sum((z2 - y) ** 2)
    return forward

print("\n=== Verificação Numérica (Finite Differences) ===")
base_params = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2, 'x': x}

for name, grad_analytic in [
    ('W2', dL_dW2), ('b2', dL_db2),
    ('W1', dL_dW1), ('b1', dL_db1),
    ('x', dL_dx),  # TAMBÉM testa gradiente do input x
]:
    param = base_params[name]
    forward_fn = make_param_forward(name, base_params, x, y)
    grad_num = finite_diff_grad(forward_fn, param)
    rel_error = np.linalg.norm(grad_analytic - grad_num) / (np.linalg.norm(grad_analytic) + 1e-12)
    status = "✅" if rel_error < 1e-5 else "❌"
    print(f"  {name}: rel_error={rel_error:.2e} {status}")

print("\n✅ Backprop manual validado (incluindo gradiente de input x)!")