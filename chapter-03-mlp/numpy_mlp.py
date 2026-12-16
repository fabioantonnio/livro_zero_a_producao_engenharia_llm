"""
MLP do zero com NumPy — forward/backward manual.
Para fins educacionais: sem autograd, sem classes, só matrizes.
"""

import numpy as np
from typing import Tuple, Callable, Dict, List


# ============================================================
# 1. FUNÇÕES DE ATIVAÇÃO E DERIVADAS
# ============================================================

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)

def relu_grad(x: np.ndarray) -> np.ndarray:
    # Derivada: 1 se x > 0, else 0
    return (x > 0).astype(x.dtype)

def gelu(x: np.ndarray) -> np.ndarray:
    # Aproximação tanh (padrão em transformers)
    # GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
    coef = 0.044715
    return 0.5 * x * (1.0 + np.tanh(sqrt_2_over_pi * (x + coef * x**3)))

def gelu_grad(x: np.ndarray) -> np.ndarray:
    # Derivada da aproximação tanh do GELU (correta)
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
    coef = 0.044715
    u = sqrt_2_over_pi * (x + coef * x**3)
    tanh_u = np.tanh(u)
    sech2_u = 1.0 - tanh_u**2  # sech^2 = 1 - tanh^2
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * sech2_u * sqrt_2_over_pi * (1.0 + 3.0 * coef * x**2)

def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    # Numericamente estável: subtrai max
    exp_logits = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=axis, keepdims=True)

def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """LogSoftmax numericamente estável: logits - logsumexp(logits)"""
    max_logits = np.max(logits, axis=axis, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    log_sum_exp = np.log(np.sum(exp_logits, axis=axis, keepdims=True))
    return logits - max_logits - log_sum_exp

def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """
    Cross-Entropy estável via LogSoftmax + NLL.
    logits: (B, C) - saídas ANTES do softmax
    targets: (B,) - índices de classe (0 a C-1)
    """
    B = logits.shape[0]
    log_probs = log_softmax(logits)
    return -np.mean(log_probs[np.arange(B), targets])

def cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Gradiente da CE w.r.t. logits: dL/dz = (softmax(z) - one_hot(y)) / B
    """
    B, C = logits.shape
    probs = softmax(logits)
    grad = probs.copy()
    grad[np.arange(B), targets] -= 1.0
    return grad / B


# ============================================================
# 2. INICIALIZAÇÃO DE PESOS
# ============================================================

def xavier_init(fan_in: int, fan_out: int, dtype=np.float32) -> np.ndarray:
    """Xavier/Glorot Uniform: limit = sqrt(6 / (fan_in + fan_out)) — bom para tanh/sigmoid.
    Para Normal: std = sqrt(2 / (fan_in + fan_out))."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, (fan_in, fan_out)).astype(dtype)

def he_init(fan_in: int, fan_out: int, dtype=np.float32) -> np.ndarray:
    """He/Kaiming: Var = 2 / fan_in — ideal para ReLU/GELU"""
    std = np.sqrt(2.0 / fan_in)
    return np.random.randn(fan_in, fan_out).astype(dtype) * std

def init_mlp_params(layer_sizes: List[int], init_fn=he_init) -> Dict[str, np.ndarray]:
    """
    layer_sizes: [D, H1, H2, ..., C]
    Retorna dict com W1, b1, W2, b2, ...
    """
    params = {}
    for i in range(len(layer_sizes) - 1):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        params[f'W{i+1}'] = init_fn(fan_in, fan_out)
        params[f'b{i+1}'] = np.zeros(fan_out, dtype=np.float32)
    return params


# ============================================================
# 3. FORWARD PASS
# ============================================================

def forward_mlp(
    X: np.ndarray,
    params: Dict[str, np.ndarray],
    activation: Callable = relu,
    output_activation: Callable = None
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Retorna (logits, cache) onde cache guarda ativações para backward.
    """
    cache = {'A0': X}  # A0 = input
    A = X
    n_layers = len(params) // 2
    
    for i in range(1, n_layers + 1):
        W = params[f'W{i}']
        b = params[f'b{i}']
        Z = A @ W + b  # (B, fan_out)
        cache[f'Z{i}'] = Z
        cache[f'A{i-1}'] = A
        
        if i == n_layers:  # última camada
            A = output_activation(Z) if output_activation else Z
        else:
            A = activation(Z)
        cache[f'A{i}'] = A
    
    return A, cache


# ============================================================
# 4. BACKWARD PASS (MANUAL)
# ============================================================

def backward_mlp(
    dL_dout: np.ndarray,
    cache: Dict[str, np.ndarray],
    params: Dict[str, np.ndarray],
    activation_grad: Callable = relu_grad,
    output_activation_grad: Callable = None
) -> Dict[str, np.ndarray]:
    """
    dL_dout: gradiente da perda w.r.t. saída da rede (logits ou probs)
    activation_grad: derivada da ativação das camadas ocultas
    output_activation_grad: derivada da ativação da última camada (None = linear/identity)
    Retorna gradientes {dW1, db1, dW2, db2, ...}
    """
    grads = {}
    n_layers = len(params) // 2
    dA = dL_dout  # dL/dA_L
    
    for i in range(n_layers, 0, -1):
        Z = cache[f'Z{i}']
        A_prev = cache[f'A{i-1}']
        W = params[f'W{i}']
        
        if i == n_layers:
            # Última camada: aplicar gradiente da ativação de saída se fornecida
            if output_activation_grad is not None:
                dZ = dA * output_activation_grad(Z)
            else:
                dZ = dA  # linear/identity (padrão: logits para CE)
        else:
            # Camada oculta: dL/dZ = dL/dA * act'(Z)
            dZ = dA * activation_grad(Z)
        
        # Gradientes dos parâmetros
        grads[f'dW{i}'] = A_prev.T @ dZ
        grads[f'db{i}'] = np.sum(dZ, axis=0)
        
        # Propagar para camada anterior
        dA = dZ @ W.T
    
    return grads


# ============================================================
# 5. OTIMIZADORES
# ============================================================

class SGD:
    def __init__(self, lr: float = 0.01, momentum: float = 0.0):
        self.lr = lr
        self.momentum = momentum
        self.velocity = {}
    
    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        # Iterar sobre grads para robustez (chaves: dW1, db1, ...)
        for grad_key, g in grads.items():
            key = grad_key[1:]  # remove prefixo 'd': 'dW1' -> 'W1'
            if key not in params:
                continue
            if self.momentum > 0:
                v = self.velocity.get(key, np.zeros_like(params[key]))
                v = self.momentum * v - self.lr * g
                self.velocity[key] = v
                params[key] += v
            else:
                params[key] -= self.lr * g

class Adam:
    def __init__(self, lr: float = 3e-4, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0
    
    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        self.t += 1
        # Iterar sobre grads para robustez
        for grad_key, g in grads.items():
            key = grad_key[1:]  # remove prefixo 'd'
            if key not in params:
                continue
            
            # Atualizar momentos
            m = self.m.get(key, np.zeros_like(params[key]))
            v = self.v.get(key, np.zeros_like(params[key]))
            m = self.beta1 * m + (1 - self.beta1) * g
            v = self.beta2 * v + (1 - self.beta2) * (g ** 2)
            self.m[key] = m
            self.v[key] = v
            
            # Bias correction (t já incrementado, começa em 1)
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ============================================================
# 6. TREINAMENTO NO MNIST
# ============================================================

def load_mnist_numpy(data_dir: str = './data') -> Tuple:
    """Carrega MNIST usando torchvision (só para baixar) + NumPy.
    Aplica mesma normalização do PyTorch: mean=0.1307, std=0.3081."""
    from torchvision import datasets, transforms
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    
    X_train = train_ds.data.numpy().reshape(-1, 784).astype(np.float32)
    y_train = train_ds.targets.numpy().astype(np.int64)
    X_test = test_ds.data.numpy().reshape(-1, 784).astype(np.float32)
    y_test = test_ds.targets.numpy().astype(np.int64)
    
    return (X_train, y_train), (X_test, y_test)

def accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    preds = np.argmax(logits, axis=1)
    return np.mean(preds == targets)

def train_epoch(
    X: np.ndarray, y: np.ndarray,
    params: Dict, optimizer,
    batch_size: int = 128,
    activation=relu, activation_grad=relu_grad
) -> Tuple[float, float]:
    """Treina uma época, retorna (loss médio, acc média)"""
    n = X.shape[0]
    indices = np.random.permutation(n)
    total_loss, total_acc = 0.0, 0.0
    
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = indices[start:end]
        Xb, yb = X[batch_idx], y[batch_idx]
        
        # Forward
        logits, cache = forward_mlp(Xb, params, activation, output_activation=None)
        
        # Loss + gradiente da loss
        loss = cross_entropy_loss(logits, yb)
        dL_dlogits = cross_entropy_grad(logits, yb)
        
        # Backward (output_activation_grad=None pois usamos logits direto com CE)
        grads = backward_mlp(dL_dlogits, cache, params, activation_grad, output_activation_grad=None)
        
        # Step
        optimizer.step(params, grads)
        
        total_loss += loss * (end - start)
        total_acc += accuracy(logits, yb) * (end - start)
    
    return total_loss / n, total_acc / n


# ============================================================
# 7. EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == '__main__':
    # Config
    np.random.seed(42)
    LAYER_SIZES = [784, 512, 256, 10]  # Input -> Hidden1 -> Hidden2 -> Output
    BATCH_SIZE = 256
    EPOCHS = 20
    LR = 3e-4
    
    # Dados
    print("Carregando MNIST...")
    (X_train, y_train), (X_test, y_test) = load_mnist_numpy()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Modelo
    params = init_mlp_params(LAYER_SIZES, init_fn=he_init)
    optimizer = Adam(lr=LR)
    
    # Treino
    print("\nIniciando treino...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(
            X_train, y_train, params, optimizer,
            batch_size=BATCH_SIZE, activation=relu, activation_grad=relu_grad
        )
        
        # Eval
        test_logits, _ = forward_mlp(X_test, params, relu, output_activation=None)
        test_loss = cross_entropy_loss(test_logits, y_test)
        test_acc = accuracy(test_logits, y_test)
        
        print(f"Epoch {epoch:2d} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")
    
    print("\n✅ Treino concluído!")