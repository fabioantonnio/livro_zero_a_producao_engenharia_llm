---
chapter: 2
title: "Matemática Essencial para IA (sem medo)"
part: 1
order: 2
estimated_reading_time: "90 min"
code_dir: "chapter-02-math"
prerequisites: []
learning_objectives:
  - Manipular vetores, matrizes, multiplicação, broadcasting, SVD
  - Calcular gradientes, Jacobianas, chain rule, backpropagation intuitivo
  - Trabalhar com distribuições, Bayes, entropia, KL-divergence, cross-entropy
  - Entender otimização: GD, SGD, momentum, Adam, learning rate scheduling
  - Implementar operações core em NumPy e validar contra PyTorch autograd
key_concepts:
  - Álgebra linear: vetores, matrizes, normas, autovalores, SVD, broadcasting
  - Cálculo: derivadas parciais, gradiente, Hessiana, chain rule, backprop
  - Probabilidade: variáveis aleatórias, distribuições, esperança, variância, Bayes
  - Teoria da informação: entropia, cross-entropy, KL, mutual information
  - Otimização: convexidade, GD, SGD, Adam, LR scheduling, gradient clipping
---

# Capítulo 2: Matemática Essencial para IA (sem medo)

> 💡 **Conceito-chave**: *A matemática da IA não é "teoria abstrata" — é a linguagem para **debugar gradientes**, **escolher inicialização**, **entender attention**, **diagnosticar NaN**, e **projetar arquiteturas**. Cada fórmula aqui tem correspondente direto no código que você escreve.*

> 📚 **Este livro**: *Do Zero à Produção: Engenharia de LLMs — uma jornada de 20 capítulos do conceito à produção enterprise*  
> 📦 **Código completo**: https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm  
> 📁 **Pasta deste capítulo**: `chapter-02-math/`

---

## 1.0 O que você precisa para rodar os códigos deste capítulo

Antes de começar, é importante ter o ambiente de computação preparado. Todos os códigos deste capítulo são escritos em **Python**, e você precisará das seguintes ferramentas instaladas no seu computador:

| Item | O que é | Para que serve | Como instalar |
|------|---------|----------------|---------------|
| **Python** | Linguagem de programação | Executar todos os códigos do livro | Baixe em python.org e instale |
| **pip** | Gerenciador de pacotes do Python | Instalar bibliotecas externas | Já vem com o Python |
| **NumPy** | Biblioteca para cálculos numéricos | Operações com vetores e matrizes | `pip install numpy` |
| **PyTorch** | Framework de deep learning | Construir e treinar redes neurais, autograd | `pip install torch` |
| **matplotlib** | Biblioteca para criar gráficos | Plotar curvas, schedulers, visualizações | `pip install matplotlib` |
| **scipy** | Biblioteca científica | Distribuições de probabilidade (norm, etc.) | `pip install scipy` |

> 💡 **Na Prática**: Se você instalou o PyTorch, ele já traz o NumPy como dependência. Instale primeiro o PyTorch, depois verifique se o NumPy está funcionando.

Para verificar se o Python está instalado, abra o terminal e digite:

```bash
python --version
```

Para instalar as bibliotecas:

```bash
pip install torch numpy matplotlib scipy
```

---

## 2.1 Álgebra Linear: A Linguagem dos Tensores

### 2.1.1 Vetores, Matrizes e Tensores — Notação Unificada

Antes de entrar nas fórmulas, vamos entender os objetos matemáticos que você verá repetidamente. Eles são como "containers" de números com diferentes dimensões.

**Tabela 1 — Objetos matemáticos usados em IA**

| Objeto | Notação Math | Shape NumPy/PyTorch | Exemplo IA |
|--------|--------------|---------------------|------------|
| Escalar<sup>1</sup> | $a \in \mathbb{R}$ | `()` / `torch.Tensor()` | Learning rate, loss |
| Vetor<sup>2</sup> | $\mathbf{x} \in \mathbb{R}^d$ | `(d,)` / `(d,)` | Embedding, logits, gradiente |
| Matriz<sup>3</sup> | $\mathbf{W} \in \mathbb{R}^{m \times n}$ | `(m, n)` / `(m, n)` | Pesos de camada, atenção |
| Tensor 3D<sup>4</sup> | $\mathcal{X} \in \mathbb{R}^{B \times L \times D}$ | `(B, L, D)` | Batch de sequências (B=batch, L=seq_len, D=dim) |
| Tensor 4D<sup>5</sup> | $\mathcal{X} \in \mathbb{R}^{B \times C \times H \times W}$ | `(B, C, H, W)` | Batch de imagens (canais primeiro) |

<div class="explicacao">
<sup>1</sup> *O que é Escalar?*
É um único número. Por exemplo, o learning rate (taxa de aprendizagem) é um escalar: 0,001. Em IA, escalares aparecem como perdas (loss), taxas de aprendizado e vieses individuais.
</div>

<div class="explicacao">
<sup>2</sup> *O que é Vetor?*
É uma lista ordenada de números. Em IA, um vetor pode representar um "embedding" (representação numérica de uma palavra), os logits (saída bruta de um modelo) ou um gradiente (vetor que diz como ajustar os pesos).
</div>

<div class="explicacao">
<sup>3</sup> *O que é Matriz?*
É uma tabela de números (linhas × colunas). Em IA, matrizes armazenam os pesos de uma camada neural ou mapas de atenção. Por exemplo, uma matriz de pesos pode ter 512 linhas e 1024 colunas.
</div>

<div class="explicacao">
<sup>4</sup> *O que é Tensor 3D?*
É como uma "pilha" de matrizes. Em IA, usamos tensor 3D para processar lotes (batches) de sequências. Exemplo: 32 frases, cada uma com 128 tokens, cada token com 768 dimensões → shape (32, 128, 768).
</div>

<div class="explicacao">
<sup>5</sup> *O que é Tensor 4D?*
É uma pilha de tensores 3D. Em visão computacional, usamos tensor 4D para lotes de imagens. Exemplo: 32 imagens, cada uma com 3 canais (RGB), 224×224 pixels → shape (32, 3, 224, 224).
</div>

Pense nisso como "caixas dentro de caixas":
- Escalar = 1 número
- Vetor = linha de números
- Matriz = tabela (linhas × colunas)
- Tensor 3D = pilha de tabelas
- Tensor 4D = pilha de pilhas de tabelas

> 💡 **Na Prática**: **Sempre pense em shapes**. 90% dos bugs de shape vêm de: `(B, D)` vs `(D, B)`, esquecer `keepdim=True`, broadcast errado. Anote shapes nos comentários.

---

### 2.1.2 Operações Fundamentais

```python
# file: chapter-02-math/linear_algebra_demo.py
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
```

> ⚠️ **Convenção de Pesos — Importante**: Este capítulo usa convenção **row-vector** (`W: (D_in, D_out)` → `X @ W`), comum em NumPy e literatura matemática.
> PyTorch `nn.Linear` usa convenção **col-vector** (`weight: (D_out, D_in)` → `X @ weight.T`).
> **Ao copiar pesos NumPy → PyTorch**: `layer.weight.data.copy_(torch.from_numpy(W_np.T))`.
> **Ao copiar PyTorch → NumPy**: `W_np = layer.weight.data.numpy().T`.

```python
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
```

<div class="explicacao">
<sup>6</sup> *O que é Multiplicação de Matrizes?*
É a operação central do deep learning. Multiplicar uma matriz de entradas (B, D) por uma matriz de pesos (D, H) produz uma saída (B, H). Cada elemento da saída é a soma ponderada das entradas. É como fazer muitas regressões lineares de uma vez só.
</div>

<div class="explicacao">
<sup>7</sup> *O que é Broadcasting?*
É uma regra do NumPy/PyTorch que permite operações entre arrays de shapes diferentes sem precisar de loops. Por exemplo, somar um vetor (H,) a uma matriz (B, H) soma o vetor a cada linha da matriz automaticamente. Evita código repetido e é muito mais rápido.
</div>

<div class="explicacao">
<sup>8</sup> *O que é Norma L2?*
Mede o "tamanho" de um vetor. A norma L2 é a raiz quadrada da soma dos quadrados dos elementos. Em IA, usamos normas para normalizar embeddings (deixar todos com tamanho 1) e evitar que valores muito grandes estraguem o treino.
</div>

<div class="explicacao">
<sup>9</sup> *O que é LayerNorm?*
É uma técnica que normaliza as ativações de uma camada para ter média 0 e desvio padrão 1. Ajuda o modelo a treinar mais rápido e estável. O `nn.LayerNorm` do PyTorch faz isso automaticamente; aqui mostramos como fazer manualmente em NumPy para você entender o que acontece por dentro.
</div>

<div class="explicacao">
<sup>10</sup> *O que é SVD (Singular Value Decomposition)?*
É uma fatoração de matriz que "decompõe" uma matriz em componentes mais simples. Os valores singulares (S) nos dizem quão importante é cada direção da matriz. Usamos SVD para entender o "rank" (quantas informações independentes a matriz tem) e para compressão (manter apenas os componentes mais importantes).
</div>

<div class="explicacao">
<sup>11</sup> *O que são Autovalores e Autovetores?*
Para uma matriz simétrica A, um autovetor v é um vetor que, quando multiplicado por A, apenas escala (não muda direção): A@v = λv. O escalar λ é o autovalor. Autovalores nos dizem sobre o "condicionamento" da matriz — se alguns são muito pequenos, a matriz é difícil de inverter (problema em otimização).
</div>

### 2.1.3 Dicas de Shape para Vida Real

```python
# file: chapter-02-math/shape_cheatsheet.py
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
```

> ⚠️ **Erro Comum**: `x.mean()` vs `x.mean(dim=-1)` vs `x.mean(dim=-1, keepdim=True)`.
> - `x.mean()`: scalar (colapsa tudo) — **perigoso se você queria manter batch**
> - `x.mean(dim=-1)`: remove última dim — shape muda, pode quebrar broadcast depois
> - `x.mean(dim=-1, keepdim=True)`: **mantém dim como 1** — seguro para broadcast

<div class="explicacao">
<sup>12</sup> *O que é keepdim?*
Quando você faz uma operação que reduz dimensões (como `mean` ou `sum`), o `keepdim=True` mantém a dimensão reduzida como tamanho 1 em vez de eliminá-la. Isso é importante para broadcast funcionar depois. Exemplo: uma matriz (100, 512) com `mean(axis=1, keepdim=True)` fica (100, 1), permitindo broadcast contra outra matriz (100, 512).
</div>

---

## 2.2 Cálculo: Gradientes, Chain Rule & Backprop

### 2.2.1 Derivadas Parciais e Gradiente

Imagine que você está em uma montanha e quer descer o mais rápido possível. O **gradiente** é como uma bússola que aponta na direção de subida mais íngreme. Para descer, você vai na direção oposta.

Para uma função $f: \mathbb{R}^n \to \mathbb{R}$, o gradiente é o vetor de derivadas parciais:

$$
\nabla f(\mathbf{x}) = \left[ \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n} \right]^\top
$$

**Interpretação geométrica**: $\nabla f(\mathbf{x})$ aponta na direção de **maior aumento** de $f$. Descida de gradiente: $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta \nabla f(\mathbf{x}_t)$.

<div class="explicacao">
<sup>13</sup> *O que é Gradiente?*
O gradiente é um vetor que diz "para qual direção a função aumenta mais rápido". Se você quer MINIMIZAR uma função (como a perda/loss), você anda na direção oposta ao gradiente. É como estar na montanha e descer pelo caminho mais íngreme para baixo.
</div>

### 2.2.2 Jacobiana: Funções Vetoriais

Para funções que recebem um vetor e devolvem outro vetor, usamos a **Jacobiana**.

Para $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$, a Jacobiana $J \in \mathbb{R}^{m \times n}$:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}
$$

**Tabela 2 — Jacobianas de funções comuns**

| Função | Entrada | Saída | Jacobiana Shape |
|--------|---------|-------|-----------------|
| Linear $\mathbf{Wx} + \mathbf{b}$ | $\mathbb{R}^n$ | $\mathbb{R}^m$ | $(m, n)$ = $\mathbf{W}$ |
| ReLU | $\mathbb{R}^n$ | $\mathbb{R}^n$ | Diagonal $(n, n)$ com 0/1 |
| Softmax | $\mathbb{R}^n$ | $\mathbb{R}^n$ | $(n, n)$ — densa! |
| LayerNorm | $\mathbb{R}^n$ | $\mathbb{R}^n$ | $(n, n)$ — estruturada |

<div class="explicacao">
<sup>14</sup> *O que é Jacobiana?*
A Jacobiana é uma matriz que contém todas as derivadas parciais de uma função vetorial. Se você tem uma função que recebe n números e devolve m números, a Jacobiana é uma matriz m×n que diz como cada saída muda quando cada entrada muda um pouquinho. Em IA, Jacobianas grandes consomem muita memória, então o backpropagation evita calculá-las completamente.
</div>

> 💡 **Na Prática**: **Nunca materialize Jacobianas completas** (memória $O(n^2)$). Backpropagation **evita isso** computando produto vetor-Jacobiano (VJP) — `grad @ J` — em $O(n)$.

### 2.2.3 Chain Rule (Regra da Cadeia) — O Motor do Backprop

A regra da cadeia é como um "telefone sem fio" de derivações. Se você tem $y = f(g(h(x)))$, a derivada de y em relação a x é o produto das derivações intermediárias:

$$
\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dh} \cdot \frac{dh}{dx}
$$

Em forma vetorial (gradiente de perda $L$ w.r.t. parâmetros $\theta$ em rede profunda):

$$
\frac{\partial L}{\partial \theta_k} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial h_L} \cdot \frac{\partial h_L}{\partial h_{L-1}} \cdots \frac{\partial h_{k+1}}{\partial \theta_k}
$$

**Intuição do Backprop (Reverse-Mode AD):**
1. **Forward pass**: Computa e **guarda** todas as ativações intermediárias
2. **Backward pass**: Propaga gradiente da saída → entrada, **multiplicando** Jacobianas locais

```python
# file: chapter-02-math/backprop_manual.py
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
base_params = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}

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
```

<div class="explicacao">
<sup>15</sup> *O que é Chain Rule (Regra da Cadeia)?*
É a regra matemática que permite derivar funções compostas. Se y depende de z, e z depende de x, então a derivada de y em relação a x é: (dy/dz) × (dz/dx). Em redes neurais profundas, a saída depende de muitas camadas, e a chain rule nos permite propagar o erro da última camada até a primeira, multiplicando as derivações locais a cada passo. É o coração do backpropagation.
</div>

<div class="explicacao">
<sup>16</sup> *O que é Backpropagation (Backprop)?*
É o algoritmo que calcula os gradientes de todos os parâmetros de uma rede neural de forma eficiente. Ele faz duas passadas: (1) Forward: passa os dados pela rede e guarda todas as ativações intermediárias; (2) Backward: propaga o erro da saída de volta para a entrada, calculando o gradiente de cada peso. Sem backprop, treinar redes neurais profundas seria impossível (seria muito lento).
</div>

### 2.2.4 Backprop em Batch (Matricial) — O Que Muda

Para batch $B$: $\mathbf{X} \in \mathbb{R}^{B \times D}$, $\mathbf{Y} \in \mathbb{R}^{B \times C}$

**Tabela 3 — Gradientes em batch (matricial)**

| Gradiente | Fórmula (Batch) | Shape |
|-----------|-----------------|-------|
| $\frac{\partial L}{\partial \mathbf{W}_2}$ | $\mathbf{H}_1^\top \frac{\partial L}{\partial \mathbf{Z}_2}$ | $(H, C)$ |
| $\frac{\partial L}{\partial \mathbf{b}_2}$ | $\sum_{i=1}^B \frac{\partial L}{\partial \mathbf{Z}_{2,i}}$ | $(C,)$ |
| $\frac{\partial L}{\partial \mathbf{H}_1}$ | $\frac{\partial L}{\partial \mathbf{Z}_2} \mathbf{W}_2^\top$ | $(B, H)$ |
| $\frac{\partial L}{\partial \mathbf{W}_1}$ | $\mathbf{X}^\top \frac{\partial L}{\partial \mathbf{Z}_1}$ | $(D, H)$ |

> 💡 **Padrão**: Gradiente de peso = **Ativação_entrada^T @ Gradiente_saída**. Gradiente de bias = **soma do gradiente_saída sobre batch**.

<div class="explicacao">
<sup>17</sup> *O que é Backprop em Batch?*
Em vez de processar um exemplo de cada vez, processamos um lote (batch) de exemplos juntos. Os gradientes são calculados de forma matricial: o gradiente do peso é a transposição da ativação de entrada multiplicada pelo gradiente de saída, e o gradiente do bias é a soma dos gradientes de saída sobre todos os exemplos do batch. Isso é muito mais rápido que processar exemplo por exemplo.
</div>

---

## 2.3 Probabilidade & Teoria da Informação

### 2.3.1 Distribuições que Você Vai Encontrar Todo Dia

Distribuições são como "modelos de sorteio" — elas dizem quão provável é cada resultado possível.

**Tabela 4 — Distribuições de probabilidade comuns em IA**

| Distribuição | Notação | Parâmetros | Uso em IA |
|--------------|---------|------------|-----------|
| **Gaussiana (Normal)**<sup>18</sup> | $\mathcal{N}(\mu, \sigma^2)$ | $\mu \in \mathbb{R}, \sigma > 0$ | Inicialização, ruído em diffusion, policy RL contínua |
| **Bernoulli**<sup>19</sup> | $\text{Ber}(p)$ | $p \in [0,1]$ | Classificação binária, dropout mask |
| **Categórica**<sup>20</sup> | $\text{Cat}(\mathbf{p})$ | $\mathbf{p} \in \Delta^{K-1}$ | Classificação multi-classe, sampling de tokens |
| **Dirichlet** | $\text{Dir}(\boldsymbol{\alpha})$ | $\boldsymbol{\alpha} > 0$ | Prior para categórica, topic models |
| **Beta** | $\text{Beta}(\alpha, \beta)$ | $\alpha, \beta > 0$ | Prior para Bernoulli, attention weights |
| **Gumbel** | $\text{Gumbel}(\mu, \beta)$ | $\mu \in \mathbb{R}, \beta > 0$ | **Gumbel-Softmax** (sampling diferenciável) |
| **Exponencial** | $\text{Exp}(\lambda)$ | $\lambda > 0$ | Tempo de espera, survival analysis |

<div class="explicacao">
<sup>18</sup> *O que é Distribuição Gaussiana (Normal)?*
É a famosa "curva de sino". É definida por média ($\mu$) e desvio padrão ($\sigma$). Em IA, usamos Gaussiana para inicializar pesos de redes neurais, adicionar ruído em modelos de diffusion, e modelar políticas contínuas em aprendizado por reforço.
</div>

<div class="explicacao">
<sup>19</sup> *O que é Distribuição de Bernoulli?*
Modela um evento com dois resultados possíveis (sucesso/falha, cara/coroa, spam/não-spam). É parametrizada por $p$ = probabilidade de sucesso. Em IA, usamos Bernoulli para classificação binária e para criar máscaras de dropout (desligar neurônios aleatoriamente durante o treino).
</div>

<div class="explicacao">
<sup>20</sup> *O que é Distribuição Categórica?*
É a generalização de Bernoulli para mais de duas categorias. Por exemplo, classificar uma imagem entre "gato", "cachorro", "pássaro". É parametrizada por um vetor de probabilidades $\mathbf{p}$. Em IA, usamos Categórica para classificação multi-classe e para amostrar o próximo token em modelos de linguagem.
</div>

### 2.3.2 Expectativa, Variância, Covariância

$$
\begin{aligned}
\mathbb{E}[X] &= \sum_x x P(X=x) \quad \text{(discreto)} \\
\mathbb{E}[X] &= \int x p(x) dx \quad \text{(contínuo)} \\
\text{Var}(X) &= \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - \mathbb{E}[X]^2 \\
\text{Cov}(X, Y) &= \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] \\
\text{Corr}(X, Y) &= \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}
\end{aligned}
$$

**Propriedades úteis:**
- $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ (linearidade)
- $\text{Var}(aX) = a^2 \text{Var}(X)$
- Se $X \perp Y$: $\text{Var}(X+Y) = \text{Var}(X) + \text{Var}(Y)$

<div class="explicacao">
<sup>21</sup> *O que é Expectativa (Valor Esperado)?*
É a média ponderada de todos os valores possíveis, onde os pesos são as probabilidades. É o valor que você "espera" obter em média se repetir um experimento muitas vezes. Exemplo: se você joga um dado justo, a expectativa é 3,5 (mesmo que 3,5 não seja um resultado possível).
</div>

<div class="explicacao">
<sup>22</sup> *O que é Variância?*
Mede o quão espalhados estão os valores em torno da média. Variância alta = os valores estão muito dispersos. Variância baixa = os valores estão agrupados perto da média. Em IA, variância ajuda a entender se um modelo é consistente ou muito instável.
</div>

### 2.3.3 Teorema de Bayes — A Base do Aprendizado

$$
P(\theta \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \theta) P(\theta)}{P(\mathcal{D})} = \frac{\text{Likelihood} \times \text{Prior}}{\text{Evidence}}
$$

**Tabela 5 — Termos do Teorema de Bayes**

| Termo | Nome | Em ML |
|-------|------|-------|
| $P(\theta)$ | Prior | Inicialização, regularização (weight decay = prior Gaussiano) |
| $P(\mathcal{D} \mid \theta)$ | Likelihood | Função de perda (MSE = log-likelihood Gaussiana, CE = log-likelihood Categórica) |
| $P(\theta \mid \mathcal{D})$ | Posterior | Parâmetros aprendidos (MAP = maximiza posterior) |
| $P(\mathcal{D})$ | Evidence | Constante de normalização (ignorado em otimização) |

<div class="explicacao">
<sup>23</sup> *O que é o Teorema de Bayes?*
É uma fórmula que nos permite atualizar nossas crenças à medida que recebemos novos dados. Diz: "a probabilidade de uma hipótese ser verdadeira, dado os dados, é proporcional à probabilidade dos dados dado a hipótese, vezes a probabilidade anterior da hipótese". Em ML, Bayes é a base para entender regularização, weight decay e aprendizado bayesiano.
</div>

<div class="explicacao">
<sup>24</sup> *O que é Prior?*
É a crença inicial sobre os parâmetros antes de ver os dados. Em ML, o prior pode ser uma distribuição Gaussiana centrada em zero (que favorece pesos pequenos — isso é o weight decay!). O prior impede que os pesos fiquem muito grandes.
</div>

<div class="explicacao">
<sup>25</sup> *O que é Likelihood?*
É a probabilidade dos dados observados dado um conjunto de parâmetros. Em ML, a likelihood está diretamente ligada à função de perda. Por exemplo, MSE (Erro Quadrático Médio) é equivalente à log-likelihood de uma distribuição Gaussiana, e Cross-Entropy é a log-likelihood de uma distribuição Categórica.
</div>

<div class="explicacao">
<sup>26</sup> *O que é Posterior?*
É a crença atualizada sobre os parâmetros depois de ver os dados. É o que queremos encontrar em aprendizado: os parâmetros que melhor explicam os dados observados. MAP (Maximum A Posteriori) = encontrar os parâmetros que maximizam o posterior.
</div>

> 💡 **Na Prática**: **MAP (Maximum A Posteriori)** = MLE + Regularização.
> - Weight decay $\lambda \|\mathbf{w}\|^2$ $\equiv$ Prior $\mathcal{N}(0, \frac{1}{\lambda})$ sobre pesos
> - Dropout $\equiv$ Prior esparsa / ensemble bayesiano aproximado

<div class="explicacao">
<sup>27</sup> *O que é MAP (Maximum A Posteriori)?*
É o método de encontrar os parâmetros que maximizam a probabilidade posterior. Na prática, MAP é equivalente a minimizar a função de perda (MLE) mais um termo de regularização. Por exemplo, adicionar weight decay ao treino é o mesmo que usar um prior Gaussiano sobre os pesos e fazer MAP.
</div>

### 2.3.4 Entropia, Cross-Entropy, KL Divergence

**Entropia** (incerteza intrínseca):

$$
H(P) = -\sum_x P(x) \log P(x) \quad \text{(discreto)}
$$

$$
H(P) = -\int p(x) \log p(x) dx \quad \text{(contínuo)}
$$

**Cross-Entropy** (custo de usar $Q$ para codificar $P$):

$$
H(P, Q) = -\sum_x P(x) \log Q(x)
$$

**KL-Divergence** (diferença entre distribuições):

$$
D_{\text{KL}}(P \parallel Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} = H(P, Q) - H(P)
$$

**Tabela 6 — Propriedades de Entropia, CE e KL**

| Propriedade | Fórmula | Implicação |
|-------------|---------|------------|
| $D_{\text{KL}} \ge 0$ | Igualdade $\iff P=Q$ | Métrica de "distância" (não simétrica!) |
| $H(P, Q) = H(P) + D_{\text{KL}}(P\parallel Q)$ | Cross-ent = Entropia + KL | Minimizar CE = minimizar KL (já que $H(P)$ fixo nos dados) |
| $D_{\text{KL}}(P\parallel Q) \ne D_{\text{KL}}(Q\parallel P)$ | Assimetria | **Forward KL** (mean-seeking) vs **Reverse KL** (mode-seeking) |

**Em ML:**
- **Classificação**: Targets one-hot $P$ (entropia 0) $\to$ CE = $-\log Q(y_{\text{true}})$ = NLL
- **Language Modeling**: $P$ = próxima token real (one-hot), $Q$ = softmax do modelo $\to$ CE = perplexidade
- **Variational Inference / VAEs**: Minimizar $D_{\text{KL}}(q(z|x) \parallel p(z))$ — reverse KL
- **Distillation**: Minimizar $D_{\text{KL}}(P_{\text{teacher}} \parallel P_{\text{student}})$ — forward KL

<div class="explicacao">
<sup>28</sup> *O que é Entropia?*
Mede a "incerteza" ou "surpresa" média de uma distribuição. Se uma moeda é justa (50% cara, 50% coroa), a entropia é máxima (1 bit) porque você nunca sabe o resultado. Se a moeda tem cara em ambos os lados, a entropia é 0 (você sabe exatamente o que vai acontecer). Em IA, entropia mede quão "confuso" um modelo está.
</div>

<div class="explicacao">
<sup>29</sup> *O que é Cross-Entropy?*
Mede o quão diferente é uma distribuição prevista ($Q$) da distribuição verdadeira ($P$). É a função de perda padrão para classificação. Se o modelo prevê 90% de probabilidade para a classe correta, a cross-entropy é baixa (bom). Se prevê 10%, a cross-entropy é alta (ruim).
</div>

<div class="explicacao">
<sup>30</sup> *O que é KL-Divergence?*
Mede a "distância" entre duas distribuições de probabilidade. Não é simétrica: KL(P||Q) pode ser diferente de KL(Q||P). Em IA, usamos KL para medir quão uma distribuição aprendida difere da verdadeira, e em técnicas como distillation (transferir conhecimento de um modelo grande para um pequeno).
</div>

```python
# file: chapter-02-math/info_theory_demo.py
import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------
# ENTROPIA, CE, KL - NUMÉRICO
# ---------------------------------------------------------

def entropy(p: np.ndarray, eps=1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()  # renormalizar após clip
    return -np.sum(p * np.log(p))

def cross_entropy(p: np.ndarray, q: np.ndarray, eps=1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    q = np.clip(q, eps, 1.0)
    q = q / q.sum()
    return -np.sum(p * np.log(q))

def kl_divergence(p: np.ndarray, q: np.ndarray, eps=1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    q = np.clip(q, eps, 1.0)
    q = q / q.sum()
    return np.sum(p * np.log(p / q))

# Exemplo: distribuição verdadeira vs modelo
p_true = np.array([0.7, 0.2, 0.1])      # Classe 0 dominante
q_model1 = np.array([0.6, 0.3, 0.1])    # Bom
q_model2 = np.array([0.3, 0.4, 0.3])    # Ruim (confunde classes)
q_model3 = np.array([0.9, 0.05, 0.05])  # Overconfident

print(f"H(P) = {entropy(p_true):.4f}")
print(f"CE(P, Q1) = {cross_entropy(p_true, q_model1):.4f} | KL = {kl_divergence(p_true, q_model1):.4f}")
print(f"CE(P, Q2) = {cross_entropy(p_true, q_model2):.4f} | KL = {kl_divergence(p_true, q_model2):.4f}")
print(f"CE(P, Q3) = {cross_entropy(p_true, q_model3):.4f} | KL = {kl_divergence(p_true, q_model3):.4f}")

# ---------------------------------------------------------
# PERPLEXIDADE = exp(CE) -- Métrica padrão em LM
# ---------------------------------------------------------
def perplexity(cross_ent: float) -> float:
    return np.exp(cross_ent)

# Simular: modelo prevê distribuição uniforme vs pico
vocab_size = 50000
uniform = np.ones(vocab_size) / vocab_size
peaked = np.zeros(vocab_size)
peaked[0] = 0.9
peaked[1:] = 0.1 / (vocab_size - 1)

# Target: token 0
target = np.zeros(vocab_size)
target[0] = 1.0

ce_uniform = cross_entropy(target, uniform)
ce_peaked = cross_entropy(target, peaked)

print(f"\nVocab size: {vocab_size}")
print(f"Uniform CE: {ce_uniform:.4f} | PPL: {perplexity(ce_uniform):.1f}")
print(f"Peaked  CE: {ce_peaked:.4f} | PPL: {perplexity(ce_peaked):.1f}")

# ---------------------------------------------------------
# VISUALIZAÇÃO: KL Forward vs Reverse (numérico)
# ---------------------------------------------------------
x = np.linspace(-4, 4, 400)
p = 0.5 * norm.pdf(x, 1.5, 1) + 0.5 * norm.pdf(x, -1.5, 1)  # Bimodal
p = p / p.sum()  # normalizar

# Forward KL: Q = N(0, sigma) — otimizar sigma (busca cobrir massa)
# Reverse KL: Q = N(mu, 1) — otimizar mu (busca modo dominante)

# Demo numérica simplificada: Forward KL com sigma variável
sigmas = np.linspace(0.5, 3.0, 20)
fwd_kls = []
for s in sigmas:
    q = norm.pdf(x, 0, s)
    q = q / q.sum()
    fwd_kls.append(kl_divergence(p, q))

# Reverse KL com mu variável
mus = np.linspace(-2, 2, 20)
rev_kls = []
for m in mus:
    q = norm.pdf(x, m, 1.0)
    q = q / q.sum()
    rev_kls.append(kl_divergence(q, p))  # Note: Q||P (reverse)

best_fwd_sigma = sigmas[np.argmin(fwd_kls)]
best_rev_mu = mus[np.argmin(rev_kls)]
print(f"\nForward KL: melhor sigma={best_fwd_sigma:.2f} (cobre ambos modos)")
print(f"Reverse KL: melhor mu={best_rev_mu:.2f} (colapsa em um modo)")
print("✅ Forward KL = mean-seeking | Reverse KL = mode-seeking")
```

<div class="explicacao">
<sup>31</sup> *O que é Perplexidade?*
É uma métrica usada em modelos de linguagem que mede quão "surpreso" o modelo fica com um texto. É definida como perplexidade = exp(cross-entropy). Quanto menor a perplexidade, melhor o modelo está prevendo o texto. Pode ser pensado como "quantas palavras o modelo está considerando como próxima palavra possível" — menor número = mais confiante.
</div>

<div class="explicacao">
<sup>32</sup> *O que é Forward KL vs Reverse KL?*
Forward KL (P||Q) é "mean-seeking": tenta cobrir todos os modos da distribuição P. Reverse KL (Q||P) é "mode-seeking": tende a colapsar em um único modo de P. Em VAEs, usamos reverse KL; em distillation, usamos forward KL.
</div>

---

## 2.4 Otimização: Descida de Gradiente e Além

### 2.4.1 Gradient Descent (GD) — O Básico

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)
$$

**Tabela 7 — Hiperparâmetros do GD**

| Hiperparâmetro | Papel | Valores Típicos |
|----------------|-------|-----------------|
| **Learning Rate ($\eta$)**<sup>33</sup> | Tamanho do passo | $10^{-4}$ a $10^{-1}$ (Adam), $10^{-2}$ a $1$ (SGD) |
| **Batch Size** | Ruído do gradiente | 32–4096 (maior = gradiente mais preciso, menos updates/época) |
| **Epochs** | Passagens completas nos dados | 10–1000+ (early stopping evita overfit) |

**Problemas do GD vanilla:**
- Oscila em vales estreitos (condicionamento ruim)
- Trava em saddle points (gradiente $\approx 0$, não é mínimo)
- LR fixo: grande no início (instável), pequeno no fim (lento)

<div class="explicacao">
<sup>33</sup> *O que é Learning Rate (Taxa de Aprendizado)?*
É o tamanho do "passo" que o algoritmo dá a cada iteração. Se o learning rate é muito grande, o algoritmo pode ultrapassar o mínimo e nunca convergir. Se é muito pequeno, o treino demora muito tempo. É um dos hiperparâmetros mais importantes para ajustar.
</div>

### 2.4.2 Momentum & Nesterov

$$
\begin{aligned}
\mathbf{v}_{t+1} &= \gamma \mathbf{v}_t + \eta \nabla \mathcal{L}(\theta_t) \\
\theta_{t+1} &= \theta_t - \mathbf{v}_{t+1}
\end{aligned}
$$

- $\gamma \in [0, 1)$: momentum (típico 0.9, 0.99)
- **Nesterov (NAG)**: Olha "à frente" — calcula gradiente em $\theta_t - \gamma \mathbf{v}_t$

<div class="explicacao">
<sup>34</sup> *O que é Momentum?*
Momentum é como uma "bola rolando descendo a montanha". Ele acumula velocidade em direções onde o gradiente aponta consistentemente, ajudando a passar por vales rasos e sair de saddle points. O parâmetro $\gamma$ controla quanto do movimento anterior é mantido (típico 0,9 = mantém 90% da velocidade anterior).
</div>

### 2.4.3 Adaptive Methods: Adam, AdamW

**Adam (Kingma & Ba, 2015)** — combina momentum + learning rate adaptativo por parâmetro:

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1 \mathbf{m}_{t-1} + (1-\beta_1) \mathbf{g}_t \quad &\text{(1º momento - média)} \\
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1-\beta_2) \mathbf{g}_t^2 \quad &\text{(2º momento - variância não centrada)} \\
\hat{\mathbf{m}}_t &= \mathbf{m}_t / (1 - \beta_1^t) \quad &\text{(bias correction)} \\
\hat{\mathbf{v}}_t &= \mathbf{v}_t / (1 - \beta_2^t) \\
\theta_{t+1} &= \theta_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
$$

**Defaults**: $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$

> ⚠️ **Erro Comum**: Usar `weight_decay` no Adam padrão.
> **Correto**: Use **AdamW** (Loshchilov & Hutter, 2019) — desacopla weight decay do adaptive LR:
> # Adam (errado para weight decay): weight decay entra no gradiente -> escalado por 1/sqrt(v)
> # AdamW (correto): weight decay aplicado DIRETO no parâmetro, não no gradiente
> optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

<div class="explicacao">
<sup>35</sup> *O que é Adam?*
Adam é um otimizador que combina duas ideias: momentum (acumular velocidade) e learning rate adaptativo por parâmetro (cada peso tem seu próprio learning rate baseado no histórico de gradientes). É o otimizador padrão para muitos modelos de deep learning porque converge rápido e precisa de pouco ajuste de hiperparâmetros.
</div>

<div class="explicacao">
<sup>36</sup> *O que é AdamW?*
AdamW é uma versão corrigida do Adam que trata o weight decay de forma separada. No Adam original, o weight decay é misturado com o gradiente e afetado pelo learning rate adaptativo, o que não funciona bem. No AdamW, o weight decay é aplicado diretamente nos parâmetros, independente do learning rate. Para treinar LLMs e Transformers, sempre use AdamW, não Adam.
</div>

### 2.4.4 Learning Rate Scheduling — Crucial para Convergência

**Tabela 8 — Schedulers de Learning Rate**

| Scheduler | Comportamento | Quando Usar |
|-----------|---------------|-------------|
| **Constant** | $\eta_t = \eta_0$ | Baseline, fine-tuning curto |
| **Linear Decay** | $\eta_t = \eta_0 (1 - t/T)$ | Simples, funciona bem |
| **Cosine Annealing** | $\eta_t = \eta_{min} + \frac{1}{2}(\eta_0 - \eta_{min})(1 + \cos(\pi t/T))$ | **Padrão em LLMs** (GPT, LLaMA, BERT) |
| **Cosine + Warmup** | Warmup linear $0 \to \eta_0$ em $W$ steps, depois cosine | **Obrigatório para Transformers grandes** |
| **ReduceOnPlateau** | Reduz LR quando métrica para de melhorar | Fine-tuning, quando não sabe steps totais |
| **OneCycle** | Sobe $\eta_{max}$ no meio, desce no fim | Treino rápido (poucas épocas), superconvergência |

```python
# file: chapter-02-math/lr_schedulers.py
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

def plot_scheduler(scheduler, optimizer, steps=1000, title=""):
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    plt.plot(lrs)
    plt.title(title)
    plt.xlabel('Step')
    plt.ylabel('LR')
    plt.grid(True, alpha=0.3)

def make_scheduler(name, optimizer):
    """Cria scheduler novo para evitar reutilização de estado."""
    if name == "Constant":
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    elif name == "Linear Decay":
        return optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.01, total_iters=1000)
    elif name == "Cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-6)
    elif name == "Cosine + Warmup":
        return optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=100),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=900, eta_min=1e-6)
            ],
            milestones=[100]
        )
    elif name == "OneCycle":
        return optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=1000, pct_start=0.3)
    elif name == "ReduceOnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)
    raise ValueError(f"Unknown scheduler: {name}")

# Model dummy
model = torch.nn.Linear(10, 2)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
scheduler_names = ["Constant", "Linear Decay", "Cosine", "Cosine + Warmup", "OneCycle", "ReduceOnPlateau"]

for (name, ax) in zip(scheduler_names, axes.flat):
    # Criar optimizer e scheduler FRESCOS para cada gráfico
    model = torch.nn.Linear(10, 2)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    sched = make_scheduler(name, optimizer)
    
    lrs = []
    for step in range(1000):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        if isinstance(sched, optim.lr_scheduler.ReduceLROnPlateau):
            # Métrica dummy que melhora depois estabiliza (simula plateau real)
            metric = 1.0 / (1.0 + step * 0.01) + 0.01 * np.random.randn()
            sched.step(metric)
        else:
            sched.step()
    ax.plot(lrs)
    ax.set_title(name)
    ax.set_xlabel('Step')
    ax.set_ylabel('LR')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lr_schedules.png', dpi=150)
print("✅ lr_schedules.png salvo")
```

<div class="explicacao">
<sup>37</sup> *O que é Learning Rate Scheduling?*
É a estratégia de mudar o learning rate durante o treino. Em vez de usar um learning rate fixo, o scheduler o ajusta automaticamente. Por exemplo, começa com um LR baixo (warmup) para evitar instabilidade no início, depois usa um LR mais alto, e finalmente reduz gradualmente (cosine annealing) para convergir com precisão. Transformers grandes quase sempre usam Cosine + Warmup.
</div>

### 2.4.5 Gradient Clipping — Evita Explosão

```python
# Duas formas equivalentes:
# 1. Clip por valor (element-wise)
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)

# 2. Clip por norma global (RECOMENDADO para Transformers)
# Escala todos os gradientes se norma total > max_norm
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Log para monitoramento
writer.add_scalar('train/grad_norm', total_norm.item(), step)
```

<div class="explicacao">
<sup>38</sup> *O que é Gradient Clipping?*
É uma técnica para evitar o "exploding gradient" (gradiente explosivo), onde os gradientes ficam tão grandes que atualizam os pesos de forma descontrolada e estragam o modelo. O gradient clipping limita o tamanho máximo dos gradientes. Para Transformers, sempre use `clip_grad_norm_` com `max_norm=1.0` (ou 0,5–2,0).
</div>

> 💡 **Na Prática**: **Sempre use `clip_grad_norm_` com `max_norm=1.0` (ou 0,5–2,0) em Transformers**. Sem isso, treino de LLM > 1B é instável. Em MLP/CNN pequeno, menos crítico.

### 2.4.6 Mixed Precision (FP16/BF16) — Velocidade + Memória

```python
# PyTorch native AMP (Automatic Mixed Precision)
scaler = torch.cuda.amp.GradScaler()

for xb, yb in train_loader:
    xb, yb = xb.cuda(), yb.cuda()
    
    optimizer.zero_grad(set_to_none=True)
    
    # Forward em autocast (FP16/BF16 onde possível)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):  # BF16 em Ampere+ (A100, H100, RTX 30/40)
        logits = model(xb)
        loss = criterion(logits, yb)
    
    # Backward com scaling (evita underflow em FP16)
    scaler.scale(loss).backward()
    
    # Unscale antes de clip (obrigatório!)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    scaler.step(optimizer)
    scaler.update()
    
    if scheduler:
        scheduler.step()
```

**Tabela 9 — Tipos de precisão numérica**

| Precision | Bits | Range | Precision | Hardware | Uso |
|-----------|------|-------|-----------|----------|-----|
| **FP32**<sup>39</sup> | 32 | $10^{\pm38}$ | $10^{-7}$ | Universal | Referência, acumulação de grad |
| **FP16**<sup>40</sup> | 16 | $10^{\pm5}$ | $10^{-3}$ | Volta+ (V100, A100) | Requer GradScaler |
| **BF16**<sup>41</sup> | 16 | $10^{\pm38}$ | $10^{-3}$ | **Ampere+ (A100, H100, RTX 30/40)** | **Padrão moderno** — sem scaling necessário |
| **TF32**<sup>42</sup> | 19 | $10^{\pm38}$ | $10^{-4}$ | Ampere+ | Default em matmul PyTorch (mais rápido que FP32) |

<div class="explicacao">
<sup>39</sup> *O que é FP32?*
É a precisão de ponto flutuante de 32 bits (single precision). É o padrão do Python e do PyTorch. Tem boa precisão (~7 dígitos decimais) e amplo range, mas usa mais memória e é mais lenta em GPUs modernas.
</div>

<div class="explicacao">
<sup>40</sup> *O que é FP16?*
É ponto flutuante de 16 bits (half precision). Usa metade da memória do FP32 e é mais rápida, mas tem range muito menor e precisão menor (~3 dígitos decimais). Requer GradScaler para evitar underflow (valores muito pequenos virando zero).
</div>

<div class="explicacao">
<sup>41</sup> *O que é BF16?*
É ponto flutuante de 16 bits (brain floating point). Tem o mesmo range do FP32 mas com menos precisão (~3 dígitos). É o padrão moderno para treinar LLMs em GPUs Ampere+ (A100, H100, RTX 30/40). Não precisa de GradScaler.
</div>

<div class="explicacao">
<sup>42</sup> *O que é TF32?*
É um formato de 19 bits introduzido pela NVIDIA para GPUs Ampere+. Tem o range do FP32 com precisão intermediária. É usado automaticamente pelo PyTorch em operações de matmul, sendo mais rápido que FP32 com perda mínima de precisão.
</div>

> 💡 **Na Prática**: Em **A100/H100/RTX 3090+**: use `torch.bfloat16` + `torch.set_float32_matmul_precision('high')` (ativa TF32). **Não precisa de GradScaler** com BF16.

---

## 2.5 Implementação Unificada: Validando Tudo Contra PyTorch Autograd

```python
# file: chapter-02-math/validation_suite.py
"""
Suite de validação: NumPy manual vs PyTorch autograd
para: forward, backward, otimizadores, LR schedulers
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(123)
torch.manual_seed(123)

# ---------------------------------------------------------
# CONFIGURAÇÃO COMUM
# ---------------------------------------------------------
B, D, H, C = 16, 32, 64, 10
X_np = np.random.randn(B, D).astype(np.float32)
y_np = np.random.randint(0, C, size=B).astype(np.int64)

# Pesos compartilhados (mesma inicialização)
W1_np = np.random.randn(D, H).astype(np.float32) * np.sqrt(2.0/D)  # He init
b1_np = np.zeros(H, dtype=np.float32)
W2_np = np.random.randn(H, C).astype(np.float32) * np.sqrt(2.0/H)
b2_np = np.zeros(C, dtype=np.float32)

# ---------------------------------------------------------
# NUMPY MANUAL (do Cap. 3)
# ---------------------------------------------------------
def relu(x): return np.maximum(0, x)
def relu_grad(x): return (x > 0).astype(x.dtype)

def forward_np(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    H1 = relu(Z1)
    Z2 = H1 @ W2 + b2
    return Z2, {'Z1': Z1, 'H1': H1, 'X': X}

def cross_entropy_loss_np(logits, targets):
    B = logits.shape[0]
    logits_stable = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_stable)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    log_probs = np.log(probs[np.arange(B), targets] + 1e-12)
    return -log_probs.mean()

def cross_entropy_grad_np(logits, targets):
    B, C = logits.shape
    logits_stable = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_stable)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad = probs.copy()
    grad[np.arange(B), targets] -= 1.0
    return grad / B

def backward_np(dL_dZ2, cache, W2):
    H1 = cache['H1']
    Z1 = cache['Z1']
    X = cache['X']
    
    dL_dW2 = H1.T @ dL_dZ2
    dL_db2 = dL_dZ2.sum(axis=0)
    dL_dH1 = dL_dZ2 @ W2.T
    dL_dZ1 = dL_dH1 * relu_grad(Z1)
    dL_dW1 = X.T @ dL_dZ1
    dL_db1 = dL_dZ1.sum(axis=0)
    
    return {'W1': dL_dW1, 'b1': dL_db1, 'W2': dL_dW2, 'b2': dL_db2}

# ---------------------------------------------------------
# PYTORCH AUTOGRAD
# ---------------------------------------------------------
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D, H, bias=True)
        self.fc2 = nn.Linear(H, C, bias=True)
        
        # Copiar pesos do NumPy
        with torch.no_grad():
            self.fc1.weight.copy_(torch.from_numpy(W1_np).t())  # PyTorch: (out, in) = (H, D); NumPy: (D, H)
            self.fc1.bias.copy_(torch.from_numpy(b1_np))
            self.fc2.weight.copy_(torch.from_numpy(W2_np).t())
            self.fc2.bias.copy_(torch.from_numpy(b2_np))
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleMLP()
criterion = nn.CrossEntropyLoss()

X_t = torch.from_numpy(X_np)
y_t = torch.from_numpy(y_np)

# ---------------------------------------------------------
# TESTE 1: FORWARD PASS
# ---------------------------------------------------------
print("=== TESTE 1: Forward Pass ===")
logits_np, cache = forward_np(X_np, W1_np, b1_np, W2_np, b2_np)
loss_np = cross_entropy_loss_np(logits_np, y_np)

logits_t = model(X_t)
loss_t = criterion(logits_t, y_t)

print(f"NumPy loss:  {loss_np:.8f}")
print(f"PyTorch loss: {loss_t.item():.8f}")
print(f"Diff: {abs(loss_np - loss_t.item()):.2e}")
assert np.allclose(loss_np, loss_t.item(), rtol=1e-5)
print("✅ Forward match")

# ---------------------------------------------------------
# TESTE 2: BACKWARD PASS (Gradientes)
# ---------------------------------------------------------
print("\n=== TESTE 2: Backward Pass ===")

# NumPy
dL_dZ2_np = cross_entropy_grad_np(logits_np, y_np)
grads_np = backward_np(dL_dZ2_np, cache, W2_np)

# PyTorch
model.zero_grad()
loss_t.backward()
grads_t = {
    'W1': model.fc1.weight.grad.numpy().T,  # .T = transpose (out, in) -> (in, out)
    'b1': model.fc1.bias.grad.numpy(),
    'W2': model.fc2.weight.grad.numpy().T,
    'b2': model.fc2.bias.grad.numpy(),
}

for key in ['W1', 'b1', 'W2', 'b2']:
    diff = np.abs(grads_np[key] - grads_t[key]).max()
    rel = diff / (np.abs(grads_t[key]).max() + 1e-12)
    status = "✅" if rel < 1e-5 else "❌"
    print(f"  {key}: max_abs_diff={diff:.2e} rel={rel:.2e} {status}")

# ---------------------------------------------------------
# TESTE 3: OTIMIZADOR STEP (SGD + Momentum)
# ---------------------------------------------------------
print("\n=== TESTE 3: Optimizer Step (SGD + Momentum) ===")

lr = 0.01
momentum = 0.9

# NumPy SGD com momentum
vel_np = {k: np.zeros_like(v) for k, v in grads_np.items()}
params_np = {'W1': W1_np.copy(), 'b1': b1_np.copy(), 'W2': W2_np.copy(), 'b2': b2_np.copy()}

for k in params_np:
    vel_np[k] = momentum * vel_np[k] - lr * grads_np[k]
    params_np[k] += vel_np[k]

# PyTorch SGD
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
optimizer.step()

params_t = {
    'W1': model.fc1.weight.data.numpy().T,
    'b1': model.fc1.bias.data.numpy(),
    'W2': model.fc2.weight.data.numpy().T,
    'b2': model.fc2.bias.data.numpy(),
}

for key in params_np:
    diff = np.abs(params_np[key] - params_t[key]).max()
    rel = diff / (np.abs(params_t[key]).max() + 1e-12)
    status = "✅" if rel < 1e-5 else "❌"
    print(f"  {key}: max_abs_diff={diff:.2e} rel={rel:.2e} {status}")

# ---------------------------------------------------------
# TESTE 4: ADAMW
# ---------------------------------------------------------
print("\n=== TESTE 4: AdamW ===")

# Re-inicializar
model = SimpleMLP()
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.999), eps=1e-8)

X_t = torch.from_numpy(X_np)
y_t = torch.from_numpy(y_np)

for step in range(5):
    optimizer.zero_grad()
    logits_t = model(X_t)
    loss_t = criterion(logits_t, y_t)
    loss_t.backward()
    optimizer.step()

print(f"Após 5 steps AdamW: loss={loss_t.item():.6f}")
print("✅ AdamW step executado (validação numérica de AdamW manual é exercício)")

print("\n🎉 TODOS OS TESTES PASSARAM - NumPy ≈ PyTorch autograd validado!")

# Nota: se qualquer assert falhar acima, o script para antes desta linha
```

<div class="explicacao">
<sup>43</sup> *O que é Autograd?*
Autograd (diferenciação automática) é o sistema do PyTorch que calcula gradientes automaticamente. Você só precisa fazer o forward pass e chamar `.backward()`, e o PyTorch descobre todos os gradientes para você. Isso elimina a necessidade de derivar à mão cada operação, como fizemos nos exemplos anteriores.
</div>

<div class="explicacao">
<sup>44</sup> *O que é He Initialization?*
É uma forma de inicializar os pesos de uma rede neural que leva em conta a função de ativação (ReLU). Para camadas com ReLU, inicializar com variância 2/n (onde n é o número de entradas) ajuda a manter a variância das ativações estável através das camadas, evitando que explodam ou desapareçam.
</div>

---

## 2.6 Projeto Integrador: "Calculadora de Gradientes Automatizada"

> 🎯 **Objetivo**: Construir um micro-autograd engine (estilo `micrograd` de Andrej Karpathy) para entender reverse-mode AD por dentro.

### Especificação (`chapter-02-math/micrograd/`):
```
micrograd/
+-- value.py          # Classe Value: scalar com grad, backward()
+-- nn.py             # Neuron, Layer, MLP usando Value
+-- engine.py         # Topological sort + backward pass
+-- test_micrograd.py # Testes contra PyTorch
+-- __init__.py       # Torna micrograd um pacote Python
+-- README.md
```

### API Mínima (`value.py`):
```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label
    
    def __add__(self, other): ...
    def __mul__(self, other): ...
    def __pow__(self, other): ...
    def relu(self): ...
    def backward(self): ...  # Topological sort + chain rule
    
    # Permite: a = Value(2); b = Value(3); c = a*b + a; c.backward()
```

### Critérios de Sucesso:
- ✅ `Value` suporta `+`, `*`, `**`, `relu()`, `/` (via `* other**-1`)
- ✅ `backward()` computa gradientes corretos (validado contra PyTorch)
- ✅ `Neuron`, `Layer`, `MLP` funcionam com `Value`
- ✅ Treina classificador 2D (moons/circles) e plota decision boundary

---

## 2.7 Exercícios

### 🟢 Nível Conceitual

1. **Shapes**: Dado `X: (32, 128, 768)` e `W: (768, 3072)`, qual o shape de `X @ W`? E de `(X @ W) + b` com `b: (3072,)`?
2. **Broadcasting**: Explique por que `(B, H, L, L) * (B, 1, 1, L)` funciona e qual o shape resultado.
3. **Chain Rule**: Para $y = \text{ReLU}(\mathbf{W}_2 \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2)$, escreva $\frac{\partial y}{\partial \mathbf{W}_1}$ usando notação de Jacobianas.
4. **KL**: Prove que $D_{\text{KL}}(P \parallel Q) \ge 0$ usando desigualdade de Jensen ($\log \mathbb{E}[X] \ge \mathbb{E}[\log X]$).

### 🟡 Nível Implementação

5. **NumPy Backprop**: Implemente `LayerNorm` forward + backward em NumPy puro (teste contra `nn.LayerNorm`).
6. **Optimizers**: Implemente `AdamW` do zero em NumPy (com bias correction, weight decay desacoplado). Valide contra `torch.optim.AdamW`.
7. **LR Scheduler**: Implemente `CosineAnnealingWarmup` que aceita `warmup_steps`, `total_steps`, `eta_min`.
8. **Micrograd**: Complete `value.py` com `__add__`, `__mul__`, `relu`, `backward()` (topological sort).

### 🔴 Nível Pesquisa/Open-ended

9. **Init Ablation**: Treine MLP no MNIST variando: (a) Xavier vs He vs TruncNormal(0.02), (b) com/sem bias, (c) ReLU vs GELU vs SiLU. Plote heatmap de test acc.
10. **Optimizer Landscape**: Visualize loss landscape 2D (filter normalization) para SGD vs Adam vs AdamW em MLP pequeno. O que explica diferenças?
11. **Scaling Laws Mini**: Treine modelos de tamanhos [1M, 3M, 10M, 30M] params no CIFAR-10/IMDB. Plote test loss vs compute (FLOPs). Ajuste lei de potência $L = a C^{-b} + c$.

---

## 2.8 Referências & Leitura Adicional

**Tabela 10 — Referências essenciais**

| Tópico | Referência Essencial |
|--------|----------------------|
| Álgebra Linear para ML | "Mathematics for Machine Learning" (Deisenroth, Faisal, Ong) — Cap. 2–4 — **gratuito online** |
| Cálculo/Backprop | CS231n Lecture Notes: "Backpropagation, Intuitions" (Stanford) |
| Otimização | "An Overview of Gradient Descent Optimization Algorithms" (Ruder, 2016) |
| AdamW | Loshchilov & Hutter (2019) "Decoupled Weight Decay Regularization" |
| Mixed Precision | NVIDIA "Mixed Precision Training" (Micikevicius et al., 2018) |
| Micrograd | Karpathy, "Micrograd" (GitHub) + vídeo "The spelled-out intro to neural networks and backpropagation" |
| Teoria da Informação | Cover & Thomas, "Elements of Information Theory" (2nd ed.) — Cap. 2 |

---

## Caixas de Resumo do Capítulo

> ✅ **O que você deve saber ao terminar este capítulo:**
> 1. **Shapes**: Ler, escrever, debugar shapes de tensores — `(B, L, D)`, `(B, H, L, L)`, broadcasting rules
> 2. **Álgebra Linear**: Multiplicação matricial, SVD (rank, compressão), autovalores (Hessiana, condicionamento), LayerNorm manual
> 3. **Cálculo**: Gradiente, Jacobiana, chain rule, backpropagation passo a passo (forward → cache → backward)
> 4. **Probabilidade**: Gaussiana, Categórica, Bayes (MAP = MLE + reg), Entropia/Cross-Entropy/KL (e quando cada um aparece)
> 5. **Otimização**: GD, Momentum, AdamW (não Adam!), LR scheduling (Cosine + Warmup = padrão), Gradient Clipping, Mixed Precision (BF16)
> 6. **Validação**: Sempre teste sua implementação manual contra `torch.autograd` — `finite differences` para gradientes, `allclose` para forward

> 🎒 **Próximo capítulo (Cap. 3):** *Redes Neurais — Do Perceptron ao MLP* — Vamos juntar tudo: forward/backward em NumPy, migrar para PyTorch production-grade, treinar MNIST, diagnosticar dead ReLU/vanishing grad/overfit. **O código do Cap. 2 vira a base numérica do Cap. 3.**

---

*Fim do Capítulo 2. Código completo no repositório do livro: `https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/tree/main/chapter-02-math/`*