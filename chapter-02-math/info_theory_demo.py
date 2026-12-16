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