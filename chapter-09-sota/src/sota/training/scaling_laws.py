"""
Leis de Escala (Scaling Laws) para LLMs.

Implementa fórmulas de Kaplan et al. (2020) e Chinchilla (Hoffmann et al., 2022)
para prever perda com base em parâmetros, dados e compute.
"""

import math


def kaplan_loss(N: int, D: int, a: float = 0.33, b: float = 0.29, c: float = 1.82) -> float:
    """
    Lei de escala de Kaplan et al. (2020).

    L = a * N^(-alpha) + b * D^(-beta) + c

    Args:
        N: número de parâmetros
        D: número de tokens de treino
        a, b, c: constantes empíricas

    Returns:
        perda prevista
    """
    return a * (N ** -0.33) + b * (D ** -0.29) + c


def chinchilla_optimal_N_D(C: float) -> tuple:
    """
    Calcula parâmetros e dados ótimos segundo Chinchilla.

    Para compute C, alocar:
        N ≈ 0.6 * C^0.5 parâmetros
        D ≈ 0.4 * C^0.5 tokens

    Args:
        C: orçamento de compute (FLOPs)

    Returns:
        (N, D) tupla com parâmetros e tokens ótimos
    """
    N = 0.6 * (C ** 0.5)
    D = 0.4 * (C ** 0.5)
    return N, D


def compute_optimal_loss(C: float) -> float:
    """
    Calcula perda ótima para um orçamento de compute usando Chinchilla.

    Args:
        C: orçamento de compute

    Returns:
        perda prevista
    """
    N, D = chinchilla_optimal_N_D(C)
    return kaplan_loss(N, D)


def training_steps_from_compute(C: float, d_model: int, seq_len: int) -> int:
    """
    Estima número de steps de treino dado compute e dimensões do modelo.

    Args:
        C: orçamento de compute
        d_model: dimensão do modelo
        seq_len: comprimento da sequência

    Returns:
        número estimado de steps
    """
    flops_per_token = 6 * d_model * seq_len
    return int(C / flops_per_token)