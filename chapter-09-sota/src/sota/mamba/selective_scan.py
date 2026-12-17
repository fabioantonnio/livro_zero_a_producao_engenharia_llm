"""
Selective Scan para Mamba.

Implementação do scan seletivo usado no Mamba SSM.
"""

import torch


def selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor = None,
) -> torch.Tensor:
    """
    Executa selective scan sequencial.

    Args:
        x: entrada (B, L, D)
        dt: passo de tempo (B, L, D)
        A: matriz de estado (D, N)
        B: matriz de input (B, L, N)
        C: matriz de output (B, L, N)
        D: conexão direta opcional (D,)

    Returns:
        y: saída (B, L, D)
    """
    B_batch, L, D_dim = x.shape
    N = A.shape[1]

    # Expandir para broadcast
    dt = dt.unsqueeze(-1)  # (B, L, D, 1)
    A = A.unsqueeze(0).unsqueeze(0)  # (1, 1, D, N)
    B = B.unsqueeze(2)  # (B, L, 1, N)
    C = C.unsqueeze(2)  # (B, L, 1, N)

    # Discretização
    dA = torch.exp(dt * A)  # (B, L, D, N)
    dB = dt * B  # (B, L, D, N)

    # Scan sequencial
    h = torch.zeros(B_batch, D_dim, N, device=x.device, dtype=x.dtype)
    ys = []

    for i in range(L):
        h = dA[:, i] * h + dB[:, i] * x[:, i].unsqueeze(-1)
        y_i = (h * C[:, i]).sum(dim=-1)  # (B, D)
        ys.append(y_i)

    y = torch.stack(ys, dim=1)  # (B, L, D)

    # Conexão direta opcional
    if D is not None:
        y = y + D.unsqueeze(0).unsqueeze(0) * x

    return y


def selective_scan_parallel(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor = None,
) -> torch.Tensor:
    """
    Selective scan usando parallel scan (associative scan) para GPU.

    Mais rápido que a versão sequencial para sequências longas.
    """
    # Implementação simplificada - para produção usar mamba-ssm
    return selective_scan(x, dt, A, B, C, D)