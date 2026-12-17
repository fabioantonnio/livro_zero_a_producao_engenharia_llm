"""
Bloco Mamba (State Space Model).

Implementação simplificada em PyTorch puro. Para uso em produção, recomenda-se
o pacote `mamba-ssm` com kernels CUDA otimizados.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class MambaConfig:
    d_model: int = 2560
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int = 32
    conv_bias: bool = True
    bias: bool = False


class MambaBlock(nn.Module):
    """
    Bloco Mamba: SSM com seleção dependente de input e scan paralelo.

    Args:
        config: configuração do Mamba.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.d_inner = config.expand * config.d_model

        # Projeção de entrada
        self.in_proj = nn.Linear(config.d_model, self.d_inner * 2, bias=config.bias)

        # Conv1D local causal
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=config.d_conv,
            groups=self.d_inner,
            bias=config.conv_bias,
            padding=config.d_conv - 1,
        )

        # Projeção para parâmetros SSM
        self.x_proj = nn.Linear(
            self.d_inner, config.dt_rank + 2 * config.d_state, bias=False
        )
        self.dt_proj = nn.Linear(config.dt_rank, self.d_inner, bias=True)

        # Parâmetro A (escala log)
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(
            self.d_inner, 1
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Projeção de saída
        self.out_proj = nn.Linear(self.d_inner, config.d_model, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor de entrada (batch_size, seq_len, d_model)

        Returns:
            tensor de saída (batch_size, seq_len, d_model)
        """
        batch_size, L, D = x.shape

        # Projeção de entrada e split
        xz = self.in_proj(x)  # (B, L, 2 * d_inner)
        x, z = xz.chunk(2, dim=-1)

        # Conv1D causal
        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]
        x = x.transpose(1, 2)  # (B, L, d_inner)
        x = F.silu(x)

        # Parâmetros SSM
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2 * d_state)
        dt, B_param, C = x_dbl.split(
            [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)

        # Discretização
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # Selective scan simplificado (loop sequencial)
        y = self.selective_scan(x, dt, A, B_param, C)

        # Gate + saída
        y = y * F.silu(z)
        out = self.out_proj(y)

        return out

    def selective_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_param: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """
        Selective scan simplificado (loop sequencial).

        Args:
            x: (B, L, d_inner)
            dt: (B, L, d_inner)
            A: (d_inner, d_state)
            B_param: (B, L, d_state)
            C: (B, L, d_state)

        Returns:
            y: (B, L, d_inner)
        """
        B_batch, L, D = x.shape
        N = A.shape[1]

        # Expandir dimensões para broadcast
        dt = dt.unsqueeze(-1)  # (B, L, D, 1)
        A = A.unsqueeze(0).unsqueeze(0)  # (1, 1, D, N)
        B_param = B_param.unsqueeze(2)  # (B, L, 1, N)
        C = C.unsqueeze(2)  # (B, L, 1, N)

        # Discretização
        dA = torch.exp(dt * A)  # (B, L, D, N)
        dB = dt * B_param  # (B, L, D, N)

        # Scan sequencial
        h = torch.zeros(B_batch, D, N, device=x.device, dtype=x.dtype)
        ys = []

        for i in range(L):
            h = dA[:, i] * h + dB[:, i] * x[:, i].unsqueeze(-1)
            y_i = (h * C[:, i]).sum(dim=-1)  # (B, D)
            ys.append(y_i)

        return torch.stack(ys, dim=1)  # (B, L, D)