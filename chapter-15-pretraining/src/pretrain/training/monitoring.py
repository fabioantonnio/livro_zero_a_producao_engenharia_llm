"""
Monitoramento de Pré-treino: Loss, Grad Norms, Throughput, MFU
"""

import time
import torch
import torch.distributed as dist
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class TrainingMetrics:
    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    param_norm: float
    tokens_per_sec: float
    mfu: float
    memory_allocated: float
    memory_reserved: float
    epoch: int


class TrainingMonitor:
    def __init__(
        self,
        model,
        optimizer,
        config: dict,
        rank: int,
        world_size: int,
    ):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.rank = rank
        self.world_size = world_size
        
        self.history: List[TrainingMetrics] = []
        
        self.tokens_seen = 0
        self.step_times = []
        self.start_time = time.time()
        
        self.flops_per_token = self._estimate_flops_per_token()
    
    def _estimate_flops_per_token(self) -> float:
        """Estima FLOPs per token (6 * N para Transformer)"""
        total_params = sum(p.numel() for p in self.model.parameters())
        return 6 * total_params
    
    def record_step(
        self,
        step: int,
        loss: float,
        grad_norm: float,
        tokens_in_batch: int,
        epoch: int,
    ):
        """Registra métricas do step"""
        current_time = time.time()
        self.step_times.append(current_time)
        
        if len(self.step_times) > 100:
            self.step_times.pop(0)
        
        self.tokens_seen += tokens_in_batch * self.world_size
        
        if len(self.step_times) >= 2:
            elapsed = self.step_times[-1] - self.step_times[0]
            tokens_per_sec = (
                tokens_in_batch * self.world_size * len(self.step_times)
            ) / elapsed
        else:
            tokens_per_sec = 0
        
        peak_flops = self._get_peak_flops()
        achieved_flops = tokens_per_sec * self.flops_per_token
        mfu = achieved_flops / peak_flops if peak_flops > 0 else 0
        
        param_norm = 0.0
        for p in self.model.parameters():
            param_norm += p.data.norm(2).item() ** 2
        param_norm = param_norm ** 0.5
        
        mem_alloc = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        
        lr = self.optimizer.param_groups[0]['lr']
        
        metrics = TrainingMetrics(
            step=step,
            loss=loss,
            learning_rate=lr,
            grad_norm=grad_norm,
            param_norm=param_norm,
            tokens_per_sec=tokens_per_sec,
            mfu=mfu,
            memory_allocated=mem_alloc,
            memory_reserved=mem_reserved,
            epoch=epoch,
        )
        
        if self.rank == 0:
            self.history.append(metrics)
            self._log_metrics(metrics)
    
    def _get_peak_flops(self) -> float:
        """Peak BF16 TFLOPs para GPUs comuns"""
        gpu_flops = {
            'A100': 312e12,
            'A100-80GB': 312e12,
            'H100': 756e12,
            'H100-80GB': 756e12,
            'V100': 125e12,
            'RTX3090': 71e12,
            'RTX4090': 165e12,
        }
        gpu_name = torch.cuda.get_device_name(0)
        for k, v in gpu_flops.items():
            if k in gpu_name:
                return v * torch.cuda.device_count()
        return 312e12 * torch.cuda.device_count()
    
    def _log_metrics(self, m: TrainingMetrics):
        print(
            f"Step {m.step:6d} | "
            f"Loss: {m.loss:.4f} | "
            f"LR: {m.learning_rate:.2e} | "
            f"GradNorm: {m.grad_norm:.3f} | "
            f"Tok/s: {m.tokens_per_sec:,.0f} | "
            f"MFU: {m.mfu*100:.2f}% | "
            f"Mem: {m.memory_allocated:.1f}GB | "
            f"Epoch: {m.epoch}"
        )


class WandbLogger:
    def __init__(self, project: str, config: dict, rank: int):
        self.rank = rank
        if rank == 0:
            import wandb
            wandb.init(project=project, config=config)
            self.wandb = wandb
        else:
            self.wandb = None
    
    def log(self, metrics: TrainingMetrics, step: int):
        if self.rank == 0 and self.wandb:
            self.wandb.log(
                {
                    "loss": metrics.loss,
                    "learning_rate": metrics.learning_rate,
                    "grad_norm": metrics.grad_norm,
                    "param_norm": metrics.param_norm,
                    "tokens_per_sec": metrics.tokens_per_sec,
                    "mfu_percent": metrics.mfu * 100,
                    "memory_gb": metrics.memory_allocated,
                    "epoch": metrics.epoch,
                },
                step=metrics.step,
            )
    
    def log_gradients(self, model, step: int):
        if self.rank == 0 and self.wandb:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    self.wandb.log(
                        {
                            f"grad_norm/{name}": param.grad.norm().item(),
                            f"param_norm/{name}": param.data.norm().item(),
                        },
                        step=step,
                    )
    
    def finish(self):
        if self.rank == 0 and self.wandb:
            self.wandb.finish()
