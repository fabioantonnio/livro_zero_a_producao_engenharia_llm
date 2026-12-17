"""
Otimização para Pré-treino: AdamW, Cosine+Warmup, WD, Gradient Clipping
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import math


def create_optimizer(
    model,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple = (0.9, 0.95),
    eps: float = 1e-8,
):
    """
    AdamW com weight decay decoupled (não afeta LR adaptativo)
    """
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or 'bias' in name or 'norm' in name.lower() or 'ln' in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optimizer_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]
    
    return optim.AdamW(optimizer_groups, lr=lr, betas=betas, eps=eps)


def get_cosine_warmup_scheduler(
    optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    """
    Linear warmup → Cosine decay até min_lr
    """
    def lr_lambda(step: int):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
    
    return LambdaLR(optimizer, lr_lambda)


def get_warmup_cosine_constant_scheduler(
    optimizer,
    warmup_steps: int,
    constant_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    """
    Warmup → Cosine → Constant (hold min_lr)
    """
    def lr_lambda(step: int):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        elif step < warmup_steps + constant_steps:
            progress = (step - warmup_steps) / max(1, constant_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
        else:
            return min_lr_ratio
    
    return LambdaLR(optimizer, lr_lambda)


def clip_gradients(model, max_norm: float = 1.0, norm_type: float = 2.0):
    """
    Clip gradient norm (global norm clipping)
    """
    return torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_norm,
        norm_type=norm_type,
        error_if_nonfinite=True
    )


class WeightDecayScheduler:
    def __init__(
        self,
        optimizer,
        initial_wd: float,
        final_wd: float,
        total_steps: int,
        start_step: int = 0,
    ):
        self.optimizer = optimizer
        self.initial_wd = initial_wd
        self.final_wd = final_wd
        self.total_steps = total_steps
        self.start_step = start_step
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        if self.current_step < self.start_step:
            return
        
        progress = min(
            1.0,
            (self.current_step - self.start_step) / max(1, self.total_steps - self.start_step)
        )
        
        wd = self.initial_wd + (self.final_wd - self.initial_wd) * (
            1 - math.cos(math.pi * progress)
        ) / 2
        
        for group in self.optimizer.param_groups:
            if group['weight_decay'] > 0:
                group['weight_decay'] = wd
