"""
Pruning: Magnitude, Wanda, SparseGPT, N:M Structured
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict


# ---------------------------------------------------------
# MAGNITUDE PRUNING
# ---------------------------------------------------------
def magnitude_prune(model: nn.Module, sparsity: float = 0.5) -> nn.Module:
    """
    Magnitude-based unstructured pruning
    Remove pesos com menor magnitude
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            k = max(1, int(weight.numel() * sparsity))
            threshold = weight.abs().kthvalue(k).values
            mask = (weight.abs() > threshold).float()

            # Apply mask
            module.weight.data.mul_(mask)
            # Register mask para forward
            module.register_buffer('prune_mask', mask)

            # Modify forward
            original_forward = module.forward
            def pruned_forward(x):
                weight = module.weight * module.prune_mask
                return F.linear(x, weight, module.bias)
            module.forward = pruned_forward

    return model


# ---------------------------------------------------------
# WANDA PRUNING (Sun et al., 2023)
# ---------------------------------------------------------
class WandaPruner:
    """
    Wanda: Pruning by Weight AND Activation
    Score = |W| * |X| (weight * activation magnitude)
    """

    def __init__(self, sparsity: float = 0.5):
        self.sparsity = sparsity
        self.act_scales = {}

    def calibrate(self, model, dataloader, nsamples=128):
        """Coleta activation magnitudes"""
        def hook(name):
            def hook_fn(module, input, output):
                x = input[0]
                if x.dim() == 3:
                    x = x.reshape(-1, x.size(-1))
                # Mean abs per channel
                scale = x.abs().mean(dim=0)  # (in_features,)
                if module not in self.act_scales:
                    self.act_scales[module] = scale
                else:
                    self.act_scales[module] = torch.max(self.act_scales[module], scale)
            return hook

        handles = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                h = module.register_forward_hook(hook(name))
                handles.append(h)

        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= nsamples:
                    break
                model(**batch)

        for h in handles:
            h.remove()

    def prune(self, model):
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module in self.act_scales:
                weight = module.weight.data
                act_scale = self.act_scales[module].to(weight.device)

                # Wanda score = |W| * |X|
                scores = weight.abs() * act_scale.view(1, -1)

                # Prune by sparsity
                threshold = scores.kthvalue(int(scores.numel() * self.sparsity)).values
                mask = (scores > threshold).float()

                module.weight.data.mul_(mask)
                module.register_buffer('prune_mask', mask)

                # Modify forward
                orig_forward = module.forward
                def pruned_forward(x, mask=module.prune_mask):
                    return F.linear(x, module.weight * mask, module.bias)
                module.forward = pruned_forward


# ---------------------------------------------------------
# SPARSEGPT (Frantar & Alistarh, 2023)
# ---------------------------------------------------------
class SparseGPTPruner:
    """
    SparseGPT: Optimal pruning via Hessian approximation
    One-shot pruning com optimal brain surgeon
    """

    def __init__(self, sparsity: float = 0.5, block_size: int = 128):
        self.sparsity = sparsity
        self.block_size = block_size

    def prune_layer(self, weight: torch.Tensor, hessian_inv: torch.Tensor) -> torch.Tensor:
        """
        Optimal Brain Surgeon (OBS) approximation
        """
        # Simplified: usa magnitude com Hessian correction
        # Real SparseGPT usa OBS exato ou aproximacao diagonal
        pass

# ---------------------------------------------------------
# N:M STRUCTURED PRUNING
# ---------------------------------------------------------
def nm_structured_prune(
    model: nn.Module,
    n: int = 2,
    m: int = 4,
    strategy: str = "magnitude",  # "magnitude", "wanda"
) -> nn.Module:
    """
    N:M Structured Pruning
    Mantem N pesos a cada M (ex: 2:4 = 50% sparsity)
    Hardware-friendly (Hopper 2:4 support)
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            out_features, in_features = weight.shape

            # Reshape para grupos de M
            assert in_features % m == 0, f"in_features {in_features} not divisible by m={m}"

            weight_groups = weight.reshape(out_features, -1, m)  # (out, groups, m)

            if strategy == "magnitude":
                scores = weight_groups.abs()
            elif strategy == "wanda":
                # Precisa act_scales
                pass

            # Top-N por grupo
            _, topk_indices = scores.topk(n, dim=-1)

            # Create mask
            mask = torch.zeros_like(weight_groups)
            mask.scatter_(-1, topk_indices, 1.0)
            mask = mask.reshape(out_features, in_features)

            module.weight.data.mul_(mask)
            module.register_buffer('nm_mask', mask)

            # Forward com mask
            orig_forward = module.forward
            def nm_forward(x, mask=module.nm_mask):
                return F.linear(x, module.weight * mask, module.bias)
            module.forward = nm_forward

    return model


# ---------------------------------------------------------
# GRADUAL PRUNING (Polynomial schedule)
# ---------------------------------------------------------
class GradualPruner:
    """
    Gradual Pruning: Aumenta sparsity gradualmente durante treino
    Polynomial schedule: s(t) = s_f * (1 - (1 - t/T)^3)
    """

    def __init__(self, model, final_sparsity: float = 0.5,
                 start_step: int = 0, end_step: int = 10000):
        self.model = model
        self.final_sparsity = final_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.current_step = 0

    def get_sparsity(self, step: int) -> float:
        if step < self.start_step:
            return 0.0
        if step >= self.end_step:
            return self.final_sparsity

        progress = (step - self.start_step) / (self.end_step - self.start_step)
        # Polynomial schedule
        return self.final_sparsity * (1 - (1 - progress) ** 3)

    def step(self):
        self.current_step += 1
        sparsity = self.get_sparsity(self.current_step)

        # Apply pruning
        for module in self.model.modules():
            if isinstance(module, nn.Linear) and hasattr(module, 'prune_mask'):
                # Update mask based on current sparsity
                weight = module.weight.data
                threshold = weight.abs().kthvalue(
                    int(weight.numel() * sparsity)
                ).values
                module.prune_mask = (weight.abs() > threshold).float()
