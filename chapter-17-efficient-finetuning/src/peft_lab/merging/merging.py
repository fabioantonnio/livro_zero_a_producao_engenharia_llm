"""
Model Merging: Task Arithmetic, TIES, DARE, SLERP, RegMean
"""

import torch
import torch.nn as nn
import copy
from typing import List, Dict
import numpy as np


# ---------------------------------------------------------
# TASK ARITHMETIC (Ilharco et al., 2022)
# ---------------------------------------------------------
def task_arithmetic_merge(
    base_model: nn.Module,
    finetuned_models: List[nn.Module],
    scaling_coef: float = 1.0,
) -> nn.Module:
    """
    Task Arithmetic: theta_merged = theta_base + lambda * sum(theta_ft - theta_base)
    """
    merged_model = copy.deepcopy(base_model)

    base_state = base_model.state_dict()
    merged_state = merged_model.state_dict()

    for name in base_state.keys():
        # Compute task vectors
        task_vectors = []
        for ft_model in finetuned_models:
            ft_state = ft_model.state_dict()
            task_vector = ft_state[name] - base_state[name]
            task_vectors.append(task_vector)

        # Sum task vectors
        task_vector_sum = sum(task_vectors)

        # Apply
        merged_state[name] = base_state[name] + scaling_coef * task_vector_sum

    merged_model.load_state_dict(merged_state)
    return merged_model


# ---------------------------------------------------------
# TIES-MERGING (Yadav et al., 2023)
# ---------------------------------------------------------
def ties_merge(
    base_model: nn.Module,
    finetuned_models: List[nn.Module],
    k: float = 0.5,  # Trim ratio (keep top k%)
    merge_func: str = "mean",  # "mean", "sum", "max"
) -> nn.Module:
    """
    TIES-Merging:
    1. Trim: Keep top-k% magnitude parameters
    2. Elect Sign: Resolve sign conflicts by majority vote
    3. Merge: Average/Merge remaining
    """
    base_state = base_model.state_dict()
    merged_state = copy.deepcopy(base_state)

    n_models = len(finetuned_models)
    ft_states = [m.state_dict() for m in finetuned_models]

    for name in base_state.keys():
        # Collect task vectors
        task_vectors = torch.stack([
            ft_states[i][name] - base_state[name]
            for i in range(n_models)
        ], dim=0)  # (n_models, *shape)

        # 1. TRIM: Keep top-k% by magnitude
        flat_tv = task_vectors.flatten(1)  # (n_models, param_count)
        k_count = int(flat_tv.size(1) * k)

        # Top-k indices per model
        _, topk_indices = flat_tv.abs().topk(k_count, dim=1)

        # Create mask
        mask = torch.zeros_like(flat_tv, dtype=torch.bool)
        for i in range(n_models):
            mask[i, topk_indices[i]] = True

        # Apply mask
        masked_tv = task_vectors * mask.view_as(task_vectors)

        # 2. ELECT SIGN: Majority vote on sign
        signs = masked_tv.sign()  # (n_models, *shape)
        sign_counts = signs.sum(dim=0)  # Sum of signs
        majority_sign = signs[0].sign()  # Default to first

        # Where there's disagreement, use majority
        mask_agree = sign_counts != 0
        final_sign = torch.where(mask_agree, signs.sign().sum(dim=0).sign(), signs[0].sign())

        # Apply elected sign (zero out disagreements)
        masked_tv = masked_tv * (masked_tv.sign() == final_sign).float()

        # 3. MERGE
        if merge_func == "mean":
            merged_tv = masked_tv.sum(dim=0) / (masked_tv != 0).sum(dim=0).clamp(min=1)
        elif merge_func == "sum":
            merged_tv = masked_tv.sum(dim=0)
        elif merge_func == "max":
            merged_tv = masked_tv.abs().max(dim=0)[0] * final_sign

        # Apply to base
        merged_state[name] = base_state[name] + merged_tv

    merged_model = copy.deepcopy(base_model)
    merged_model.load_state_dict(merged_state)
    return merged_model


# ---------------------------------------------------------
# DARE (Drop And REscale) - Yu et al., 2024
# ---------------------------------------------------------
def dare_merge(
    base_model: nn.Module,
    finetuned_models: List[nn.Module],
    drop_rate: float = 0.5,  # Drop probability
    scale: float = 1.0,       # Rescale factor
) -> nn.Module:
    """
    DARE: Drop And REscale
    1. Randomly drop parameters from task vectors
    2. Rescale remaining to preserve expected magnitude
    """
    base_state = base_model.state_dict()
    merged_state = copy.deepcopy(base_state)

    n_models = len(finetuned_models)
    ft_states = [m.state_dict() for m in finetuned_models]

    for name in base_state.keys():
        task_vectors = torch.stack([
            ft_states[i][name] - base_state[name]
            for i in range(n_models)
        ], dim=0)

        # Random dropout mask
        mask = (torch.rand_like(task_vectors) > drop_rate).float()

        # Apply dropout
        masked_tv = task_vectors * mask

        # Rescale to preserve expectation
        # E[mask] = 1 - drop_rate, so divide by (1 - drop_rate)
        rescaled_tv = masked_tv / (1 - drop_rate + 1e-8)

        # Average
        merged_tv = rescaled_tv.mean(dim=0) * scale

        merged_state[name] = base_state[name] + merged_tv

    merged_model = copy.deepcopy(base_model)
    merged_model.load_state_dict(merged_state)
    return merged_model


# ---------------------------------------------------------
# SLERP (Spherical Linear Interpolation)
# ---------------------------------------------------------
def slerp_merge(
    model_a: nn.Module,
    model_b: nn.Module,
    t: float = 0.5,  # Interpolation factor [0, 1]
) -> nn.Module:
    """
    SLERP: Spherical Linear Interpolation
    Mantem norma dos pesos, interpola na esfera
    """
    state_a = model_a.state_dict()
    state_b = model_b.state_dict()
    merged_state = copy.deepcopy(state_a)

    for name in state_a.keys():
        a = state_a[name].float().flatten()
        b = state_b[name].float().flatten()

        # Normalize
        a_norm = a / (a.norm() + 1e-8)
        b_norm = b / (b.norm() + 1e-8)

        # Cosine similarity
        cos_theta = (a_norm * b_norm).sum()
        cos_theta = torch.clamp(cos_theta, -1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos_theta)

        # SLERP
        sin_theta = torch.sin(theta)
        if sin_theta < 1e-7:
            # Nearly parallel, use linear interpolation
            merged = (1 - t) * a + t * b
        else:
            merged = (torch.sin((1 - t) * theta) * a + torch.sin(t * theta) * b) / sin_theta

        # Restore original norm (interpolate norms)
        norm_a = a.norm()
        norm_b = b.norm()
        merged_norm = (1 - t) * norm_a + t * norm_b
        merged = merged * (merged_norm / (merged.norm() + 1e-8))

        merged_state[name] = merged.view_as(state_a[name]).to(state_a[name].dtype)

    merged_model = copy.deepcopy(model_a)
    merged_model.load_state_dict(merged_state)
    return merged_model


# ---------------------------------------------------------
# REGMEAN (Regression Mean) - Jin et al., 2023
# ---------------------------------------------------------
def regmean_merge(
    base_model: nn.Module,
    finetuned_models: List[nn.Module],
    lambda_reg: float = 1.0,
) -> nn.Module:
    """
    RegMean: Regression Mean
    Trata merging como ridge regression problem
    """
    base_state = base_model.state_dict()
    merged_state = copy.deepcopy(base_state)

    n_models = len(finetuned_models)
    ft_states = [m.state_dict() for m in finetuned_models]

    for name in base_state.keys():
        # Task vectors
        task_vectors = torch.stack([
            ft_states[i][name] - base_state[name]
            for i in range(n_models)
        ], dim=0)  # (n_models, *shape)

        # Flatten for regression
        original_shape = task_vectors.shape[1:]
        flat_tv = task_vectors.flatten(1)  # (n_models, D)

        # Simplified: use mean (RegMean approximation)
        merged_tv = flat_tv.mean(dim=0)

        merged_state[name] = base_state[name] + merged_tv.view(original_shape)

    merged_model = copy.deepcopy(base_model)
    merged_model.load_state_dict(merged_state)
    return merged_model


# ---------------------------------------------------------
# MERGE KIT - Unified Interface
# ---------------------------------------------------------
class ModelMerger:
    def __init__(self, base_model: nn.Module):
        self.base_model = base_model

    def merge(
        self,
        finetuned_models: List[nn.Module],
        method: str = "ties",
        **kwargs
    ) -> nn.Module:
        methods = {
            "task_arithmetic": task_arithmetic_merge,
            "ties": ties_merge,
            "dare": dare_merge,
            "slerp": slerp_merge,
            "regmean": regmean_merge,
        }

        if method not in methods:
            raise ValueError(f"Unknown method: {method}")

        if method == "slerp":
            # SLERP only works with 2 models
            assert len(finetuned_models) == 2
            return methods[method](self.base_model, finetuned_models[0], finetuned_models[1], **kwargs)
        else:
            return methods[method](self.base_model, finetuned_models, **kwargs)
