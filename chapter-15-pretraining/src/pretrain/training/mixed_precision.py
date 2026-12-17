"""
Mixed Precision Training: BF16 (Recomendado) vs FP16 (Legacy)
"""

import torch
import torch.nn as nn


def setup_bf16_training(model: nn.Module, optimizer: torch.optim.Optimizer):
    """
    Configura BF16 training (sem gradient scaler necessário)
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    torch.set_default_dtype(torch.bfloat16)
    
    model = model.to(dtype=torch.bfloat16)
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.LayerNorm, nn.Embedding)):
            module.float()
    
    return model


def setup_fp16_training(model: nn.Module, optimizer: torch.optim.Optimizer):
    """FP16 com Gradient Scaler (para GPUs pre-Ampere)"""
    scaler = torch.cuda.amp.GradScaler()
    
    model = model.half()
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.LayerNorm, nn.Embedding)):
            module.float()
    
    return model, scaler


def fp16_train_step(model, batch, optimizer, scaler, grad_clip=1.0):
    optimizer.zero_grad(set_to_none=True)
    
    with torch.cuda.amp.autocast(dtype=torch.float16):
        outputs = model(**batch)
        loss = outputs.loss
    
    scaler.scale(loss).backward()
    
    scaler.unscale_(optimizer)
    
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    
    scaler.step(optimizer)
    scaler.update()
    
    return loss.item()


def setup_fp8_training(model: nn.Module):
    """FP8 com NVIDIA Transformer Engine (H100 only)"""
    try:
        import transformer_engine.pytorch as te
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                parent = get_parent_module(model, name)
                setattr(
                    parent,
                    name.split('.')[-1],
                    te.Linear(
                        module.in_features,
                        module.out_features,
                        bias=module.bias is not None,
                        params_dtype=torch.float8_e4m3fn,
                    ),
                )
        
        te.fp8_autocast(enabled=True)
        
        return model
    except ImportError:
        print("Transformer Engine not available. Install: pip install transformer-engine")
        return model


def get_parent_module(model: nn.Module, name: str):
    """Helper para acessar módulo pai"""
    parts = name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent


def gradient_accumulation_step(
    model,
    batch,
    optimizer,
    accum_steps: int,
    scaler=None,
    use_bf16: bool = True,
    step: int = 0,
):
    """Accumula gradientes por N steps antes do optimizer.step()"""
    
    if use_bf16:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = model(**batch)
            loss = outputs.loss / accum_steps
        loss.backward()
    else:
        with torch.cuda.amp.autocast(dtype=torch.float16):
            loss = model(**batch).loss / accum_steps
        scaler.scale(loss).backward()
    
    if (step + 1) % accum_steps == 0:
        if not use_bf16:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        optimizer.zero_grad(set_to_none=True)
    
    return loss.item() * accum_steps
