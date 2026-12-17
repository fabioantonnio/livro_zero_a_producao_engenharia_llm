"""
FSDP Pre-training com PyTorch Nativo
"""

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    transformer_auto_wrap_policy,
    size_based_auto_wrap_policy,
)
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
    apply_activation_checkpointing,
)


def setup_fsdp(model: torch.nn.Module, config: dict) -> FSDP:
    """
    Configura FSDP para treinamento distribuído
    """
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    
    cpu_offload = CPUOffload(offload_params=True) if config.get('cpu_offload') else None
    
    strategy_map = {
        'full': ShardingStrategy.FULL_SHARD,
        'shard_grad_op': ShardingStrategy.SHARD_GRAD_OP,
        'no_shard': ShardingStrategy.NO_SHARD,
        'hybrid': ShardingStrategy.HYBRID_SHARD,
    }
    strategy = strategy_map.get(
        config.get('sharding_strategy', 'full'),
        ShardingStrategy.FULL_SHARD,
    )
    
    auto_wrap_policy = transformer_auto_wrap_policy(
        transformer_layer_cls={
            torch.nn.TransformerEncoderLayer,
            torch.nn.TransformerDecoderLayer,
        },
    )
    
    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=strategy,
        cpu_offload=cpu_offload,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        limit_all_gathers=True,
        use_orig_params=False,
        sync_module_states=True,
        param_init_fn=lambda m: m.to_empty(
            device=torch.cuda.current_device(), recurse=False
        ) if hasattr(m, 'weight') and m.weight.is_meta else None,
    )
    
    if config.get('activation_checkpointing'):
        apply_activation_checkpointing(
            fsdp_model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(
                m, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ),
            check_fn=lambda m: isinstance(m, torch.nn.TransformerEncoderLayer),
        )
    
    return fsdp_model


def train_fsdp(
    model: FSDP,
    train_loader,
    optimizer,
    scheduler,
    config: dict,
    rank: int,
    world_size: int,
):
    """
    Loop de treinamento com FSDP
    """
    model.train()
    use_bf16 = config.get('use_bf16', True)
    scaler = torch.cuda.amp.GradScaler() if not use_bf16 else None
    
    for epoch in range(config['epochs']):
        train_loader.sampler.set_epoch(epoch)
        
        for step, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].cuda()
            labels = batch['labels'].cuda()
            
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            with torch.cuda.amp.autocast(dtype=dtype):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss
            
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if config.get('grad_clip'):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config['grad_clip']
                )
            
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            if scheduler:
                scheduler.step()
            
            if rank == 0 and step % config['log_interval'] == 0:
                lr = optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch} Step {step} | "
                    f"Loss: {loss.item():.4f} | LR: {lr:.2e}"
                )
            
            if step % config['checkpoint_interval'] == 0:
                save_fsdp_checkpoint(
                    model, optimizer, scheduler, epoch, step, config
                )
