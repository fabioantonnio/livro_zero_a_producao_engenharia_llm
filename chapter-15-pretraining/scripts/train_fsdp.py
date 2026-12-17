#!/usr/bin/env python
"""
Script para treino com FSDP
"""

import sys
import os
import torch
import torch.distributed as dist
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pretrain import (
    create_optimizer,
    get_cosine_warmup_scheduler,
    clip_gradients,
    setup_fsdp,
    train_fsdp,
    run_data_pipeline,
    TrainingMonitor,
)


def main():
    # Carregar config
    with open(os.path.join(os.path.dirname(__file__), "..", "configs", "model_100m.yaml")) as f:
        import yaml
        config = yaml.safe_load(f)
    
    # Inicializar distributed
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    torch.cuda.set_device(rank)
    
    # Carregar dados (simplificado - em produção usar datasets reais)
    from pretrain.data import SimpleBPETokenizer, PretrainingDataLoader
    import json
    
    # Criar dados dummy para exemplo
    dummy_texts = ["Este é um exemplo de texto para treinamento."] * 1000
    
    tokenizer = SimpleBPETokenizer(vocab_size=5000)
    tokenizer.train(dummy_texts)
    
    all_token_ids = []
    for text in dummy_texts:
        token_ids = tokenizer.encode(text)
        all_token_ids.extend(token_ids)
        all_token_ids.append(tokenizer.vocab.get('<|endoftext|>', 0))
    
    dataloader = PretrainingDataLoader(
        token_ids=all_token_ids,
        seq_len=config['training']['max_seq_len'] if 'max_seq_len' in config['training'] else 512,
        batch_size=config['training']['micro_batch_size'],
    )
    
    # Criar modelo (simplificado)
    from pretrain.model import mup_init_linear, mup_init_embedding, mup_init_layernorm
    import torch.nn as nn
    
    class SimpleTransformer(nn.Module):
        def __init__(self, vocab_size, d_model, n_layers, n_heads):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(d_model, n_heads, batch_first=True)
                for _ in range(n_layers)
            ])
            self.lm_head = nn.Linear(d_model, vocab_size)
        
        def forward(self, input_ids, labels=None):
            x = self.embedding(input_ids)
            for layer in self.layers:
                x = layer(x)
            logits = self.lm_head(x)
            loss = None
            if labels is not None:
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), labels.view(-1)
                )
            return type('Output', (), {'loss': loss, 'logits': logits})()
    
    model = SimpleTransformer(
        vocab_size=5000,
        d_model=config['model']['d_model'],
        n_layers=config['model']['n_layers'],
        n_heads=config['model']['n_heads'],
    ).cuda()
    
    # Aplicar μP init
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if module.out_features == 5000:  # output layer
                mup_init_linear(module, module.in_features, module.out_features, is_output=True)
            else:
                mup_init_linear(module, module.in_features, module.out_features)
    
    # Wrap com FSDP
    fsdp_model = setup_fsdp(model, config['distributed'])
    
    # Criar otimizador e scheduler
    optimizer = create_optimizer(
        fsdp_model,
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    
    scheduler = get_cosine_warmup_scheduler(
        optimizer,
        warmup_steps=config['training']['warmup_steps'],
        total_steps=config['training']['total_steps'],
        min_lr_ratio=config['training']['min_lr_ratio'],
    )
    
    # Criar monitor
    monitor = TrainingMonitor(
        fsdp_model, optimizer, config['monitoring'], rank, world_size
    )
    
    # Treinar
    train_fsdp(
        fsdp_model,
        dataloader,
        optimizer,
        scheduler,
        config['training'],
        rank,
        world_size,
    )
    
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
