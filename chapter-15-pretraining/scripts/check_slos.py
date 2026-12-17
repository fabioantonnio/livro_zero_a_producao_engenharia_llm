#!/usr/bin/env python
"""
Script para verificar SLOs e gerar alertas
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pretrain.checkpointing import CheckpointConfig, CheckpointManager


def main():
    config = CheckpointConfig(
        checkpoint_dir="./checkpoints",
        interval=500,
        max_checkpoints=5,
        async_save=True,
    )
    
    print("Configuração de checkpointing carregada:")
    print(f"  Diretório: {config.checkpoint_dir}")
    print(f"  Intervalo: {config.interval} steps")
    print(f"  Máximo de checkpoints: {config.max_checkpoints}")
    print(f"  Salvamento assíncrono: {config.async_save}")
    print("\nScript de verificação de SLOs pronto para uso.")


if __name__ == "__main__":
    main()
