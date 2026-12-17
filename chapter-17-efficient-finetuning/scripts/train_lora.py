#!/usr/bin/env python
"""
Script para treino LoRA
"""

import sys
import os
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab import LoRALinear, apply_lora_to_model, print_trainable_parameters


def main():
    # Carregar config
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "lora.yaml")
    with open(config_path) as f:
        import yaml
        config = yaml.safe_load(f)

    print("Configuracao LoRA carregada:")
    print(f"  Modelo: {config['lora']['model_name']}")
    print(f"  Rank: {config['lora']['rank']}")
    print(f"  Alpha: {config['lora']['alpha']}")
    print(f"  Dropout: {config['lora']['dropout']}")
    print(f"  Target modules: {config['lora']['target_modules']}")
    print("\nScript de treino LoRA pronto para uso.")


if __name__ == "__main__":
    main()
