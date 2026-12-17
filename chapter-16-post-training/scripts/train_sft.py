#!/usr/bin/env python
"""
Script para treino SFT (Supervised Fine-Tuning)
"""

import sys
import os
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alignment.sft import SFTTrainer, SFTDataset, apply_chat_template


def main():
    # Carregar config
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "sft.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("Configuração SFT carregada:")
    print(f"  Modelo: {config['sft']['model_name']}")
    print(f"  Learning Rate: {config['sft']['learning_rate']}")
    print(f"  Batch Size: {config['sft']['batch_size']}")
    print(f"  Max Seq Len: {config['sft']['max_seq_len']}")
    print("\nScript de treino SFT pronto para uso.")


if __name__ == "__main__":
    main()
