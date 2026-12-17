#!/usr/bin/env python
"""
Script para merge de modelos
"""

import sys
import os
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab import ModelMerger


def main():
    # Carregar config
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "merge.yaml")
    with open(config_path) as f:
        import yaml
        config = yaml.safe_load(f)

    print("Configuracao de merge carregada:")
    print(f"  Metodo: {config['merging']['method']}")
    print(f"  Modelos: {len(config['merging']['models'])}")
    print("\nScript de merge pronto para uso.")


if __name__ == "__main__":
    main()
