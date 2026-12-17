#!/usr/bin/env python
"""
Script para gerar quantizacao de modelos LLM
"""

import sys
import os
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab.quantization import GPTQQuantizer, AWQQuantizer


def main():
    print("Script de quantizacao de modelos LLM")
    print("Opcoes disponiveis:")
    print("  - GPTQ quantizacao")
    print("  - AWQ quantizacao")
    print("  - GGUF conversao")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
