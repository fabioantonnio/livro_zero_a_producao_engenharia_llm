#!/usr/bin/env python
"""
Script para avaliacao de modelos quantizados
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab.quantization import load_gguf_model, generate_gguf


def main():
    print("Script de avaliacao de modelos quantizados")
    print("Script pronto para uso.")


if __name__ == "__main__":
    main()
