#!/usr/bin/env python
"""
Script para GGUF quantizacao
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab.quantization import convert_to_gguf, load_gguf_model, generate_gguf


def main():
    print("Script de quantizacao GGUF")
    print("GGUF quantizacao para llama.cpp")
    print("Script pronto para uso.")


if __name__ == "__main__":
    main()
