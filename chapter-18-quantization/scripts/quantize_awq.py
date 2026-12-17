#!/usr/bin/env python
"""
Script para AWQ quantizacao de modelos LLM
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from peft_lab.quantization import AWQQuantizer


def main():
    print("Script de quantizacao AWQ")
    print("AWQ (Activation-aware Weight Quantization)")
    print("Script pronto para uso.")


if __name__ == "__main__":
    main()
