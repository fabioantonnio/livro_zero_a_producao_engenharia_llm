#!/usr/bin/env python
"""
Script de load test para servidores LLM
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de load test para servidores LLM")
    print("Opções disponíveis:")
    print("  - vLLM load test")
    print("  - TGI load test")
    print("  - TensorRT-LLM load test")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
