#!/usr/bin/env python
"""
Script de analise de custo
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de analise de custo")
    print("Opcoes disponiveis:")
    print("  - Calcular economia de quantizacao")
    print("  - Estimar custo mensal por instancia")
    print("  - Comparar Spot vs On-Demand")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
