#!/usr/bin/env python
"""
Script de rollback de deploy
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de rollback de deploy")
    print("Opcoes disponiveis:")
    print("  - Rollback Canary")
    print("  - Rollback Blue-Green")
    print("  - Rollback imediato")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
