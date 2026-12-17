#!/usr/bin/env python
"""
Script de promovicao de modelo no Model Registry
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de promovicao de modelo")
    print("Opcoes disponiveis:")
    print("  - Promover de development para staging")
    print("  - Promover de staging para production")
    print("  - Fazer rollback")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
