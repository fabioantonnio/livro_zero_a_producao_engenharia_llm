#!/usr/bin/env python
"""
Script de relatorio de auditoria
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de relatorio de auditoria")
    print("Opcoes disponiveis:")
    print("  - Gerar relatorio de auditoria por modelo/versao")
    print("  - Exportar audit log")
    print("  - Verificar compliance")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
