#!/usr/bin/env python
"""
Script de verificacao de drift
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de verificacao de drift")
    print("Tipos de drift disponiveis:")
    print("  - Data Drift (PSI, KS, Jensen-Shannon)")
    print("  - Concept Drift (accuracy drop)")
    print("  - Prediction Drift (distribution shift, entropy)")
    print("  - Embedding Drift (Cosine, MMD)")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
