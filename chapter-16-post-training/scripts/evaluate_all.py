#!/usr/bin/env python
"""
Script para avaliação de alinhamento
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alignment.evaluation import AlignmentEvaluator, ALIGNMENT_BENCHMARKS


def main():
    print("Benchmarks de alinhamento disponíveis:")
    for name, info in ALIGNMENT_BENCHMARKS.items():
        print(f"  {name}: {info['description']}")
        print(f"    Métrica: {info['metric']}")
    print("\nScript de avaliação pronto para uso.")


if __name__ == "__main__":
    main()
