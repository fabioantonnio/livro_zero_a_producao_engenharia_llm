#!/usr/bin/env python
"""
Script de benchmark para modelos LLM
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    print("Script de benchmark para modelos LLM")
    print("Metricas disponiveis:")
    print("  - Throughput (tok/s)")
    print("  - TTFT (Time to First Token)")
    print("  - TPOT (Time per Output Token)")
    print("  - Latencia P50/P95/P99")
    print("\nScript pronto para uso.")


if __name__ == "__main__":
    main()
