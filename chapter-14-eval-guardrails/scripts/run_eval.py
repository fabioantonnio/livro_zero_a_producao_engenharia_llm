#!/usr/bin/env python
"""
Script para executar avaliações e benchmarks
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_observability.evaluation import BenchmarkRunner, MMLUBenchmark, GSM8KBenchmark


def mock_llm(prompt: str) -> str:
    return "mock response"


def main():
    runner = BenchmarkRunner(mock_llm)
    runner.register("mmlu", MMLUBenchmark())
    runner.register("gsm8k", GSM8KBenchmark())
    results = runner.run_all()
    print("Resultados dos benchmarks:")
    for name, result in results.items():
        print(f"  {name}: {result}")


if __name__ == "__main__":
    main()
