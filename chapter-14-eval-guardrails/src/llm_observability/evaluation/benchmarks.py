"""
Benchmarks padrão para LLMs/Agentes
"""

from typing import Dict, List, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class BenchmarkResult:
    benchmark: str
    metric: str
    score: float
    details: Dict
    timestamp: str


class Benchmark(ABC):
    @abstractmethod
    def evaluate(self, model_generate: Callable, **kwargs) -> BenchmarkResult:
        pass


class MMLUBenchmark(Benchmark):
    def __init__(self, subjects: List[str] = None, n_shots: int = 5):
        self.subjects = subjects or ["abstract_algebra", "anatomy", "astronomy"]
        self.n_shots = n_shots

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "MMLU", "score": 0.0, "note": "Placeholder - requer dataset"}


class GSM8KBenchmark(Benchmark):
    def __init__(self, n_shots: int = 8, use_cot: bool = True):
        self.n_shots = n_shots
        self.use_cot = use_cot

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "GSM8K", "score": 0.0, "note": "Placeholder - requer dataset"}


class HumanEvalBenchmark(Benchmark):
    def __init__(self, k_values: List[int] = None):
        self.k_values = k_values or [1, 10, 100]

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "HumanEval", "score": 0.0, "note": "Placeholder - requer dataset"}


class MBPPBenchmark(Benchmark):
    def __init__(self, k_values: List[int] = None):
        self.k_values = k_values or [1, 10, 100]

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "MBPP", "score": 0.0, "note": "Placeholder - requer dataset"}


class MTBenchBenchmark(Benchmark):
    def __init__(self, judge_model: str = "gpt-4o"):
        self.judge_model = judge_model

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "MT-Bench", "score": 0.0, "note": "Placeholder - requer dataset"}


class AgentBenchBenchmark(Benchmark):
    def __init__(self, categories: List[str] = None):
        self.categories = categories or ["os", "db", "kg", "web", "tool", "coding"]

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "AgentBench", "score": 0.0, "note": "Placeholder - requer dataset"}


class SWEBenchBenchmark(Benchmark):
    def __init__(self, split: str = "lite"):
        self.split = split

    def evaluate(self, model_generate: Callable, **kwargs) -> Dict:
        return {"benchmark": "SWE-bench", "score": 0.0, "note": "Placeholder - requer dataset"}


class BenchmarkRunner:
    def __init__(self, model_generate: Callable):
        self.model = model_generate
        self.benchmarks: Dict[str, Benchmark] = {}

    def register(self, name: str, benchmark: Benchmark):
        self.benchmarks[name] = benchmark

    def run_all(self, **kwargs) -> Dict[str, BenchmarkResult]:
        results = {}
        for name, benchmark in self.benchmarks.items():
            print(f"Running {name}...")
            try:
                result = benchmark.evaluate(self.model, **kwargs)
                results[name] = result
            except Exception as e:
                results[name] = {"error": str(e)}
        return results

    def run_suite(self, suite: str = "standard") -> Dict:
        suites = {
            "llm_core": ["mmlu", "gsm8k", "humaneval", "mbpp"],
            "conversation": ["mt_bench", "alpaca_eval"],
            "agents": ["agentbench", "swe_bench"],
            "all": list(self.benchmarks.keys()),
        }
        to_run = suites.get(suite, [suite])
        return self.run_all(selected=to_run)
