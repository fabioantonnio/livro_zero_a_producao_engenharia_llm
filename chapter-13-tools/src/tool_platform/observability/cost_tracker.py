"""
Cost Tracking: calculo de custos de LLM por modelo
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class CostTracker:
    model_pricing: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
        "claude-3-opus": {"input": 15.00, "output": 75.00},
        "claude-3-sonnet": {"input": 3.00, "output": 15.00},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
    })

    def calculate(self, model: str, tokens_in: int, tokens_out: int) -> float:
        if model not in self.model_pricing:
            return 0.0
        pricing = self.model_pricing[model]
        return (tokens_in * pricing["input"] + tokens_out * pricing["output"]) / 1_000_000

    def track(self, model: str, tokens_in: int, tokens_out: int) -> float:
        cost = self.calculate(model, tokens_in, tokens_out)
        from .tracing import _collector
        _collector.add_cost(tokens_in, tokens_out, cost)
        return cost
