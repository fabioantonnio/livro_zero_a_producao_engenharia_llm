"""
Dashboard de observabilidade para LLMs
"""

from typing import Dict, List, Any
from dataclasses import dataclass
from datetime import datetime


@dataclass
class DashboardMetrics:
    total_requests: int
    success_rate: float
    avg_latency_ms: float
    total_cost_usd: float
    total_tokens: int
    error_rate: float


class Dashboard:
    def __init__(self):
        self.metrics: List[DashboardMetrics] = []

    def add_metrics(self, metrics: DashboardMetrics):
        self.metrics.append(metrics)

    def get_latest(self) -> DashboardMetrics:
        if not self.metrics:
            return DashboardMetrics(0, 0.0, 0.0, 0.0, 0, 0.0)
        return self.metrics[-1]
