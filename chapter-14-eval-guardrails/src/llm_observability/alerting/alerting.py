"""
Alerting, SLOs, Anomaly Detection para LLMs em produção
"""

from dataclasses import dataclass
from typing import Dict, List, Callable, Optional
from enum import Enum
import time
from collections import deque
import math


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    name: str
    severity: AlertSeverity
    message: str
    value: float
    threshold: float
    timestamp: float
    labels: Dict = field(default_factory=dict)


@dataclass
class SLO:
    name: str
    description: str
    sli: str
    target: float
    window: str
    alert_on_burn_rate: float = 2.0


class SLOMonitor:
    def __init__(self):
        self.slos: Dict[str, SLO] = {}
        self.metrics_buffer: Dict[str, deque] = {}

    def add_slo(self, slo: SLO):
        self.slos[slo.name] = slo
        self.metrics_buffer[slo.name] = deque(maxlen=10000)

    def record(self, slo_name: str, value: float, timestamp: float = None):
        if slo_name not in self.metrics_buffer:
            return
        ts = timestamp or time.time()
        self.metrics_buffer[slo_name].append((ts, value))

    def check_slos(self) -> List[Alert]:
        alerts = []
        for name, slo in self.slos.items():
            alert = self._check_slo(slo)
            if alert:
                alerts.append(alert)
        return alerts

    def _check_slo(self, slo: SLO) -> Optional[Alert]:
        buffer = self.metrics_buffer.get(slo.name, [])
        if not buffer:
            return None

        window_seconds = self._parse_window(slo.window)
        cutoff = time.time() - window_seconds
        recent = [v for ts, v in buffer if ts > cutoff]

        if not recent:
            return None

        if slo.sli == "availability":
            sli_value = sum(1 for v in recent if v > 0) / len(recent)
        elif slo.sli == "latency_p95":
            sorted_vals = sorted(recent)
            sli_value = sorted_vals[int(len(recent) * 0.95)]
        elif slo.sli == "error_rate":
            sli_value = sum(1 for v in recent if v < 0) / len(recent)
        elif slo.sli == "cost_per_request":
            sli_value = sum(recent) / len(recent)
        else:
            sli_value = sum(recent) / len(recent)

        budget = slo.target * len(recent)
        consumed = sum(1 for v in recent if v < 0)
        burn_rate = consumed / budget if budget > 0 else 0

        if burn_rate > slo.alert_on_burn_rate:
            return Alert(
                name=f"{slo.name}_burn_rate",
                severity=AlertSeverity.CRITICAL,
                message=f"SLO {slo.name} burning budget at {burn_rate:.1f}x rate",
                value=burn_rate,
                threshold=slo.alert_on_burn_rate,
                timestamp=time.time(),
            )

        if sli_value < slo.target:
            return Alert(
                name=f"{slo.name}_violation",
                severity=AlertSeverity.WARNING,
                message=f"SLO {slo.name} violated: {sli_value:.3f} < {slo.target}",
                value=sli_value,
                threshold=slo.target,
                timestamp=time.time(),
            )

        return None

    def _parse_window(self, window: str) -> int:
        units = {"h": 3600, "d": 86400, "w": 604800}
        return int(window[:-1]) * units[window[-1]]


class AnomalyDetector:
    def __init__(self, window_size: int = 100, sensitivity: float = 3.0):
        self.window_size = window_size
        self.sensitivity = sensitivity
        self.history: Dict[str, deque] = {}

    def add(self, metric_name: str, value: float):
        if metric_name not in self.history:
            self.history[metric_name] = deque(maxlen=self.window_size)
        self.history[metric_name].append(value)

    def check(self, metric_name: str) -> Optional[Dict]:
        history = self.history.get(metric_name)
        if not history or len(history) < 10:
            return None

        values = list(history)
        mean = sum(values) / len(values)
        var = sum((x - mean) ** 2 for x in values) / len(values)
        std = math.sqrt(var)

        if std == 0:
            return None

        latest = values[-1]
        z_score = abs(latest - mean) / std

        if z_score > self.sensitivity:
            return {
                "metric": metric_name,
                "value": latest,
                "mean": mean,
                "std": std,
                "z_score": z_score,
                "threshold": self.sensitivity,
                "anomaly": True,
            }

        return None
