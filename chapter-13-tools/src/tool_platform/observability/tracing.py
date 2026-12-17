"""
Observabilidade para Tools: Logging, Tracing, Metricas, Custos
"""

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from functools import wraps
import threading
import hashlib
import json


@dataclass
class ToolTrace:
    trace_id: str
    tool_name: str
    version: str
    start_time: float
    end_time: float = 0
    duration_ms: float = 0
    success: bool = False
    error: str = ""
    input_hash: str = ""
    output_hash: str = ""
    metadata: Dict = field(default_factory=dict)
    llm_tokens_in: int = 0
    llm_tokens_out: int = 0
    llm_cost_usd: float = 0.0
    compute_ms: float = 0


class ObservabilityCollector:
    def __init__(self):
        self.traces: List[ToolTrace] = []
        self._lock = threading.Lock()
        self._current_trace: Optional[ToolTrace] = None

    @contextmanager
    def trace(self, tool_name: str, version: str,
              input_data: Dict = None, metadata: Dict = None):
        trace_id = str(uuid.uuid4())[:8]
        start = time.time()

        trace = ToolTrace(
            trace_id=trace_id,
            tool_name=tool_name,
            version=version,
            start_time=start,
            metadata=metadata or {},
        )

        if input_data:
            trace.input_hash = self._hash(input_data)

        self._current_trace = trace

        try:
            yield trace
            trace.success = True
        except Exception as e:
            trace.success = False
            trace.error = str(e)
            raise
        finally:
            trace.end_time = time.time()
            trace.duration_ms = (trace.end_time - trace.start_time) * 1000

            with self._lock:
                self.traces.append(trace)

            self._current_trace = None

    def add_cost(self, tokens_in: int, tokens_out: int, cost_usd: float):
        if self._current_trace:
            self._current_trace.llm_tokens_in += tokens_in
            self._current_trace.llm_tokens_out += tokens_out
            self._current_trace.llm_cost_usd += cost_usd

    def add_compute_time(self, ms: float):
        if self._current_trace:
            self._current_trace.compute_ms += ms

    def _hash(self, data: Dict) -> str:
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    def get_stats(self, tool_name: str = None, window_minutes: int = 60) -> Dict:
        cutoff = time.time() - (window_minutes * 60)
        traces = [t for t in self.traces if t.end_time > cutoff]

        if tool_name:
            traces = [t for t in traces if t.tool_name == tool_name]

        if not traces:
            return {}

        total = len(traces)
        successful = sum(1 for t in traces if t.success)
        avg_duration = sum(t.duration_ms for t in traces) / total
        total_cost = sum(t.llm_cost_usd for t in traces)

        return {
            "total_calls": total,
            "success_rate": successful / total,
            "avg_duration_ms": avg_duration,
            "total_cost_usd": total_cost,
            "total_tokens_in": sum(t.llm_tokens_in for t in traces),
            "total_tokens_out": sum(t.llm_tokens_out for t in traces),
            "p50_ms": sorted([t.duration_ms for t in traces])[total // 2],
            "p95_ms": sorted([t.duration_ms for t in traces])[int(total * 0.95)],
            "p99_ms": sorted([t.duration_ms for t in traces])[int(total * 0.99)],
        }


_collector = ObservabilityCollector()


def get_collector() -> ObservabilityCollector:
    return _collector


def traced(tool_name: str = None, version: str = "1.0.0"):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            name = tool_name or func.__name__
            with _collector.trace(name, version, kwargs) as trace:
                try:
                    result = func(*args, **kwargs)
                    trace.output_hash = _collector._hash({"result": str(result)[:1000]})
                    return result
                except Exception as e:
                    trace.error = str(e)
                    raise
        return wrapper
    return decorator
