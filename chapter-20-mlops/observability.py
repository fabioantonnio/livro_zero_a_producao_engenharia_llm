"""
Observabilidade Unificada: OpenTelemetry, Prometheus, Grafana, LangSmith
"""

from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry.trace import Status, StatusCode
import time
from typing import List, Dict


# ---------------------------------------------------------
# SETUP OPENTELEMETRY
# ---------------------------------------------------------
def setup_telemetry(service_name: str,
                   jaeger_host: str = "localhost",
                   jaeger_port: int = 6831,
                   prometheus_port: int = 9464):
    """
    Configura OpenTelemetry: tracer (traces) e meter (metricas)
    """
    # Tracer Provider (para traces distribuidos)
    trace_provider = TracerProvider()
    jaeger_exporter = JaegerExporter(
        agent_host_name=jaeger_host,
        agent_port=jaeger_port,
    )
    trace_provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))
    trace.set_tracer_provider(trace_provider)

    # Meter Provider (para metricas)
    prometheus_reader = PrometheusMetricReader()
    meter_provider = MeterProvider(metric_readers=[prometheus_reader])
    metrics.set_meter_provider(meter_provider)

    # Auto-instrumentacao para OpenAI e Anthropic
    OpenAIInstrumentor().instrument()
    AnthropicInstrumentor().instrument()

    return trace.get_tracer(__name__), metrics.get_meter(__name__)


tracer, meter = setup_telemetry("llm-serving")


# ---------------------------------------------------------
# CUSTOM METRICS
# ---------------------------------------------------------
class LLMMeter:
    """
    Metricas customizadas para LLM serving
    """

    def __init__(self, meter):
        self.meter = meter

        # Counters (sempre aumentam)
        self.requests_total = meter.create_counter(
            "llm.requests.total",
            description="Total LLM requests",
            unit="1"
        )
        self.tokens_total = meter.create_counter(
            "llm.tokens.total",
            description="Total tokens processed",
            unit="1"
        )
        self.cost_total = meter.create_counter(
            "llm.cost.usd.total",
            description="Total cost in USD",
            unit="USD"
        )
        self.errors_total = meter.create_counter(
            "llm.errors.total",
            description="Total errors",
            unit="1"
        )

        # Histograms (distribuicao de valores, para percentis)
        self.latency = meter.create_histogram(
            "llm.latency.ms",
            description="LLM latency in milliseconds",
            unit="ms"
        )
        self.ttft = meter.create_histogram(
            "llm.ttft.ms",
            description="Time to First Token",
            unit="ms"
        )
        self.tpot = meter.create_histogram(
            "llm.tpot.ms",
            description="Time per Output Token",
            unit="ms"
        )
        self.tokens_per_request = meter.create_histogram(
            "llm.tokens.per_request",
            description="Tokens per request",
            unit="1"
        )

        # UpDownCounter (pode aumentar e diminuir)
        self.concurrent_requests = meter.create_up_down_counter(
            "llm.concurrent_requests",
            description="Current concurrent requests",
            unit="1"
        )

    def record_request(self, model: str, success: bool, latency_ms: float,
                       tokens_in: int, tokens_out: int, cost: float):
        """Registra uma requisicao completa"""
        attrs = {"model": model}
        self.requests_total.add(1, attrs)
        self.latency.record(latency_ms, attrs)
        self.tokens_total.add(tokens_in + tokens_out, {**attrs, "type": "total"})
        self.tokens_total.add(tokens_in, {**attrs, "type": "prompt"})
        self.tokens_total.add(tokens_out, {**attrs, "type": "completion"})
        self.cost_total.add(cost, attrs)
        self.tokens_per_request.record(tokens_in + tokens_out, attrs)

        if not success:
            self.errors_total.add(1, attrs)

    def record_ttft(self, model: str, ttft_ms: float):
        """Registra TTFT"""
        self.ttft.record(ttft_ms, {"model": model})

    def record_tpot(self, model: str, tpot_ms: float):
        """Registra TPOT"""
        self.tpot.record(tpot_ms, {"model": model})

    def record_concurrent(self, model: str, delta: int):
        """Registra mudanca de requisicoes concorrentes"""
        self.concurrent_requests.add(delta, {"model": model})


# ---------------------------------------------------------
# CUSTOM SPANS PARA LLM CALLS
# ---------------------------------------------------------
class LLMSpan:
    """
    Span customizado para chamadas de LLM
    """

    def __init__(self, tracer, operation_name: str):
        self.span = tracer.start_as_current_span(
            f"llm.{operation_name}",
            attributes={
                "llm.operation": operation_name,
                "llm.system": "openai",  # or anthropic, local
            }
        )
        self.start_time = time.time()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.span.set_status(Status(StatusCode.ERROR, str(exc_val)))
            self.span.record_exception(exc_val)
        self.span.end()

    def set_attributes(self, **attrs):
        for k, v in attrs.items():
            self.span.set_attribute(k, v)

    def add_event(self, name: str, attributes: Dict = None):
        self.span.add_event(name, attributes=attributes)


# ---------------------------------------------------------
# CUSTO DE CHAMADA LLM
# ---------------------------------------------------------
from openai import OpenAI

client = OpenAI()


def calculate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """
    Calcula custo aproximado em USD baseado em precos por 1M tokens.
    """
    pricing = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }
    if model not in pricing:
        return 0.0
    p = pricing[model]
    return (tokens_in * p["input"] + tokens_out * p["output"]) / 1_000_000


def llm_call_with_tracing(model: str, messages: List[Dict], **kwargs):
    """
    Chama LLM com rastreamento completo (span + metricas + custo)
    """
    with LLMSpan(tracer, "chat_completion") as span:
        span.set_attributes({
            "llm.model": model,
            "llm.temperature": kwargs.get("temperature", 0),
            "llm.max_tokens": kwargs.get("max_tokens", 0),
            "llm.messages.count": len(messages),
        })

        start = time.time()
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, **kwargs
            )

            span.set_attributes({
                "llm.tokens.prompt": response.usage.prompt_tokens,
                "llm.tokens.completion": response.usage.completion_tokens,
                "llm.tokens.total": response.usage.total_tokens,
                "llm.finish_reason": response.choices[0].finish_reason,
                "llm.latency_ms": (time.time() - start) * 1000,
            })

            # Cost tracking
            cost = calculate_cost(model, response.usage.prompt_tokens, response.usage.completion_tokens)
            span.set_attribute("llm.cost_usd", cost)

            # Record metrics
            meter.record_request(
                model=model, success=True,
                latency_ms=(time.time() - start) * 1000,
                tokens_in=response.usage.prompt_tokens,
                tokens_out=response.usage.completion_tokens,
                cost=cost
            )

            return response
        except Exception as e:
            span.set_status(Status(StatusCode.ERROR, str(e)))
            span.record_exception(e)
            meter.record_request(
                model=model, success=False,
                latency_ms=(time.time() - start) * 1000,
                tokens_in=0, tokens_out=0, cost=0
            )
            raise


# ---------------------------------------------------------
# LANGFUSE / LANGSMITH INTEGRATION
# ---------------------------------------------------------
class LangfuseTracker:
    """
    Rastreamento de chamadas LLM no Langfuse
    """

    def __init__(self, public_key: str, secret_key: str,
                 host: str = "https://cloud.langfuse.com"):
        from langfuse import Langfuse
        self.langfuse = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )

    def trace_llm_call(self, name: str, input: str, output: str,
                       model: str, usage: Dict, cost: float,
                       metadata: Dict = None):
        """Traces LLM call to Langfuse"""
        trace = self.langfuse.trace(
            name=name,
            input=input,
            output=output,
            metadata={
                "model": model,
                "usage": usage,
                "cost": cost,
                **(metadata or {}),
            }
        )

        # Create generation span
        generation = trace.generation(
            name="llm-generation",
            model=model,
            input=input,
            output=output,
            usage=usage,
            cost=cost,
            metadata=metadata,
        )

        generation.end()
        trace.end()

    def trace_chain(self, name: str, steps: List[Dict]):
        """Trace multi-step chain (RAG, Agent, etc.)"""
        trace = self.langfuse.trace(name=name)

        for i, step in enumerate(steps):
            span = trace.span(
                name=f"step-{i}:{step['name']}",
                input=step.get("input"),
                output=step.get("output"),
                metadata=step.get("metadata"),
            )
            span.end()

        trace.end()


# ---------------------------------------------------------
# GRAFANA DASHBOARD (JSON)
# ---------------------------------------------------------
grafana_dashboard = {
    "dashboard": {
        "title": "LLM Serving Observability",
        "tags": ["llm", "serving", "vllm"],
        "timezone": "utc",
        "panels": [
            {
                "title": "Throughput (tokens/sec)",
                "type": "graph",
                "targets": [
                    {"expr": "rate(llm_tokens_total[5m])", "legendFormat": "{{model}}"}
                ]
            },
            {
                "title": "Latency P50/P95/P99",
                "type": "graph",
                "targets": [
                    {"expr": "histogram_quantile(0.50, rate(llm_latency_ms_bucket[5m]))", "legendFormat": "P50"},
                    {"expr": "histogram_quantile(0.95, rate(llm_latency_ms_bucket[5m]))", "legendFormat": "P95"},
                    {"expr": "histogram_quantile(0.99, rate(llm_latency_ms_bucket[5m]))", "legendFormat": "P99"},
                ]
            },
            {
                "title": "TTFT (Time to First Token)",
                "type": "graph",
                "targets": [
                    {"expr": "histogram_quantile(0.50, rate(llm_ttft_ms_bucket[5m]))", "legendFormat": "P50"},
                    {"expr": "histogram_quantile(0.95, rate(llm_ttft_ms_bucket[5m]))", "legendFormat": "P95"},
                ]
            },
            {
                "title": "TPOT (Time per Output Token)",
                "type": "graph",
                "targets": [
                    {"expr": "histogram_quantile(0.50, rate(llm_tpot_ms_bucket[5m]))", "legendFormat": "P50"},
                    {"expr": "histogram_quantile(0.95, rate(llm_tpot_ms_bucket[5m]))", "legendFormat": "P95"},
                ]
            },
            {
                "title": "Error Rate",
                "type": "graph",
                "targets": [
                    {"expr": "rate(llm_errors_total[5m]) / rate(llm_requests_total[5m])", "legendFormat": "Error Rate"}
                ]
            },
            {
                "title": "Cost per Hour (USD)",
                "type": "graph",
                "targets": [
                    {"expr": "rate(llm_cost_usd_total[1h])", "legendFormat": "{{model}}"}
                ]
            },
            {
                "title": "Concurrent Requests",
                "type": "graph",
                "targets": [
                    {"expr": "llm_concurrent_requests", "legendFormat": "{{model}}"}
                ]
            },
            {
                "title": "GPU Utilization",
                "type": "graph",
                "targets": [
                    {"expr": "avg(DCGM_FI_DEV_GPU_UTIL{namespace=\"llm-serving\"})", "legendFormat": "GPU Util %"}
                ]
            },
            {
                "title": "GPU Memory",
                "type": "graph",
                "targets": [
                    {"expr": "avg(DCGM_FI_DEV_FB_USED{namespace=\"llm-serving\"} / DCGM_FI_DEV_FB_TOTAL)", "legendFormat": "Memory Util %"}
                ]
            },
        ]
    }
}
