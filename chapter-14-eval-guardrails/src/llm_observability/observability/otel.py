"""
OpenTelemetry para LLMs: Traces, Metrics, Logs
"""

from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
import time
from typing import Dict, List


def setup_telemetry(service_name: str, jaeger_host: str = "localhost", jaeger_port: int = 6831):
    trace_provider = TracerProvider()
    jaeger_exporter = JaegerExporter(
        agent_host_name="localhost",
        agent_port=6831,
    )
    trace_provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))
    trace_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(trace_provider)

    prometheus_reader = PrometheusMetricReader()
    meter_provider = MeterProvider(metric_readers=[prometheus_reader])
    metrics.set_meter_provider(meter_provider)

    return trace.get_tracer(__name__), metrics.get_meter(__name__)


tracer, meter = setup_telemetry("llm-app")


class LLMSpan:
    def __init__(self, tracer, operation_name: str):
        self.span = tracer.start_as_current_span(
            f"llm.{operation_name}",
            attributes={
                "llm.operation": operation_name,
                "llm.system": "openai",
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


def llm_call_with_tracing(model: str, messages: List[Dict], **kwargs):
    with LLMSpan(tracer, "chat_completion") as span:
        span.set_attributes({
            "llm.model": model,
            "llm.temperature": kwargs.get("temperature", 0),
            "llm.max_tokens": kwargs.get("max_tokens", 0),
            "llm.messages.count": len(messages),
        })

        start = time.time()
        try:
            response = {"usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}

            span.set_attributes({
                "llm.tokens.prompt": response["usage"]["prompt_tokens"],
                "llm.tokens.completion": response["usage"]["completion_tokens"],
                "llm.tokens.total": response["usage"]["total_tokens"],
                "llm.latency_ms": (time.time() - start) * 1000,
            })

            cost = calculate_cost(model, response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"])
            span.set_attribute("llm.cost_usd", cost)

            return response
        except Exception as e:
            span.set_status(Status(StatusCode.ERROR, str(e)))
            span.record_exception(e)
            raise


class LLMMeter:
    def __init__(self, meter):
        self.meter = meter
        self.requests_total = meter.create_counter(
            "llm.requests.total", description="Total LLM requests"
        )
        self.tokens_total = meter.create_counter(
            "llm.tokens.total", description="Total tokens used"
        )
        self.cost_total = meter.create_counter(
            "llm.cost.usd.total", description="Total cost in USD"
        )
        self.errors_total = meter.create_counter(
            "llm.errors.total", description="Total errors"
        )
        self.latency = meter.create_histogram(
            "llm.latency.ms", description="LLM latency in milliseconds"
        )
        self.tokens_per_request = meter.create_histogram(
            "llm.tokens.per_request", description="Tokens per request"
        )

    def record_request(self, model: str, success: bool, latency_ms: float,
                       tokens_in: int, tokens_out: int, cost: float):
        attrs = {"model": model}
        self.requests_total.add(1, attrs)
        self.latency.record(latency_ms, attrs)
        self.tokens_total.add(tokens_in + tokens_out, {**attrs, "type": "total"})
        self.tokens_total.add(tokens_in, {**attrs, "type": "prompt"})
        self.tokens_total.add(tokens_out, {**attrs, "type": "completion"})
        self.cost_total.add(cost, attrs)
        self.tokens_per_request.record(tokens_in + tokens_out, attrs)


propagator = TraceContextTextMapPropagator()


def inject_context(headers: Dict) -> Dict:
    propagator.inject(headers)
    return headers


def extract_context(headers: Dict):
    return propagator.extract(headers)


def calculate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    pricing = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }
    if model not in pricing:
        return 0.0
    p = pricing[model]
    return (tokens_in * p["input"] + tokens_out * p["output"]) / 1_000_000
