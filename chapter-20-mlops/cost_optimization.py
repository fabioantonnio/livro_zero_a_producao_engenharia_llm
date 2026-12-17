"""
Cost Optimization: Spot Instances, Autoscaling, Quantizacao, Caching
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum
import asyncio


class InstanceType(Enum):
    ON_DEMAND = "on_demand"
    SPOT = "spot"
    PREEMPTIBLE = "preemptible"
    RESERVED = "reserved"


@dataclass
class InstanceConfig:
    """Configuracao de instancia de nuvem"""
    instance_type: InstanceType
    gpu_type: str  # "A100-80GB", "H100-80GB", "V100-32GB"
    gpu_count: int
    cpu: int
    memory_gb: int
    price_per_hour: float  # USD
    spot_max_price: float = None  # Para instancias spot


@dataclass
class AutoscalingConfig:
    """Configuracao de autoscaling"""
    min_replicas: int = 1
    max_replicas: int = 10
    target_gpu_utilization: float = 0.7
    target_request_latency_ms: float = 200
    scale_up_stabilization: int = 60  # segundos
    scale_down_stabilization: int = 300  # segundos
    metrics_window: int = 300  # 5 minutos


class CostOptimizer:
    """Otimizador de custo para infraestrutura de LLMs"""

    def __init__(self, cloud_provider: str = "aws"):
        self.cloud_provider = cloud_provider
        self.instance_catalog = self._load_instance_catalog()

    def _load_instance_catalog(self) -> Dict[str, InstanceConfig]:
        """Catalogo de instancias com preços aproximados (USD/hora)"""
        return {
            "aws": {
                "p4d.24xlarge": InstanceConfig(InstanceType.ON_DEMAND, "A100-40GB", 8, 96, 1152, 32.77),
                "p4d.24xlarge-spot": InstanceConfig(InstanceType.SPOT, "A100-40GB", 8, 96, 1152, 9.83, 10.0),
                "p5.48xlarge": InstanceConfig(InstanceType.ON_DEMAND, "H100-80GB", 8, 192, 2048, 98.32),
                "p5.48xlarge-spot": InstanceConfig(InstanceType.SPOT, "H100-80GB", 8, 192, 2048, 29.50, 30.0),
                "g5.48xlarge": InstanceConfig(InstanceType.ON_DEMAND, "A10G-24GB", 8, 192, 768, 16.29),
                "g5.48xlarge-spot": InstanceConfig(InstanceType.SPOT, "A10G-24GB", 8, 192, 768, 4.89, 5.0),
            },
            "gcp": {
                "a2-ultragpu-8g": InstanceConfig(InstanceType.ON_DEMAND, "A100-80GB", 8, 96, 1360, 31.20),
                "a2-ultragpu-8g-spot": InstanceConfig(InstanceType.PREEMPTIBLE, "A100-80GB", 8, 96, 1360, 9.36, 10.0),
                "a3-highgpu-8g": InstanceConfig(InstanceType.ON_DEMAND, "H100-80GB", 8, 192, 2048, 95.00),
            },
            "azure": {
                "ND96asr_v4": InstanceConfig(InstanceType.ON_DEMAND, "A100-80GB", 8, 112, 1400, 30.00),
                "ND96asr_v4-spot": InstanceConfig(InstanceType.SPOT, "A100-80GB", 8, 96, 1400, 9.00, 10.0),
            },
        }

    def recommend_instance(self, gpu_type: str, gpu_count: int,
                          budget_per_hour: float = None,
                          prefer_spot: bool = True) -> InstanceConfig:
        """Recomenda instancia otima baseado em tipo de GPU e orcamento"""
        catalog = self.instance_catalog.get(self.cloud_provider, {})

        candidates = []
        for name, config in catalog.items():
            if config.gpu_type == gpu_type and config.gpu_count >= gpu_count:
                if budget_per_hour and config.price_per_hour > budget_per_hour:
                    continue
                if prefer_spot and config.instance_type == InstanceType.SPOT:
                    candidates.append((config.price_per_hour, name, config))
                elif not prefer_spot:
                    candidates.append((config.price_per_hour, name, config))

        if not candidates:
            raise ValueError(f"Nenhuma instancia adequada para {gpu_type}x{gpu_count}")

        # Ordenar por preco
        candidates.sort(key=lambda x: x[0])
        return candidates[0][2]

    def estimate_monthly_cost(self, instance_config: InstanceConfig,
                              replicas: int, hours_per_month: int = 730) -> float:
        """Estima custo mensal"""
        return instance_config.price_per_hour * replicas * hours_per_month


# ---------------------------------------------------------
# KEDA AUTOSCALING PARA LLM SERVING
# ---------------------------------------------------------
keda_scaledobject = """
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-scaler
  namespace: llm-serving
spec:
  scaleTargetRef:
    name: vllm-llama-70b
  pollingInterval: 15
  cooldownPeriod: 300
  minReplicaCount: 2
  maxReplicaCount: 20
  fallback:
    failureThreshold: 3
    replicas: 3
  triggers:
  # GPU Utilization
  - type: prometheus
    metadata:
      serverAddress: http://prometheus.monitoring:9090
      metricName: DCGM_FI_DEV_GPU_UTIL
      query: |
        avg(DCGM_FI_DEV_GPU_UTIL{namespace="llm-serving",pod=~"vllm-.*"})
      threshold: "70"
      queryType: "average"
  # Request Latency (P99)
  - type: prometheus
    metadata:
      serverAddress: http://prometheus.monitoring:9090
      metricName: vllm:request_latency_seconds
      query: |
        histogram_quantile(0.99, rate(vllm:request_duration_seconds_bucket[5m]))
      threshold: "2"  # 2 segundos
      queryType: "quantile"
  # Queue Length
  - type: prometheus
    metadata:
      serverAddress: http://prometheus.monitoring:9090
      metricName: vllm:queue_length
      query: |
        vllm:queue_length{namespace="llm-serving"}
      threshold: "10"
      queryType: "average"
  # GPU Memory
  - type: prometheus
    metadata:
      serverAddress: http://prometheus.monitoring:9090
      metricName: DCGM_FI_DEV_FB_USED
      query: |
        avg(DCGM_FI_DEV_FB_USED{namespace="llm-serving"} / DCGM_FI_DEV_FB_TOTAL)
      threshold: "0.85"
      queryType: "average"
"""


# ---------------------------------------------------------
# QUANTIZACAO ECONOMIA DE CUSTO
# ---------------------------------------------------------
class QuantizationCostSavings:
    @staticmethod
    def calculate_savings(model_size_gb: float, quantization: str) -> Dict:
        """Calcula economia de quantizacao"""
        quantization_ratios = {
            "fp16": 1.0,
            "bf16": 1.0,
            "int8": 0.5,
            "int4_gptq": 0.25,
            "int4_awq": 0.25,
            "int4_gguf_q4_k_m": 0.28,
            "fp8": 0.5,
            "nf4": 0.25,
        }

        ratio = quantization_ratios.get(quantization, 1.0)
        compressed_size = model_size_gb * ratio
        savings_gb = model_size_gb - compressed_size
        savings_pct = (1 - ratio) * 100

        # Estimativa de custo (GPU memory cost ~$2/GB/hora em A100)
        memory_cost_per_gb_hour = 2.0  # USD/GB/hora
        hourly_savings = savings_gb * memory_cost_per_gb_hour
        monthly_savings = hourly_savings * 730

        return {
            "original_size_gb": model_size_gb,
            "compressed_size_gb": compressed_size,
            "savings_gb": savings_gb,
            "savings_pct": savings_pct,
            "hourly_savings_usd": hourly_savings,
            "monthly_savings_usd": monthly_savings,
        }


# ---------------------------------------------------------
# KV-CACHE CACHING (Prefix Caching)
# ---------------------------------------------------------
class KVCacheOptimizer:
    """Otimizador de KV-Cache com Prefix Caching"""

    def __init__(self, cache_size_gb: int = 100):
        self.cache_size_gb = cache_size_gb
        self.prefix_cache = {}  # prefix_hash -> KV blocks
        self.hit_count = 0
        self.miss_count = 0

    def get_cache_key(self, prefix_tokens: List[int]) -> str:
        """Gera chave de cache para prefixo"""
        import hashlib
        token_str = ",".join(map(str, prefix_tokens))
        return hashlib.sha256(token_str.encode()).hexdigest()[:16]

    def get(self, prefix_tokens: List[int]) -> Optional[Dict]:
        """Recupera KV do cache pelo prefixo"""
        key = self.get_cache_key(prefix_tokens)
        if key in self.prefix_cache:
            self.hit_count += 1
            return self.prefix_cache[key]
        self.miss_count += 1
        return None

    def put(self, prefix_tokens: List[int], kv_blocks: Dict):
        """Armazena KV no cache pelo prefixo"""
        key = self.get_cache_key(prefix_tokens)
        # Evicao LRU se necessario
        if len(self.prefix_cache) >= 10000:
            # Remove o mais antigo
            oldest = next(iter(self.prefix_cache))
            del self.prefix_cache[oldest]
        self.prefix_cache[key] = kv_blocks

    def get_hit_rate(self) -> float:
        """Retorna taxa de acerto do cache"""
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0


# ---------------------------------------------------------
# REQUEST BATCHING OPTIMIZER
# ---------------------------------------------------------
class RequestBatcher:
    """Agrupador de requisicoes para batching otimizado"""

    def __init__(self, max_batch_size: int = 32, max_wait_ms: int = 10):
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue: asyncio.Queue = asyncio.Queue()
        self.processing = False

    async def submit(self, request: Dict) -> asyncio.Future:
        """Submete requisicao para processamento em lote"""
        future = asyncio.Future()
        await self.queue.put((request, future))

        if not self.processing:
            asyncio.create_task(self._process_batch())

        return await future

    async def _process_batch(self):
        self.processing = True
        while True:
            batch = []
            futures = []

            # Coletar lote
            try:
                # Aguardar primeira requisicao
                request, future = await asyncio.wait_for(
                    self.queue.get(), timeout=self.max_wait_ms / 1000
                )
                batch.append(request)
                futures.append(future)

                # Coletar mais ate max_batch_size
                while len(batch) < self.max_batch_size:
                    try:
                        request, future = self.queue.get_nowait()
                        batch.append(request)
                        futures.append(future)
                    except asyncio.QueueEmpty:
                        break
            except asyncio.TimeoutError:
                if not batch:
                    self.processing = False
                    return

            # Processar lote
            try:
                results = await self._execute_batch(batch)
                for future, result in zip(futures, results):
                    future.set_result(result)
            except Exception as e:
                for future in futures:
                    future.set_exception(e)

    async def _execute_batch(self, batch: List[Dict]) -> List:
        """Executa lote de requisicoes (implementacao especifica)"""
        # Simplificado: retorna resultados ficticios
        return [{"status": "ok"} for _ in batch]
