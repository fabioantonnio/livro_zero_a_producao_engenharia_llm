"""
Benchmarking & Profiling LLM Serving
"""

import time
import torch
import numpy as np
from dataclasses import dataclass
from typing import List, Dict
import asyncio
import aiohttp


@dataclass
class BenchmarkConfig:
    model: str
    batch_sizes: List[int] = None
    input_lens: List[int] = None
    output_lens: List[int] = None
    num_requests: int = 100
    warmup_requests: int = 10
    concurrency: List[int] = None


@dataclass
class BenchmarkResult:
    model: str
    batch_size: int
    input_len: int
    output_len: int
    concurrency: int
    throughput: float  # tokens/sec
    ttft_p50: float    # Time to First Token (ms)
    ttft_p95: float
    ttft_p99: float
    tpot_p50: float    # Time per Output Token (ms)
    tpot_p95: float
    tpot_p99: float
    e2e_latency_p50: float
    e2e_latency_p99: float
    gpu_memory_peak: float  # GB
    gpu_util_avg: float     # %
    cost_per_million: float  # $


class LLMBenchmarker:
    def __init__(self, client, config: BenchmarkConfig):
        self.client = client
        self.config = config

    async def run_benchmark(self) -> List[BenchmarkResult]:
        """
        Executa o benchmark completo em vários cenários
        """
        results = []

        for batch_size in self.config.batch_sizes or [1]:
            for input_len in self.config.input_lens or [128]:
                for output_len in self.config.output_lens or [128]:
                    for concurrency in self.config.concurrency or [1]:
                        result = await self._run_scenario(
                            batch_size, input_len, output_len, concurrency
                        )
                        results.append(result)

        return results

    async def _run_scenario(
        self,
        batch_size: int,
        input_len: int,
        output_len: int,
        concurrency: int,
    ) -> BenchmarkResult:
        """Executa um cenário específico de benchmark"""
        # Gerar prompts de teste
        prompts = self._generate_prompts(batch_size * concurrency, input_len)

        # Warmup
        await self._warmup(self.config.warmup_requests)

        # Benchmark
        latencies = []
        ttfts = []
        tpots = []

        semaphore = asyncio.Semaphore(concurrency)

        async def single_request(prompt):
            async with semaphore:
                return await self._time_request(prompt, output_len)

        tasks = [single_request(p) for p in prompts]
        scenario_results = await asyncio.gather(*tasks)

        for r in scenario_results:
            latencies.append(r['e2e_latency'])
            ttfts.append(r['ttft'])
            tpots.extend(r['tpots'])

        # Calcular métricas
        total_tokens = len(prompts) * output_len
        total_time = max(latencies) if latencies else 1
        throughput = total_tokens / total_time

        return BenchmarkResult(
            model=self.config.model,
            batch_size=batch_size,
            input_len=input_len,
            output_len=output_len,
            concurrency=concurrency,
            throughput=throughput,
            ttft_p50=float(np.percentile(ttfts, 50)),
            ttft_p95=float(np.percentile(ttfts, 95)),
            ttft_p99=float(np.percentile(ttfts, 99)),
            tpot_p50=float(np.percentile(tpots, 50)) if tpots else 0,
            tpot_p95=float(np.percentile(tpots, 95)) if tpots else 0,
            tpot_p99=float(np.percentile(tpots, 99)) if tpots else 0,
            e2e_latency_p50=float(np.percentile(latencies, 50)),
            e2e_latency_p99=float(np.percentile(latencies, 99)),
            gpu_memory_peak=0,  # TODO: query nvidia-smi
            gpu_util_avg=0,      # TODO: query DCGM
            cost_per_million=0,  # TODO: calculate
        )

    def _generate_prompts(self, num_prompts: int, input_len: int) -> List[str]:
        """Gera prompts de teste com tamanho especificado"""
        prompts = []
        for _ in range(num_prompts):
            prompt = "Oi, este é um teste de benchmark. " * (input_len // 30 + 1)
            prompts.append(prompt[:input_len])
        return prompts

    async def _time_request(self, prompt: str, max_tokens: int) -> Dict:
        """Mede o tempo de uma requisição individual com streaming"""
        start = time.perf_counter()
        first_token_time = None
        token_times = []

        # Streaming request
        async for token in self.client.generate_stream(prompt, max_tokens=max_tokens):
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            token_times.append(now)

        end = time.perf_counter()

        return {
            'e2e_latency': (end - start) * 1000,
            'ttft': (first_token_time - start) * 1000 if first_token_time else 0,
            'tpots': np.diff(token_times) * 1000 if len(token_times) > 1 else [],
        }

    async def _warmup(self, n: int):
        """Executa requisições de aquecimento"""
        for _ in range(n):
            await self.client.generate("Warmup request", max_tokens=10)


# ---------------------------------------------------------
# PROFILING TOOLS
# ---------------------------------------------------------
def profile_vllm(engine, prompts, output_len=128):
    """
    Profile vLLM engine com PyTorch Profiler
    """
    from torch.profiler import profile, record_function, ProfilerActivity

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for prompt in prompts:
            from vllm import SamplingParams
            engine.generate(prompt, SamplingParams(max_tokens=output_len))

    # Export
    prof.export_chrome_trace("vllm_trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


def profile_tensorrt_llm(engine, prompts):
    """
    Profile TensorRT-LLM com NSight Systems
    Use: nsys profile --trace=cuda,nvtx python script.py
    """
    pass


def analyze_kv_cache_usage(engine, prompts):
    """Analyze KV-Cache memory usage"""
    import torch

    for prompt in prompts:
        # Get KV-Cache stats
        stats = engine.get_kv_cache_stats()
        print(f"KV-Cache: {stats['used_blocks']}/{stats['total_blocks']} blocks")
        print(f"Memory: {stats['memory_gb']:.2f} GB")
        print(f"Fragmentation: {stats['fragmentation']:.2%}")
