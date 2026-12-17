"""
vLLM Production Configuration & Deployment
"""

# ---------------------------------------------------------
# VLLM SERVER STARTUP SCRIPT
# ---------------------------------------------------------
vllm_startup_script = """#!/bin/bash
# vLLM Production Startup Script

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m vllm.entrypoints.openai.api_server \\
    --model /models/llama-3-70b-awq \\
    --tensor-parallel-size 4 \\
    --pipeline-parallel-size 1 \\
    --gpu-memory-utilization 0.95 \\
    --max-model-len 8192 \\
    --max-num-batched-tokens 8192 \\
    --max-num-seqs 256 \\
    --block-size 16 \\
    --swap-space 16 \\          # CPU swap space (GB)
    --enable-prefix-caching \\   # Prefix caching
    --enable-chunked-prefill \\  # Chunked prefill
    --max-num-batched-tokens 8192 \\
    --quantization awq \\        # AWQ, GPTQ, FP8, FP16
    --dtype auto \\
    --trust-remote-code \\
    --host 0.0.0.0 \\
    --port 8000 \\
    --uvicorn-log-level info \\
    --api-key $VLLM_API_KEY \\
    --disable-log-requests \\
    --enable-auto-tool-choice \\
    --tool-call-parser auto
"""

# ---------------------------------------------------------
# VLLM CLIENT (Python)
# ---------------------------------------------------------
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from typing import List


def create_vllm_engine(
    model_path: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int = 4096,
    quantization: str = None,  # "awq", "gptq", "fp8"
    enable_prefix_caching: bool = True,
    enable_chunked_prefill: bool = True,
    max_loras: int = 16,
    max_lora_rank: int = 64,
    max_cpu_loras: int = 8,
) -> LLM:
    """
    Cria engine vLLM otimizado para produção
    """

    engine = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
        block_size=16,
        swap_space=16,  # GB
        enable_prefix_caching=enable_prefix_caching,
        enable_chunked_prefill=enable_chunked_prefill,
        quantization=quantization,
        dtype="auto",
        trust_remote_code=True,
        max_loras=max_loras,
        max_lora_rank=max_lora_rank,
        max_cpu_loras=max_cpu_loras,
        enforce_eager=False,  # Use CUDA Graphs
    )
    return engine


def generate_vllm(
    engine: LLM,
    prompts: List[str],
    sampling_params: SamplingParams = None,
    lora_request: LoRARequest = None,
) -> List[str]:
    """
    Gera respostas com vLLM engine
    """

    if sampling_params is None:
        sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            max_tokens=512,
            stop=["<|endoftext|>", "###"],
            skip_special_tokens=True,
        )

    if lora_request:
        outputs = engine.generate(
            prompts, sampling_params, lora_request=lora_request
        )
    else:
        outputs = engine.generate(prompts, sampling_params)

    return [output.outputs[0].text for output in outputs]


# ---------------------------------------------------------
# MULTI-LORA SERVING
# ---------------------------------------------------------
def serve_multi_lora(engine: LLM, requests: List[dict]) -> List[str]:
    """
    Serve múltiplos LoRAs no mesmo batch
    requests: [{"prompt": "...", "lora_name": "adapter1"}, ...]
    """
    # Agrupa por LoRA
    lora_groups = {}
    for i, req in enumerate(requests):
        lora_name = req.get("lora_name")
        if lora_name not in lora_groups:
            lora_groups[lora_name] = []
        lora_groups[lora_name].append((i, req["prompt"]))

    results = [None] * len(requests)

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        max_tokens=512,
        stop=["<|endoftext|>", "###"],
        skip_special_tokens=True,
    )

    for lora_name, group in lora_groups.items():
        indices = [i for i, _ in group]
        prompts = [p for _, p in group]

        lora_request = LoRARequest(lora_name, 1, f"/loras/{lora_name}")
        outputs = engine.generate(prompts, sampling_params, lora_request=lora_request)

        for idx, output in zip(indices, outputs):
            results[idx] = output.outputs[0].text

    return results
