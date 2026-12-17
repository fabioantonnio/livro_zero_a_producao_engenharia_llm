"""
TensorRT-LLM: High-Performance Inference with C++ Runtime
"""

# ---------------------------------------------------------
# TENSORRT-LLM MODEL BUILD
# ---------------------------------------------------------
tensorrt_build_script = """#!/bin/bash
# TensorRT-LLM Model Build Script

# 1. Convert HF to TensorRT-LLM checkpoint
python /tensorrt_llm/examples/llama/convert_checkpoint.py \\
    --model_dir /models/llama-3-70b \\
    --output_dir /trt_checkpoints/llama-3-70b-fp8 \\
    --dtype fp8 \\
    --tp_size 4 \\
    --pp_size 1

# 2. Build TensorRT Engine
trtllm-build \\
    --checkpoint_dir /trt_checkpoints/llama-3-70b-fp8 \\
    --output_dir /trt_engines/llama-3-70b-fp8-tp4 \\
    --gemm_plugin fp8 \\
    --max_batch_size 256 \\
    --max_input_len 4096 \\
    --max_output_len 4096 \\
    --max_beam_width 1 \\
    --max_num_tokens 8192 \\
    --max_seq_len 8192 \\
    --enable_context_fmha enable \\
    --use_paged_context_fmha enable \\
    --remove_input_padding enable \\
    --use_fused_mlp enable \\
    --multiple_profiles enable \\
    --profile_max_batch_size 256 \\
    --profile_max_input_len 4096 \\
    --profile_max_output_len 4096
"""

# ---------------------------------------------------------
# TENSORRT-LLM PYTHON RUNTIME
# ---------------------------------------------------------
from typing import List


class TensorRTLLMEngine:
    def __init__(
        self,
        engine_dir: str,
        max_batch_size: int = 256,
        max_input_len: int = 4096,
        max_output_len: int = 4096,
    ):
        self.engine_dir = engine_dir
        self.max_batch_size = max_batch_size
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.llm = None  # Inicializado com tensorrt_llm.LLM

    def load(self):
        """
        Carrega o engine TensorRT-LLM
        Nota: requer tensorrt-llm instalado e GPU NVIDIA
        """
        from tensorrt_llm import LLM as TRTLLM
        self.llm = TRTLLM(
            model=self.engine_dir,
            max_batch_size=self.max_batch_size,
            max_input_len=self.max_input_len,
            max_output_len=self.max_output_len,
        )

    def generate(self, prompts: List[str], **params) -> List[str]:
        """
        Gera respostas com TensorRT-LLM
        """
        from tensorrt_llm import SamplingParams as TRTSamplingParams

        sampling_params = TRTSamplingParams(
            max_tokens=params.get("max_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            top_k=params.get("top_k", 50),
            stop=params.get("stop", []),
        )

        outputs = self.llm.generate(prompts, sampling_params)
        return [output.outputs[0].text for output in outputs]

    async def generate_stream(self, prompt: str, **params):
        """Streaming generation"""
        from tensorrt_llm import SamplingParams as TRTSamplingParams

        sampling_params = TRTSamplingParams(
            max_tokens=params.get("max_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            top_k=params.get("top_k", 50),
        )

        async for output in self.llm.generate_async(prompt, sampling_params):
            yield output.outputs[0].text


# ---------------------------------------------------------
# TENSORRT-LLM SPECULATIVE DECODING (Medusa/EAGLE)
# ---------------------------------------------------------
def build_medusa_engine(
    base_model_dir: str,
    medusa_heads_dir: str,
    output_dir: str,
    num_medusa_heads: int = 3,
    num_medusa_layers: int = 1,
) -> str:
    """
    Build TensorRT-LLM engine com Medusa Speculative Decoding
    Retorna o comando de build
    """
    build_cmd = f"""
    trtllm-build \\
        --checkpoint_dir {base_model_dir} \\
        --medusa_choices {medusa_heads_dir} \\
        --medusa_num_heads {num_medusa_heads} \\
        --medusa_num_layers {num_medusa_layers} \\
        --output_dir {output_dir} \\
        --gemm_plugin fp8 \\
        --max_batch_size 256 \\
        --max_input_len 4096 \\
        --max_output_len 4096 \\
        --speculative_decoding_mode medusa
    """
    return build_cmd


def build_eagle_engine(
    base_model_dir: str,
    eagle_model_dir: str,
    output_dir: str,
) -> str:
    """
    Build TensorRT-LLM engine com EAGLE Speculative Decoding
    Retorna o comando de build
    """
    build_cmd = f"""
    trtllm-build \\
        --checkpoint_dir {base_model_dir} \\
        --eagle_checkpoint_dir {eagle_model_dir} \\
        --output_dir {output_dir} \\
        --gemm_plugin fp8 \\
        --max_batch_size 256 \\
        --speculative_decoding_mode eagle
    """
    return build_cmd
