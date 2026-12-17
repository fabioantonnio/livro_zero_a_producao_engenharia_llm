"""
GGUF Quantization Types (llama.cpp k-quants)
"""

# ---------------------------------------------------------
# GGUF QUANTIZATION TYPES
# ---------------------------------------------------------
GGUF_QUANT_TYPES = {
    # 2-bit
    "Q2_K": {"bits": 2, "type": "k-quants", "desc": "2-bit k-quant"},
    "Q2_K_S": {"bits": 2, "type": "k-quants", "desc": "2-bit small"},

    # 3-bit
    "Q3_K": {"bits": 3, "type": "k-quants", "desc": "3-bit k-quant"},
    "Q3_K_S": {"bits": 3, "type": "k-quants", "desc": "3-bit small"},
    "Q3_K_M": {"bits": 3, "type": "k-quants", "desc": "3-bit medium"},
    "Q3_K_L": {"bits": 3, "type": "k-quants", "desc": "3-bit large"},

    # 4-bit (most popular)
    "Q4_K": {"bits": 4, "type": "k-quants", "desc": "4-bit k-quant"},
    "Q4_K_S": {"bits": 4, "type": "k-quants", "desc": "4-bit small"},
    "Q4_K_M": {"bits": 4, "type": "k-quants", "desc": "4-bit medium (RECOMMENDED)"},
    "Q4_K_L": {"bits": 4, "type": "k-quants", "desc": "4-bit large"},

    # 5-bit
    "Q5_K": {"bits": 5, "type": "k-quants", "desc": "5-bit k-quant"},
    "Q5_K_S": {"bits": 5, "type": "k-quants", "desc": "5-bit small"},
    "Q5_K_M": {"bits": 5, "type": "k-quants", "desc": "5-bit medium"},
    "Q5_K_L": {"bits": 5, "type": "k-quants", "desc": "5-bit large"},

    # 6-bit
    "Q6_K": {"bits": 6, "type": "k-quants", "desc": "6-bit k-quant"},
    "Q6_K": {"bits": 6, "type": "k-quants", "desc": "6-bit k-quant"},

    # 8-bit
    "Q8_0": {"bits": 8, "type": "k-quants", "desc": "8-bit k-quant (near FP16)"},

    # Legacy (deprecated)
    "Q4_0": {"bits": 4, "type": "legacy", "desc": "Legacy 4-bit"},
    "Q4_1": {"bits": 4, "type": "legacy", "desc": "Legacy 4-bit v1"},
    "Q5_0": {"bits": 5, "type": "legacy", "desc": "Legacy 5-bit"},
    "Q5_1": {"bits": 5, "type": "legacy", "desc": "Legacy 5-bit v1"},
    "Q8_1": {"bits": 8, "type": "legacy", "desc": "Legacy 8-bit"},
}

# ---------------------------------------------------------
# GGUF QUANTIZATION DETAILS
# ---------------------------------------------------------
"""
k-quant structure (Q4_K_M example):
- Super-block: 256 weights
- Block: 32 weights
- Sub-block: 16 weights
- Scales: 4-bit (quantized) + 8-bit min
- Weights: 4-bit quantized
- Scales per super-block: 16 scales (4-bit) + 16 mins (8-bit)
- Weights per block: 32 * 4-bit = 16 bytes
- Total: ~4.5 bits/param (overhead included)
"""

# ---------------------------------------------------------
# GGUF CONVERSION (Python)
# ---------------------------------------------------------
def convert_to_gguf(
    model_path: str,
    output_path: str,
    quantization: str = "Q4_K_M",
    device: str = "cpu",
):
    """
    Converte modelo HF para GGUF usando llama.cpp tools
    """
    import subprocess

    # 1. Convert HF to GGUF (fp16)
    subprocess.run([
        "python", "convert_hf_to_gguf.py",
        model_path,
        "--outfile", f"{output_path}/model-f16.gguf",
        "--outtype", "f16",
    ], check=True)

    # 2. Quantize
    subprocess.run([
        "llama-quantize",
        f"{output_path}/model-f16.gguf",
        f"{output_path}/model-{quantization}.gguf",
        quantization,
    ], check=True)

    print(f"Model saved to {output_path}/model-{quantization}.gguf")


# ---------------------------------------------------------
# LLAMA.CPP PYTHON BINDINGS
# ---------------------------------------------------------
def load_gguf_model(model_path: str, n_gpu_layers: int = -1, n_ctx: int = 4096):
    """
    Carrega modelo GGUF com llama-cpp-python
    """
    from llama_cpp import Llama

    llm = Llama(
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,  # -1 = all layers on GPU
        n_ctx=n_ctx,
        n_batch=512,
        n_threads=8,
        verbose=False,
    )
    return llm


def generate_gguf(llm, prompt: str, max_tokens: int = 512, temp: float = 0.7):
    """Gera texto com modelo GGUF"""
    output = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temp,
        top_p=0.95,
        stop=["<|endoftext|>", "###"],
        echo=False,
    )
    return output['choices'][0]['text']
