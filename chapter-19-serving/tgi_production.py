"""
TGI (Text Generation Inference) Production Setup
"""

# ---------------------------------------------------------
# TGI DOCKER COMPOSE
# ---------------------------------------------------------
tgi_docker_compose = """
version: '3.8'
services:
  tgi:
    image: ghcr.io/huggingface/text-generation-inference:2.0
    container_name: tgi-server
    ports:
      - "8080:80"
    volumes:
      - ./data:/data
    environment:
      - MODEL_ID=meta-llama/Llama-3-70B-Instruct
      - MAX_INPUT_LENGTH=4096
      - MAX_TOTAL_TOKENS=8192
      - MAX_BATCH_PREFILL_TOKENS=4096
      - MAX_BATCH_TOTAL_TOKENS=8192
      - MAX_BATCH_SIZE=32
      - MAX_CONCURRENT_REQUESTS=128
      - MAX_CLIENT_BATCH_SIZE=32
      - MAX_BEST_OF=16
      - MAX_STOP_SEQUENCES=4
      - QUANTIZE=awq  # awq, gptq, bitsandbytes-nf4, bitsandbytes-fp4
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
      - CUDA_VISIBLE_DEVICES=0,1,2,3
      - NUM_SHARD=4
      - SHARDED=true
      - PORT=80
      - LOG_LEVEL=info
      - JSON_OUTPUT=false
      - OPTIMUM_QUANTO=false
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    shm_size: 32g
    ulimits:
      memlock: -1
      stack: 67108864
"""

# ---------------------------------------------------------
# TGI CLIENT (Python)
# ---------------------------------------------------------
from text_generation import Client
import asyncio
from typing import List


class TGIClient:
    def __init__(self, url: str = "http://localhost:8080", timeout: int = 60):
        self.client = Client(url, timeout=timeout)

    def generate(self, prompt: str, **params) -> str:
        """
        Synchronous generation
        """
        response = self.client.generate(
            prompt,
            max_new_tokens=params.get("max_new_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            top_k=params.get("top_k", 50),
            stop_sequences=params.get("stop", []),
            do_sample=params.get("do_sample", True),
            seed=params.get("seed"),
        )
        return response.generated_text

    async def generate_stream(self, prompt: str, **params):
        """
        Streaming generation
        """
        async for response in self.client.generate_stream(
            prompt,
            max_new_tokens=params.get("max_new_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            top_k=params.get("top_k", 50),
            stop_sequences=params.get("stop", []),
            do_sample=params.get("do_sample", True),
        ):
            if not response.token.special:
                yield response.token.text

    def generate_batch(self, prompts: List[str], **params) -> List[str]:
        """
        Batch generation
        """
        responses = self.client.generate(
            prompts,
            max_new_tokens=params.get("max_new_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.9),
            top_k=params.get("top_k", 50),
            stop_sequences=params.get("stop", []),
        )
        return [r.generated_text for r in responses]


# ---------------------------------------------------------
# TGI SPECULATIVE DECODING
# ---------------------------------------------------------
tgi_speculative_config = """
# TGI Speculative Decoding Config
# Adicionar ao docker-compose environment:

# Draft model (smaller, faster)
- SPECULATIVE_DRAFT_MODEL_ID=meta-llama/Llama-3-8B-Instruct
- SPECULATIVE_NUM_DRAFT_TOKENS=5
- SPECULATIVE_ACCEPTANCE_THRESHOLD=0.1

# Ou usar Medusa heads (built-in)
- SPECULATIVE_MEDUSA_NUM_HEADS=3
- SPECULATIVE_MEDUSA_NUM_LAYERS=1
"""


class TGISpeculativeConfig:
    """
    Configuração de Speculative Decoding para TGI
    """

    def __init__(
        self,
        draft_model_id: str = None,
        num_draft_tokens: int = 5,
        acceptance_threshold: float = 0.1,
        medusa_num_heads: int = None,
        medusa_num_layers: int = None,
    ):
        self.draft_model_id = draft_model_id
        self.num_draft_tokens = num_draft_tokens
        self.acceptance_threshold = acceptance_threshold
        self.medusa_num_heads = medusa_num_heads
        self.medusa_num_layers = medusa_num_layers

    def to_env_vars(self) -> dict:
        """Retorna variáveis de ambiente para o docker-compose"""
        env = {}
        if self.draft_model_id:
            env["SPECULATIVE_DRAFT_MODEL_ID"] = self.draft_model_id
        env["SPECULATIVE_NUM_DRAFT_TOKENS"] = str(self.num_draft_tokens)
        env["SPECULATIVE_ACCEPTANCE_THRESHOLD"] = str(self.acceptance_threshold)
        if self.medusa_num_heads:
            env["SPECULATIVE_MEDUSA_NUM_HEADS"] = str(self.medusa_num_heads)
        if self.medusa_num_layers:
            env["SPECULATIVE_MEDUSA_NUM_LAYERS"] = str(self.medusa_num_layers)
        return env
