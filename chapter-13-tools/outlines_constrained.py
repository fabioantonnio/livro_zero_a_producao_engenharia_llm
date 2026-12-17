"""
Outlines: Constrained Decoding para Structured Output garantido
pip install outlines
"""

import outlines
from outlines.models import Transformers, VLLM, TGI
from pydantic import BaseModel, Field
from typing import List, Optional
import json


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    relevance_score: float = Field(ge=0, le=1)


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int
    search_time_ms: float


# Opcao A: Transformers (CPU/GPU local)
# model = outlines.models.Transformers("meta-llama/Meta-Llama-3.1-8B-Instruct")

# Opcao B: vLLM (serving otimizado)
# model = outlines.models.VLLM("meta-llama/Meta-Llama-3.1-8B-Instruct")

# Opcao C: TGI (Text Generation Inference)
# model = outlines.models.TGI("http://localhost:8080")

# A) JSON Schema constrained generation
# json_generator = outlines.generate.json(model, SearchResponse.model_json_schema())

# B) Regex constrained generation
# regex_generator = outlines.generate.regex(model, r"\d{4}-\d{2}-\d{2}")

# Uso:
# prompt = "Search for: best practices for RAG systems"
# result = json_generator(prompt)
# print(f"Query: {result.query}")
