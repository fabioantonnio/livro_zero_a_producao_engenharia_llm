"""
Templates de prompt reutilizáveis e versionados
"""

from string import Template
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json

@dataclass
class PromptTemplate:
    """Template versionado com validação"""
    name: str
    version: str
    system: str
    instruction: str
    examples: List[Dict[str, str]] = field(default_factory=list)
    output_format: str = "json"
    variables: List[str] = field(default_factory=list)
    
    def render(self, **kwargs) -> str:
        """Renderiza prompt com variáveis"""
        # Validar variáveis requeridas
        missing = set(self.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Variáveis obrigatórias faltando: {missing}")
        
        parts = []
        
        # System
        if self.system:
            parts.append(f"<|system|>\n{self.system}")
        
        # Instrução
        parts.append(f"<|instruction|>\n{self.instruction}")
        
        # Exemplos (few-shot)
        if self.examples:
            ex_str = "\n\n".join([
                f"Example {i+1}:\nInput: {ex['input']}\nOutput: {ex['output']}"
                for i, ex in enumerate(self.examples)
            ])
            parts.append(f"<|examples|>\n{ex_str}")
        
        # Formato de saída
        if self.output_format:
            parts.append(f"<|output_format|>\n{self.output_format}")
        
        # Query/Input atual
        if 'input' in kwargs:
            parts.append(f"<|input|>\n{kwargs['input']}")
        
        # Contexto adicional (RAG, etc.)
        if 'context' in kwargs:
            parts.append(f"<|context|>\n{kwargs['context']}")
        
        return "\n\n".join(parts)

# ---------------------------------------------------------
# TEMPLATES PRÉ-DEFINIDOS (versionados)
# ---------------------------------------------------------

TEMPLATES = {
    "qa_basic_v1": PromptTemplate(
        name="qa_basic",
        version="1.0",
        system="You are a helpful assistant. Answer accurately and concisely.",
        instruction="Answer the question based on the provided context. If the answer is not in the context, say 'I don't know based on the provided context.'",
        output_format="Answer: <your answer>\nSources: [Source 1, Source 2, ...]",
        variables=["context", "input"],
    ),
    
    "cot_math_v1": PromptTemplate(
        name="cot_math",
        version="1.0",
        system="You are an expert mathematician. Solve problems step by step.",
        instruction="Solve the math problem step by step. Show all reasoning clearly.",
        examples=[
            {
                "input": "If 3x + 7 = 22, what is x?",
                "output": "Step 1: Subtract 7 from both sides: 3x = 15\nStep 2: Divide by 3: x = 5\nAnswer: 5"
            }
        ],
        output_format="Reasoning:\n<step by step>\n\nAnswer: <final number>",
        variables=["input"],
    ),
    
    "code_generation_v1": PromptTemplate(
        name="code_generation",
        version="1.0",
        system="You are an expert Python developer. Write clean, efficient, well-documented code.",
        instruction="Generate Python code for the given task. Include type hints, docstrings, and error handling.",
        examples=[
            {
                "input": "Write a function to compute fibonacci numbers with memoization",
                "output": "from functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef fibonacci(n: int) -> int:\n    \"\"\"Compute nth Fibonacci number with memoization.\"\"\"\n    if n < 2:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
            }
        ],
        output_format="```python\\n<code>\\n```",
        variables=["input"],
    ),
    
    "rag_citation_v1": PromptTemplate(
        name="rag_citation",
        version="1.0",
        system="You are a research assistant. Answer using ONLY the provided sources. Cite sources using [Source X] format.",
        instruction="Answer the question based on the provided sources. Be precise and cite every claim.",
        output_format="Answer: <your answer with [Source X] citations>\\n\\nConfidence: <0-100%>",
        variables=["context", "input"],
    ),
}

def get_template(name: str, version: str = "latest") -> PromptTemplate:
    if version != "latest":
        # Normalizar versao: aceitar "1.0", "1", "v1" -> chave "v1"
        version_norm = version
        if version_norm.startswith('v'):
            version_norm = version_norm[1:]
        try:
            # Se e numero inteiro (ex: "1.0" -> 1 -> "1"), usar sem sufixo decimal
            version_norm = str(int(float(version_norm)))
        except ValueError:
            pass
        key = f"{name}_v{version_norm}"
        if key not in TEMPLATES:
            # Tentar chave original (sem normalizacao) como fallback
            key_orig = f"{name}_v{version}"
            if key_orig in TEMPLATES:
                key = key_orig
            else:
                raise ValueError(f"Template {key} (ou {key_orig}) not found")
        return TEMPLATES[key]
    
    # Get latest version: find highest version number for this template name
    matching = [k for k in TEMPLATES if k.startswith(f"{name}_v")]
    if not matching:
        raise ValueError(f"No templates found for {name}")
    
    # Parse version numbers properly (handle v1, v2, v10, etc.)
    def version_key(k):
        try:
            return int(k.split('_v')[-1])
        except ValueError:
            return 0
    
    latest_key = max(matching, key=version_key)
    return TEMPLATES[latest_key]
