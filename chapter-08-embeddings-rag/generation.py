"""
Geração RAG com citação, grounding, anti-hallucination
"""

from typing import List, Dict, Optional
import re


class RAGGenerator:
    def __init__(self, llm_client, max_context_tokens: int = 4000):
        self.llm = llm_client
        self.max_context_tokens = max_context_tokens
    
    def build_prompt(self, query: str, contexts: List[Dict], 
                     system_prompt: str = None) -> str:
        """
        contexts: [{'content': str, 'id': str, 'metadata': {...}}, ...]
        """
        context_blocks = []
        for i, ctx in enumerate(contexts, 1):
            source_info = ctx.get('metadata', {}).get('source', f'Source {i}')
            context_blocks.append(f"[Source {i}] {ctx['content']}\n(Source: {source_info})")
        
        context_str = "\n\n".join(context_blocks)
        
        default_system = """You are a helpful assistant. Answer the question using ONLY the provided sources.
Cite sources using [Source X] format. If the answer is not in the provided sources, say "I don't know based on the provided sources."
Be concise and accurate."""
        
        system = system_prompt or default_system
        
        prompt = f"""{system}

Context:
{context_str}

Question: {query}

Answer:"""
        return prompt
    
    def generate(self, query: str, contexts: List[Dict], 
                 temperature: float = 0.1, max_tokens: int = 512) -> Dict:
        prompt = self.build_prompt(query, contexts)
        
        response = self.llm.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["\n\nQuestion:", "\n\nContext:"]
        )
        
        # Extrair citações
        citations = self._extract_citations(response, len(contexts))
        
        return {
            'answer': response.strip(),
            'citations': citations,
            'sources_used': [c['id'] for c in contexts if c['id'] in citations],
            'prompt_tokens': len(prompt.split()),  # aproximação
        }
    
    def _extract_citations(self, text: str, num_sources: int) -> List[Dict]:
        """Extrai [Source X] do texto"""
        citations = []
        pattern = r'\[Source (\d+)\]'
        matches = re.findall(pattern, text)
        for m in matches:
            idx = int(m) - 1
            if 0 <= idx < num_sources:
                citations.append({'source_index': idx, 'marker': f'[Source {m}]'})
        return citations


# ---------------------------------------------------------
# ANTI-HALLUCINATION: VERIFICAÇÃO DE GROUNDING
# ---------------------------------------------------------
class GroundingVerifier:
    """Verifica se resposta está fundamentada nos contextos (Faithfulness)"""
    
    def __init__(self, llm_client=None):
        self.llm = llm_client
    
    def verify(self, answer: str, contexts: List[Dict]) -> Dict:
        """
        Retorna: {'faithful': bool, 'unsupported_claims': [...], 'score': float}
        """
        if self.llm is None:
            return {'faithful': None, 'unsupported_claims': ['LLM client not available'], 'score': None}
        
        context_str = "\n".join([f"[{i+1}] {c['content']}" for i, c in enumerate(contexts)])
        
        # Escape braces to prevent f-string injection
        safe_answer = answer.replace('{', '{{').replace('}', '}}')
        safe_context = context_str.replace('{', '{{').replace('}', '}}')
        
        prompt = f"""Context:
{safe_context}

Answer:
{safe_answer}

Task: Identify any claims in the Answer that are NOT supported by the Context.
List each unsupported claim. If all claims are supported, respond "ALL_SUPPORTED".

Unsupported claims:"""
        
        response = self.llm.generate(prompt, temperature=0, max_tokens=200)
        
        if "ALL_SUPPORTED" in response.upper():
            return {'faithful': True, 'unsupported_claims': [], 'score': 1.0}
        else:
            claims = [c.strip() for c in response.split('\n') if c.strip()]
            return {'faithful': False, 'unsupported_claims': claims, 'score': 0.0}