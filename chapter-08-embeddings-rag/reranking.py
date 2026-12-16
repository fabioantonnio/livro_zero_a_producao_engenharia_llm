"""
Reranking: Cross-Encoder, LLM-as-Reranker, Cohere Rerank
"""

import torch
from sentence_transformers import CrossEncoder
from typing import List, Dict
import numpy as np


class Reranker:
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2', 
                 device: str = None, batch_size: int = 32):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CrossEncoder(model_name, device=self.device)
        self.batch_size = batch_size
    
    def rerank(self, query: str, documents: List[Dict], top_k: int = 10) -> List[Dict]:
        """
        documents: lista de dicts com 'content' e 'score' (do retrieval)
        Retorna: top_k reordenados com novo 'rerank_score'
        """
        if not documents:
            return []
        
        # Preparar pares (query, doc)
        pairs = [(query, doc['content']) for doc in documents]
        
        # Scores do cross-encoder
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        
        # Ordenar
        for doc, score in zip(documents, scores):
            doc['cross_encoder_score'] = float(score)  # Chave compatível com HybridReranker
            # Preservar score original de retrieval se existir
            if 'score' in doc:
                doc['retrieval_score'] = doc['score']
        
        documents.sort(key=lambda x: x['cross_encoder_score'], reverse=True)
        return documents[:top_k]


class LLMReranker:
    """LLM-as-Reranker (Sun et al., 2023) - usa LLM para pontuar relevância"""
    
    def __init__(self, llm_client, prompt_template: str = None):
        self.llm = llm_client
        self.prompt = prompt_template or """Query: {query}
Document: {doc}

Rate relevance 0-10 (10 = perfectly answers query):
Score:"""
    
    def rerank(self, query: str, documents: List[Dict], top_k: int = 10) -> List[Dict]:
        # Para poucos docs (top-20), LLM pode ser viável
        scored = []
        for doc in documents[:50]:  # Limitar custo
            prompt = self.prompt.format(query=query, doc=doc['content'][:1000])
            try:
                response = self.llm.generate(prompt, max_tokens=10, temperature=0)
                score = float(re.search(r'(\d+\.?\d*)', response).group(1)) / 10
                doc['llm_rerank_score'] = score
                scored.append(doc)
            except:
                doc['llm_rerank_score'] = 0.0
                scored.append(doc)
        
        scored.sort(key=lambda x: x['llm_rerank_score'], reverse=True)
        return scored[:top_k]


class HybridReranker:
    """Combina múltiplos scores: weighted fusion"""
    
    def __init__(self, weights: Dict[str, float] = None):
        # weights: {'retrieval': 0.3, 'cross_encoder': 0.5, 'llm': 0.2}
        self.weights = weights or {'retrieval': 0.4, 'cross_encoder': 0.6}
    
    def rerank(self, query: str, documents: List[Dict]) -> List[Dict]:
        for doc in documents:
            score = 0.0
            for key, weight in self.weights.items():
                val = doc.get(f'{key}_score', doc.get('score', 0))
                score += weight * val
            doc['hybrid_score'] = score
        
        documents.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return documents