"""
Corrective RAG (CRAG): Avaliação leve + ação corretiva
"""

from typing import List, Dict
from dataclasses import dataclass
import requests

@dataclass
class CRAGConfig:
    relevance_threshold: float = 0.5  # Score mínimo para aceitar doc
    web_search_fallback: bool = True
    max_rewrite_attempts: int = 2
    web_search_top_k: int = 5

class CRAGPipeline:
    def __init__(
        self,
        llm_generate: Callable,
        vector_store,
        embedder,
        config: CRAGConfig = None,
        web_search_api: Callable = None,
    ):
        self.llm = llm_generate
        self.vector_store = vector_store
        self.embedder = embedder
        self.config = config or CRAGConfig()
        self.web_search = web_search_api
    
    def run(self, query: str) -> Dict:
        # 1. Retrieve inicial
        docs = self._retrieve(query)
        
        # 2. Avaliar relevância (lightweight)
        eval_results = self._evaluate_relevance(query, docs)
        
        # 3. Filtrar docs bons
        good_docs = [d for d, score in zip(docs, eval_results) 
                     if score >= self.config.relevance_threshold]
        
        # 4. Se insuficiente, ação corretiva
        if len(good_docs) < 2:
            good_docs = self._corrective_action(query, docs, eval_results, good_docs)
        
        # 5. Gerar resposta
        answer = self._generate_answer(query, good_docs)
        
        return {
            'answer': answer,
            'initial_docs': len(docs),
            'good_docs': len(good_docs),
            'corrected': len(good_docs) != len(docs),
            'sources': good_docs,
        }
    
    def _retrieve(self, query: str) -> List[Dict]:
        q_emb = self.embedder.encode([query])[0]
        return self.vector_store.search(q_emb[None, :], k=10)[0]
    
    def _evaluate_relevance(self, query: str, docs: List[Dict]) -> List[float]:
        """Lightweight evaluator: LLM com few-shot ou classifier treinado"""
        scores = []
        for doc in docs:
            prompt = f"""Query: {query}
Document: {doc['content'][:500]}

Rate relevance 0-1 (1 = directly answers query):
Score:"""
            try:
                resp = self.llm(prompt, temperature=0, max_tokens=10)
            except TypeError:
                resp = self.llm(prompt, temperature=0)
            try:
                score = float(resp.strip())
                scores.append(max(0, min(1, score)))
            except:
                scores.append(0.5)
        return scores
    
    def _corrective_action(
        self, query: str, docs: List[Dict], scores: List[float], good_docs: List[Dict]
    ) -> List[Dict]:
        """Ação corretiva: rewrite query + web search"""
        
        failed_aspects = self._identify_gaps(query, docs, scores)
        
        for attempt in range(self.config.max_rewrite_attempts):
            rewrite_prompt = f"""Original query: {query}
Failed aspects: {failed_aspects}
Current docs found: {len(docs)} (only {len(good_docs)} relevant)

Rewrite the query to find better information:
New query:"""
            new_query = self.llm(rewrite_prompt, temperature=0.3).strip()
            
            new_docs = self._retrieve(new_query)
            new_scores = self._evaluate_relevance(new_query, new_docs)
            new_good = [d for d, s in zip(new_docs, new_scores) if s >= self.config.relevance_threshold]
            
            good_docs.extend(new_good)
            
            if len(good_docs) >= 3:
                break
        
        # Web search fallback
        if self.config.web_search_fallback and self.web_search and len(good_docs) < 2:
            web_results = self.web_search(query, self.config.web_search_top_k)
            for wr in web_results:
                wr['source'] = 'web'
            good_docs.extend(web_results)
        
        return good_docs[:5]
    
    def _identify_gaps(self, query: str, docs: List[Dict], scores: List[float]) -> str:
        prompt = f"""Query: {query}
Retrieved docs relevance: {list(zip([d['id'] for d in docs], scores))}

What information is missing or poorly covered? Be specific:
Missing aspects:"""
        return self.llm(prompt, temperature=0.3).strip()
    
    def _generate_answer(self, query: str, docs: List[Dict]) -> str:
        if not docs:
            return "I don't have sufficient information to answer this question."
        
        context = "\n".join([f"[Source {i+1}] {d['content']}" for i, d in enumerate(docs)])
        
        prompt = f"""Answer using ONLY the provided sources. Cite as [Source X].

Query: {query}
Context:
{context}

Answer:"""
        return self.llm(prompt, temperature=0.1)
