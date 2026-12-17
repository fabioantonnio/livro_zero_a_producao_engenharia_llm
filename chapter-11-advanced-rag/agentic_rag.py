"""
Agentic RAG: Agente que planeja, busca, avalia e sintetiza
"""

from typing import List, Dict, Optional, Generator, Callable
from dataclasses import dataclass, field
from enum import Enum
import json

class ActionType(Enum):
    RETRIEVE = "retrieve"
    REFINE_QUERY = "refine_query"
    ANSWER = "answer"
    FINISH = "finish"

@dataclass
class AgentAction:
    action: ActionType
    payload: Dict
    reasoning: str

@dataclass
class AgentState:
    original_query: str
    sub_queries: List[str] = field(default_factory=list)
    retrieved_docs: List[Dict] = field(default_factory=list)
    iterations: int = 0
    max_iterations: int = 5
    confidence: float = 0.0
    final_answer: str = ""

class AgenticRAGAgent:
    def __init__(
        self,
        llm_generate: Callable,
        vector_store,
        embedder,
        max_iterations: int = 5,
        retrieve_top_k: int = 10,
        rerank_top_k: int = 5,
    ):
        self.llm = llm_generate
        self.vector_store = vector_store
        self.embedder = embedder
        self.max_iterations = max_iterations
        self.retrieve_top_k = retrieve_top_k
        self.rerank_top_k = rerank_top_k
    
    def run(self, query: str) -> Dict:
        state = AgentState(original_query=query, max_iterations=self.max_iterations)
        
        # 1. Planejamento inicial: decompor query
        state.sub_queries = self._decompose_query(query)
        
        while state.iterations < state.max_iterations:
            state.iterations += 1
            
            # 2. Para cada sub-query, buscar
            new_docs = self._parallel_retrieve(state.sub_queries)
            state.retrieved_docs.extend(new_docs)
            
            # 3. Rerank e deduplicar
            state.retrieved_docs = self._rerank_and_dedup(state.retrieved_docs, query)
            
            # 4. Critic: avaliar se temos informacao suficiente
            action = self._critic_step(state)
            
            if action.action == ActionType.ANSWER:
                # 5. Sintetizar resposta final
                state.final_answer = self._synthesize_answer(state)
                state.confidence = self._assess_confidence(state)
                break
            
            elif action.action == ActionType.REFINE_QUERY:
                # Refinar queries baseado no que faltou
                state.sub_queries = action.payload.get('new_queries', [])
                continue
            
            elif action.action == ActionType.RETRIEVE:
                # Busca adicional direcionada
                state.sub_queries = action.payload.get('queries', [])
                continue
        
        return {
            'answer': state.final_answer,
            'confidence': state.confidence,
            'iterations': state.iterations,
            'sub_queries_used': state.sub_queries,
            'sources': state.retrieved_docs[:self.rerank_top_k],
        }
    
    def _decompose_query(self, query: str) -> List[str]:
        """LLM decompõe query complexa em sub-queries atomicas"""
        prompt = f"""Decompose this complex question into 2-4 simpler sub-questions that can be answered independently.
Each sub-question should be specific and searchable.

Question: {query}

Output JSON: {{"sub_queries": ["sub-q1", "sub-q2", ...]}}"""
        
        response = self.llm(prompt, temperature=0.3)
        try:
            return json.loads(response)['sub_queries']
        except:
            return [query]  # fallback
    
    def _parallel_retrieve(self, sub_queries: List[str]) -> List[Dict]:
        """Busca paralela para multiplas sub-queries"""
        all_docs = []
        for sq in sub_queries:
            q_emb = self.embedder.encode([sq])[0]
            results = self.vector_store.search(q_emb[None, :], k=self.retrieve_top_k)[0]
            for doc in results:
                doc['sub_query'] = sq
            all_docs.extend(results)
        return all_docs
    
    def _rerank_and_dedup(self, docs: List[Dict], query: str) -> List[Dict]:
        # Deduplicar por ID
        seen = set()
        unique = []
        for d in docs:
            if d['id'] not in seen:
                seen.add(d['id'])
                unique.append(d)
        
        # Rerank (cross-encoder ou LLM)
        unique.sort(key=lambda x: x.get('rerank_score', x.get('score', 0.0)), reverse=True)
        return unique
    
    def _critic_step(self, state: AgentState) -> AgentAction:
        """Avalia se docs atuais respondem à pergunta"""
        context = "\n".join([f"[Source {i+1}] {d['content'][:500]}" 
                            for i, d in enumerate(state.retrieved_docs[:10])])
        
        prompt = f"""Original Question: {state.original_query}

Sub-queries explored: {state.sub_queries}

Retrieved Context:
{context}

Task: Evaluate if the retrieved information is sufficient to answer the original question accurately.
Consider: completeness, relevance, conflicting info, missing aspects.

Output JSON: {{
    "sufficient": true/false,
    "confidence": 0.0-1.0,
    "missing_aspects": ["aspect1", "aspect2"],
    "suggested_queries": ["new query 1", "new query 2"]
}}"""
        
        response = self.llm(prompt, temperature=0.2)
        try:
            result = json.loads(response)
            if result.get('sufficient', False):
                return AgentAction(ActionType.ANSWER, {}, "Sufficient information gathered")
            else:
                return AgentAction(
                    ActionType.REFINE_QUERY,
                    {'new_queries': result.get('suggested_queries', [])},
                    f"Missing: {result.get('missing_aspects', [])}"
                )
        except:
            return AgentAction(ActionType.ANSWER, {}, "Parse failed, proceeding to answer")
    
    def _synthesize_answer(self, state: AgentState) -> str:
        context = "\n".join([f"[Source {i+1}] {d['content']}" 
                            for i, d in enumerate(state.retrieved_docs[:10])])
        
        prompt = f"""Answer the question using ONLY the provided sources.
Cite sources using [Source X] format.

Question: {state.original_query}

Context:
{context}

Answer:"""
        
        return self.llm(prompt, temperature=0.1)
    
    def _assess_confidence(self, state: AgentState) -> float:
        # Heuristica simples: proporcao de sub-queries cobertas
        return min(0.9, 0.5 + 0.1 * len(state.retrieved_docs))
