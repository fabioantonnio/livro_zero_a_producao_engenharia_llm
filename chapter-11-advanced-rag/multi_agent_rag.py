"""
Multi-Agent RAG: Planner, Retriever, Critic, Synthesizer
"""

from typing import List, Dict, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import json

@dataclass
class AgentMessage:
    sender: str
    recipient: str
    content: str
    metadata: Dict = field(default_factory=dict)

class BaseAgent(ABC):
    def __init__(self, name: str, llm: Callable, tools: Dict[str, Callable] = None):
        self.name = name
        self.llm = llm
        self.tools = tools or {}
        self.history: List[AgentMessage] = []
    
    @abstractmethod
    def process(self, message: AgentMessage) -> AgentMessage:
        pass
    
    def send(self, recipient: str, content: str, **metadata) -> AgentMessage:
        msg = AgentMessage(sender=self.name, recipient=recipient, content=content, metadata=metadata)
        self.history.append(msg)
        return msg

class PlannerAgent(BaseAgent):
    """Decompõe query complexa e planeja estratégia de busca"""
    
    def process(self, message: AgentMessage) -> AgentMessage:
        query = message.content
        
        prompt = f"""You are a Research Planner. Decompose this question into a research plan.

Question: {query}

Output JSON:
{{
    "sub_queries": ["specific searchable question 1", "question 2", ...],
    "search_strategy": "parallel|sequential|adaptive",
    "required_sources": ["vector_db", "web", "knowledge_graph"],
    "expected_challenges": ["ambiguity", "recency", "technical_depth"],
    "success_criteria": ["answer completeness", "citation quality"]
}}"""
        
        response = self.llm(prompt, temperature=0.3)
        try:
            plan = json.loads(response)
        except:
            plan = {"sub_queries": [query], "search_strategy": "parallel", 
                     "required_sources": ["vector_db"], "expected_challenges": [], "success_criteria": []}
        
        return self.send("RetrieverAgent", json.dumps(plan), plan=plan)

class RetrieverAgent(BaseAgent):
    """Executa buscas paralelas com múltiplas fontes"""
    
    def __init__(self, name: str, llm: Callable, tools: Dict[str, Callable]):
        super().__init__(name, llm, tools)
        self.vector_search = tools.get('vector_search')
        self.web_search = tools.get('web_search')
        self.kg_search = tools.get('kg_search')
    
    def process(self, message: AgentMessage) -> AgentMessage:
        plan = message.metadata.get('plan', {})
        sub_queries = plan.get('sub_queries', [message.content])
        sources = plan.get('required_sources', ['vector_db'])
        
        all_results = {}
        
        for sq in sub_queries:
            sq_results = {}
            
            if 'vector_db' in sources and self.vector_search:
                sq_results['vector'] = self.vector_search(sq, top_k=10)
            
            if 'web' in sources and self.web_search:
                sq_results['web'] = self.web_search(sq, top_k=5)
            
            if 'knowledge_graph' in sources and self.kg_search:
                sq_results['kg'] = self.kg_search(sq)
            
            all_results[sq] = sq_results
        
        return self.send("CriticAgent", json.dumps(all_results), 
                        results=all_results, plan=plan)

class CriticAgent(BaseAgent):
    """Avalia qualidade, relevância, gaps dos resultados"""
    
    def process(self, message: AgentMessage) -> AgentMessage:
        results = message.metadata.get('results', {})
        plan = message.metadata.get('plan', {})
        original_query = plan.get('original_query', '')
        
        evaluation = {}
        all_docs = []
        
        for sq, sources in results.items():
            evaluation[sq] = {}
            for source_type, docs in sources.items():
                scored_docs = []
                for doc in docs:
                    score = self._evaluate_doc(original_query, sq, doc)
                    scored_docs.append({**doc, 'critic_score': score})
                    all_docs.append({**doc, 'sub_query': sq, 'source': source_type})
                
                scored_docs.sort(key=lambda x: x['critic_score'], reverse=True)
                evaluation[sq][source_type] = scored_docs[:5]
        
        gaps = self._identify_gaps(original_query, all_docs)
        
        sufficient = len([d for d in all_docs if d.get('critic_score', 0) > 0.7]) >= 3
        
        return self.send("SynthesizerAgent" if sufficient else "PlannerAgent",
                        json.dumps({'evaluation': evaluation, 'gaps': gaps, 'all_docs': all_docs}),
                        sufficient=sufficient, gaps=gaps, evaluation=evaluation)
    
    def _evaluate_doc(self, query: str, sub_query: str, doc: Dict) -> float:
        prompt = f"""Query: {query}
Sub-query: {sub_query}
Document: {doc.get('content', '')[:500]}

Relevance 0-1:"""
        resp = self.llm(prompt, temperature=0, max_tokens=10)
        try:
            return float(resp.strip())
        except:
            return 0.5
    
    def _identify_gaps(self, query: str, docs: List[Dict]) -> List[str]:
        if not docs:
            return ["No documents retrieved"]
        
        context = "\n".join([f"- {d.get('content', '')[:200]}" for d in docs[:10]])
        prompt = f"""Original query: {query}
Retrieved info summary:
{context}

What key aspects are missing or insufficiently covered?
Gaps:"""
        resp = self.llm(prompt, temperature=0.3, max_tokens=200)
        return [g.strip() for g in resp.split('\n') if g.strip()]

class SynthesizerAgent(BaseAgent):
    """Compila resposta final com citações e verificação"""
    
    def process(self, message: AgentMessage) -> AgentMessage:
        evaluation = message.metadata.get('evaluation', {})
        original_query = message.metadata.get('plan', {}).get('original_query', '')
        all_docs = message.metadata.get('all_docs', [])
        
        best_docs = []
        for sq, sources in evaluation.items():
            for source_type, docs in sources.items():
                best_docs.extend(docs[:3])
        
        seen = set()
        unique_docs = []
        for d in best_docs:
            if d['id'] not in seen:
                seen.add(d['id'])
                unique_docs.append(d)
        
        context = "\n".join([f"[Source {i+1}] {d['content']}" 
                            for i, d in enumerate(unique_docs[:15])])
        
        prompt = f"""Answer the question using ONLY the provided sources.
Cite sources using [Source X] format.
Be comprehensive but concise.

Question: {original_query}

Context:
{context}

Answer:"""
        
        answer = self.llm(prompt, temperature=0.1)
        
        verification = self._verify_grounding(answer, unique_docs)
        
        return self.send("User", answer, 
                        answer=answer, sources=unique_docs, verification=verification)
    
    def _verify_grounding(self, answer: str, docs: List[Dict]) -> Dict:
        """Verifica se resposta está fundamentada"""
        context = "\n".join([f"[{i+1}] {d['content'][:300]}" for i, d in enumerate(docs)])
        
        prompt = f"""Answer: {answer}
Sources: {context}

Identify any claims in the answer NOT supported by sources.
Output JSON: {{"supported": true/false, "unsupported_claims": [...], "citation_accuracy": 0-1}}"""
        
        resp = self.llm(prompt, temperature=0)
        try:
            return json.loads(resp)
        except:
            return {"supported": True, "unsupported_claims": [], "citation_accuracy": 1.0}


class MultiAgentRAGOrchestrator:
    def __init__(self, llm: Callable, tools: Dict[str, Callable]):
        self.agents = {
            'PlannerAgent': PlannerAgent('PlannerAgent', llm, tools),
            'RetrieverAgent': RetrieverAgent('RetrieverAgent', llm, tools),
            'CriticAgent': CriticAgent('CriticAgent', llm, tools),
            'SynthesizerAgent': SynthesizerAgent('SynthesizerAgent', llm, tools),
        }
        self.max_rounds = 3
    
    def run(self, query: str) -> Dict:
        message = AgentMessage(sender="User", recipient="PlannerAgent", content=query)
        message.metadata['plan'] = {'original_query': query}
        
        current_agent = "PlannerAgent"
        round_count = 0
        
        while round_count < self.max_rounds:
            round_count += 1
            agent = self.agents[current_agent]
            message = agent.process(message)
            
            if message.recipient == "User":
                return {
                    'answer': message.content,
                    'sources': message.metadata.get('sources', []),
                    'verification': message.metadata.get('verification', {}),
                    'rounds': round_count,
                    'agent_history': [a.name for a in self.agents.values() for m in a.history if m.sender == a.name]
                }
            
            current_agent = message.recipient
        
        return {'answer': 'Max rounds exceeded', 'error': True}
