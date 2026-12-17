"""
Técnicas avançadas de reasoning: CoT, Self-Consistency, ToT, GoT
"""

from typing import List, Dict, Callable
import random
import json

# ---------------------------------------------------------
# 1. ZERO-SHOT CoT (Kojima et al., 2022)
# ---------------------------------------------------------
ZERO_SHOT_COT = "Let's think step by step."

# ---------------------------------------------------------
# 2. FEW-SHOT CoT (Wei et al., 2022)
# ---------------------------------------------------------
FEW_SHOT_COT_EXAMPLES = [
    {
        "input": "Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. How many does he have now?",
        "output": "Roger starts with 5 balls. He buys 2 cans of 3 balls each = 6 balls. 5 + 6 = 11. Answer: 11"
    },
    {
        "input": "A train travels 60 mph for 2.5 hours. How far does it go?",
        "output": "Distance = speed × time = 60 × 2.5 = 150 miles. Answer: 150"
    }
]

# ---------------------------------------------------------
# 3. SELF-CONSISTENCY (Wang et al., 2022)
# ---------------------------------------------------------
def self_consistency(
    llm_generate: Callable,
    prompt: str,
    n_samples: int = 10,
    temperature: float = 0.7,
    extract_answer: Callable = None
) -> Dict:
    """
    Gera n respostas com temperature > 0, vota na resposta majoritária
    
    Args:
        llm_generate: Function(str, temperature) -> str
        prompt: Input prompt
        n_samples: Number of samples to generate
        temperature: Sampling temperature
        extract_answer: Optional function to extract answer from response
    """
    responses = []
    for _ in range(n_samples):
        resp = llm_generate(prompt, temperature=temperature)
        if extract_answer:
            ans = extract_answer(resp)
        else:
            ans = resp.strip()
        responses.append(ans)
    
    # Votação majoritária
    from collections import Counter
    votes = Counter(responses)
    majority_answer, count = votes.most_common(1)[0]
    confidence = count / n_samples
    
    return {
        'answer': majority_answer,
        'confidence': confidence,
        'distribution': dict(votes),
        'all_responses': responses,
    }

# ---------------------------------------------------------
# 4. TREE-OF-THOUGHT (ToT) (Yao et al., 2023)
# ---------------------------------------------------------
class TreeOfThought:
    """
    ToT: Busca em árvore de pensamentos com avaliação
    Versão educacional simplificada - versão completa requer prompt estruturado
    """
    def __init__(self, llm_generate: Callable, evaluate: Callable, 
                 branch_factor: int = 3, max_depth: int = 3):
        self.llm = llm_generate
        self.evaluate = evaluate  # Retorna score 0-1
        self.b = branch_factor
        self.max_depth = max_depth
    
    def _generate_options(self, prompt: str, n: int, temperature: float = 0.7) -> List[str]:
        """Gera n opções - implementação simplificada via loop"""
        options = []
        for _ in range(n):
            resp = self.llm(prompt, temperature=0.7)
            options.append(resp.strip())
        return options
    
    def solve(self, problem: str) -> Dict:
        # Estado inicial
        root = {'thought': problem, 'score': 1.0, 'path': []}
        
        # BFS com poda
        current_level = [root]
        
        for depth in range(self.max_depth):
            next_level = []
            for node in current_level:
                # Gerar b próximos pensamentos
                prompt = f"{node['thought']}\n\nNext step (generate {self.b} options):"
                options = self._generate_options(prompt, self.b)
                
                for opt in options:
                    score = self.evaluate(opt)
                    next_level.append({
                        'thought': opt,
                        'score': score,
                        'path': node['path'] + [opt]
                    })
            
            # Podar: manter top-b por score
            next_level.sort(key=lambda x: x['score'], reverse=True)
            current_level = next_level[:self.b]
        
        # Melhor caminho
        best = max(current_level, key=lambda x: x['score'])
        return {
            'solution': best['thought'],
            'path': best['path'],
            'score': best['score']
        }

# ---------------------------------------------------------
# 5. GRAPH-OF-THOUGHT (GoT) (Besta et al., 2023)
# ---------------------------------------------------------
class GraphOfThought:
    """
    GoT: Grafo de pensamentos com agregação, refinamento, feedback loops
    """
    def __init__(self, llm_generate: Callable):
        self.llm = llm_generate
        self.graph = {}  # node_id -> {content, score, edges}
    
    def add_node(self, content: str, score: float = 0.0) -> str:
        import uuid
        node_id = str(uuid.uuid4())[:8]
        self.graph[node_id] = {'content': content, 'score': score, 'edges': []}
        return node_id
    
    def add_edge(self, from_id: str, to_id: str, edge_type: str = 'next'):
        self.graph[from_id]['edges'].append({'to': to_id, 'type': edge_type})
    
    def aggregate(self, node_ids: List[str], prompt: str) -> str:
        """Combina múltiplos pensamentos"""
        thoughts = "\n".join([f"Thought {i}: {self.graph[nid]['content']}" 
                             for i, nid in enumerate(node_ids)])
        return self.llm(f"{prompt}\n\nThoughts:\n{thoughts}\n\nAggregated:")
    
    def refine(self, node_id: str, feedback: str) -> str:
        """Refina pensamento baseado em feedback"""
        content = self.graph[node_id]['content']
        return self.llm(f"Thought: {content}\nFeedback: {feedback}\n\nRefined:")
    
    def solve(self, problem: str, iterations: int = 5) -> str:
        # Implementação simplificada
        initial = self.add_node(problem)
        current = [initial]
        
        for _ in range(iterations):
            next_nodes = []
            for nid in current:
                # Gerar
                gen = self.llm(f"Expand: {self.graph[nid]['content']}")
                gen_id = self.add_node(gen)
                self.add_edge(nid, gen_id, 'generate')
                
                # Avaliar
                score = self.llm(f"Score 0-1: {gen}")
                # Extrair numero do texto do LLM (pode retornar "0.8", "Score: 0.8", etc.)
                try:
                    score_val = float(score.strip())
                except (ValueError, TypeError):
                    # Fallback: tentar extrair numero com regex
                    import re
                    match = re.search(r'(\d*\.?\d+)', str(score))
                    score_val = float(match.group(1)) if match else 0.0
                self.graph[gen_id]['score'] = max(0.0, min(1.0, score_val))
                
                next_nodes.append(gen_id)
            
            # Agregar melhores
            best = max(next_nodes, key=lambda x: self.graph[x]['score'])
            agg = self.aggregate([best], "Synthesize best path")
            agg_id = self.add_node(agg)
            for n in next_nodes:
                self.add_edge(n, agg_id, 'aggregate')
            
            current = [agg_id]
        
        return self.graph[current[0]]['content']
