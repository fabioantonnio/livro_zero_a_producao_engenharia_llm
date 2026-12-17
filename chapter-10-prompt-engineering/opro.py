"""
OPRO (Optimization by PROmpting): LLM otimiza seus próprios prompts
Nota: Paper original usa um único LLM para ambos papéis; aqui permitimos dois para flexibilidade
"""

from typing import List, Tuple, Callable
import random

class OPROOptimizer:
    def __init__(self, llm_generate: Callable, meta_llm: Callable = None):
        self.llm = llm_generate
        self.meta_llm = meta_llm or llm_generate  # LLM que propõe prompts
    
    def optimize(
        self,
        task_description: str,
        train_examples: List[Dict],
        eval_fn: Callable,
        n_iterations: int = 10,
        candidates_per_iter: int = 8,
    ) -> Dict:
        """
        OPRO loop:
        1. Meta-LLM propõe prompts candidatos baseados no histórico
        2. Avalia cada candidato no treino
        3. Atualiza histórico com melhores
        4. Repete
        """
        history = []  # [(prompt, score)]
        
        # Prompt inicial simples
        base_prompt = f"Task: {task_description}\n\nInput: {{input}}\nOutput:"
        history.append((base_prompt, self._evaluate_prompt(base_prompt, train_examples, eval_fn)))
        
        for iteration in range(n_iterations):
            # Meta-prompt para gerar novos candidatos
            meta_prompt = self._build_meta_prompt(task_description, history)
            
            candidates = []
            for _ in range(candidates_per_iter):
                new_prompt = self.meta_llm(meta_prompt, temperature=1.0)
                candidates.append(new_prompt.strip())
            
            # Avaliar candidatos
            for prompt in candidates:
                score = self._evaluate_prompt(prompt, train_examples, eval_fn)
                history.append((prompt, score))
            
            # Manter top-k
            history.sort(key=lambda x: x[1], reverse=True)
            history = history[:20]
            
            best_score = history[0][1]
            print(f"Iteration {iteration}: best={best_score:.4f}")
        
        return {'best_prompt': history[0][0], 'best_score': history[0][1], 'history': history}
    
    def _build_meta_prompt(self, task: str, history: List[Tuple[str, float]]) -> str:
        prompt = f"""I'm trying to write a prompt for this task:
{task}

Here are previous prompts and their scores (higher is better):
"""
        for i, (p, s) in enumerate(sorted(history, key=lambda x: x[1], reverse=True)[:10]):
            prompt += f"\nPrompt {i+1} (score: {s:.3f}):\n{p}\n"
        
        prompt += "\n\nGenerate a new prompt that will achieve a higher score. Be creative. Output only the new prompt:"
        return prompt
    
    def _evaluate_prompt(self, prompt: str, examples: List[Dict], eval_fn: Callable) -> float:
        scores = []
        for ex in examples:
            full_prompt = prompt.format(input=ex['input'])
            pred = self.llm(full_prompt, temperature=0)
            scores.append(eval_fn(ex['output'], pred))
        return sum(scores) / len(scores)

# ---------------------------------------------------------
# EXEMPLO DE USO
# ---------------------------------------------------------
def run_opro_example():
    # Exemplo: otimizar prompt para classificação de sentimento
    task = "Classify sentiment as positive, negative, or neutral."
    
    train_data = [
        {"input": "I love this product!", "output": "positive"},
        {"input": "This is terrible.", "output": "negative"},
        {"input": "It's okay, nothing special.", "output": "neutral"},
        # ...
    ]
    
    def eval_fn(gold, pred):
        return 1.0 if gold.lower() in pred.lower() else 0.0
    
    # Requer dois LLMs (um para gerar, um para meta)
    # optimizer = OPROOptimizer(llm_generate, meta_llm)
    # result = optimizer.optimize(task, train_data, eval_fn, n_iterations=5)
    pass
