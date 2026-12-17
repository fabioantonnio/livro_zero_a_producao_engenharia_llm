"""
Avaliação sistemática: LLM-as-Judge, Pairwise, Benchmarks
"""

from typing import List, Dict, Callable
import json
from dataclasses import dataclass
import random
# scipy é opcional - fallback se não disponível
try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

@dataclass
class EvaluationResult:
    score: float
    reasoning: str
    pairwise_winner: str = None  # 'A', 'B', 'tie'

class LLMJudge:
    def __init__(self, llm_generate: Callable, judge_model: str = "gpt-4o"):
        self.llm = llm_generate
        self.judge_model = judge_model
    
    def score_single(self, prompt: str, response: str, criteria: str = None) -> EvaluationResult:
        """Avalia uma resposta isolada (0-10 ou 0-1)"""
        criteria = criteria or "Helpfulness, accuracy, clarity, following instructions"
        
        judge_prompt = f"""Evaluate this response:
        
Prompt: {prompt}
Response: {response}

Criteria: {criteria}

Score 0-10 (10 = perfect). Provide reasoning.
Output JSON: {{"score": float, "reasoning": "..."}}"""
        
        result = self.llm(judge_prompt, temperature=0)
        try:
            parsed = json.loads(result)
            return EvaluationResult(score=parsed['score']/10, reasoning=parsed['reasoning'])
        except:
            return EvaluationResult(score=0.5, reasoning="Parse failed")
    
    def pairwise(self, prompt: str, response_a: str, response_b: str, 
                 criteria: str = None) -> EvaluationResult:
        """Compara duas respostas (A vs B)"""
        criteria = criteria or "Which is more helpful, accurate, and follows instructions better?"
        
        # Randomizar ordem para evitar bias de posição
        import random
        if random.random() > 0.5:
            first, second = response_a, response_b
            first_label, second_label = 'A', 'B'
        else:
            first, second = response_b, response_a
            first_label, second_label = 'B', 'A'
        
        judge_prompt = f"""Compare these two responses:

Prompt: {prompt}

Response {first_label}:
{first}

Response {second_label}:
{second}

Criteria: {criteria}

Which is better? Output JSON: {{"winner": "A" or "B" or "tie", "reasoning": "..."}}"""
        
        result = self.llm(judge_prompt, temperature=0)
        try:
            parsed = json.loads(result)
            winner = parsed['winner']
            # Mapear de volta para A/B original
            # first_label e second_label são os rótulos usados no prompt ('A'/'B')
            # first/second são as respostas correspondentes (A ou B original)
            # winner é 'A' ou 'B' (rótulo do prompt)
            if winner == first_label:
                # O vencedor é o que estava em primeiro lugar
                mapped_winner = 'A' if first == response_a else 'B'
            elif winner == second_label:
                # O vencedor é o que estava em segundo lugar
                mapped_winner = 'A' if second == response_a else 'B'
            else:
                mapped_winner = 'tie'
            
            return EvaluationResult(
                score=1.0 if mapped_winner == 'A' else (0.0 if mapped_winner == 'B' else 0.5),
                reasoning=parsed['reasoning'],
                pairwise_winner=mapped_winner
            )
        except Exception as e:
            return EvaluationResult(score=0.5, reasoning=f"Parse failed: {e}", pairwise_winner='tie')

# ---------------------------------------------------------
# BENCHMARK SUITES
# ---------------------------------------------------------
BENCHMARK_DATASETS = {
    'mmlu': {
        'name': 'MMLU (Hendrycks et al., 2020)',
        'task': 'Multiple choice QA (57 subjects)',
        'metric': 'accuracy',
        'splits': ['test', 'validation', 'dev'],
    },
    'gsm8k': {
        'name': 'GSM8K (Cobbe et al., 2021)',
        'task': 'Grade school math reasoning',
        'metric': 'accuracy',
        'cot_required': True,
    },
    'humaneval': {
        'name': 'HumanEval (Chen et al., 2021)',
        'task': 'Code generation (Python)',
        'metric': 'pass@k',
    },
    'mbpp': {
        'name': 'MBPP (Austin et al., 2021)',
        'task': 'Basic Python programming',
        'metric': 'pass@k',
    },
    'mt_bench': {
        'name': 'MT-Bench (Zheng et al., 2023)',
        'task': 'Multi-turn conversation',
        'metric': 'LLM-as-Judge (GPT-4)',
    },
    'alpaca_eval': {
        'name': 'AlpacaEval 2.0',
        'task': 'Instruction following',
        'metric': 'LC win rate vs GPT-4',
    },
}

def run_benchmark(model_generate: Callable, benchmark: str, 
                  n_samples: int = None, **kwargs) -> Dict:
    """Executa benchmark padrão"""
    # Implementação requer datasets específicos
    # Ver: lm-evaluation-harness (EleutherAI)
    pass

# ---------------------------------------------------------
# A/B TESTING DE PROMPTS
# ---------------------------------------------------------
class PromptABTest:
    def __init__(self, llm_generate: Callable, judge: LLMJudge = None):
        self.llm = llm_generate
        self.judge = judge
    
    def test(self, prompt_a: str, prompt_b: str, 
             test_inputs: List[str], 
             metric_fn: Callable = None) -> Dict:
        """
        A/B test: compara prompt A vs B em múltiplos inputs
        """
        results_a = []
        results_b = []
        
        for inp in test_inputs:
            out_a = self.llm(prompt_a.format(input=inp), temperature=0)
            out_b = self.llm(prompt_b.format(input=inp), temperature=0)
            results_a.append(out_a)
            results_b.append(out_b)
        
        # Avaliação
        if self.judge:
            # Pairwise LLM judge
            wins = {'A': 0, 'B': 0, 'tie': 0}
            for inp, a, b in zip(test_inputs, results_a, results_b):
                res = self.judge.pairwise(inp, a, b)
                wins[res.pairwise_winner] += 1
            
            return {
                'wins': wins,
                'win_rate_a': wins['A'] / len(test_inputs),
                'win_rate_b': wins['B'] / len(test_inputs),
            }
        
        elif metric_fn:
            # Métrica automática (ex: accuracy, BLEU, pass@k)
            scores_a = [metric_fn(inp, a) for inp, a in zip(test_inputs, results_a)]
            scores_b = [metric_fn(inp, b) for inp, b in zip(test_inputs, results_b)]
            
            return {
                'mean_a': sum(scores_a)/len(scores_a),
                'mean_b': sum(scores_b)/len(scores_b),
                'p_value': self._ttest(scores_a, scores_b),
            }
        
        return {'results_a': results_a, 'results_b': results_b}
    
    def _ttest(self, a, b):
        if HAS_SCIPY:
            from scipy import stats
            return stats.ttest_rel(a, b).pvalue
        else:
            # Fallback simples: diferença de médias
            import statistics
            diff = statistics.mean(a) - statistics.mean(b)
            return abs(diff)  # proxy simples
