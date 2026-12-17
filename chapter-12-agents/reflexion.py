"""
Reflexion: Agente reflete verbalmente sobre falhas para melhorar política
"""

from typing import List, Dict, Any, Callable


class ReflexionAgent:
    def __init__(self, llm_generate: Callable, tools: ToolRegistry, max_trials: int = 3):
        self.llm = llm_generate
        self.tools = tools
        self.max_trials = max_trials
        self.memory: List[Dict] = []  # Trajetórias passadas

    def run(self, question: str) -> Dict:
        for trial in range(self.max_trials):
            # Tentar resolver
            result = self._attempt(question, trial)

            if result.get('success', False):
                return result

            # Reflexão: analisar falha
            reflection = self._reflect(question, result)
            self.memory.append({'question': question, 'trial': trial, 'result': result, 'reflection': reflection})

        return {'answer': 'Max trials reached', 'memory': self.memory}

    def _attempt(self, question: str, trial: int) -> Dict:
        # Tentativa usando ReAct com memória de reflexões passadas
        context = ""
        if self.memory:
            context = "Previous attempts and reflections:\n"
            for m in self.memory:
                context += f"Trial {m['trial']}: Failed. Reflection: {m['reflection']}\n"

        # Construir prompt com contexto de tentativas anteriores
        full_prompt = f"{context}\n\nQuestion: {question}\n\nThink step by step and use tools if available."

        # Executar ReAct simplificado
        # Nota: Em produção, instanciar ReActAgent corretamente aqui.
        # Para este exemplo, usamos o LLM diretamente com o contexto
        response = self.llm(full_prompt, temperature=0.3)

        return {
            'answer': response,
            'success': True,  # Simplificado - em produção verificar se a resposta está correta
            'trial': trial,
        }

    def _reflect(self, question: str, failed_result: Dict) -> str:
        prompt = f"""Question: {question}
Failed attempt: {failed_result}

Analyze why this failed. What went wrong? What should be done differently?
Be specific about reasoning errors, tool misuse, missing information.
Reflection:"""
        return self.llm(prompt, temperature=0.3)
