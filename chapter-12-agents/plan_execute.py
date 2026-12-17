"""
Plan-and-Execute: Planner cria plano → Executor executa passo a passo → Replanning se necessário
"""

from typing import List, Dict, Any, Callable
from dataclasses import dataclass
from enum import Enum


class StepStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    id: str
    description: str
    tool: str
    args: Dict
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str = None

    def __post_init__(self):
        # Converter string (ex: do JSON) para StepStatus Enum
        if isinstance(self.status, str):
            try:
                self.status = StepStatus(self.status)
            except ValueError:
                self.status = StepStatus.PENDING


class PlanAndExecuteAgent:
    def __init__(self, llm_generate: Callable, tools: ToolRegistry, max_replans: int = 3):
        self.llm = llm_generate
        self.tools = tools
        self.max_replans = max_replans

    def run(self, question: str) -> Dict:
        # 1. Planner: criar plano inicial
        plan = self._create_plan(question)

        replans = 0
        while replans <= self.max_replans:
            # 2. Executor: executar passos
            results = self._execute_plan(plan)

            # 3. Verificar se concluído
            if all(s.status == StepStatus.COMPLETED for s in plan):
                return self._synthesize_answer(question, plan)

            # 4. Replanning se houver falhas
            failed_steps = [s for s in plan if s.status == StepStatus.FAILED]
            if not failed_steps:
                break

            plan = self._replan(question, plan, failed_steps)
            replans += 1

        return {'answer': 'Max replans reached', 'plan': plan}

    def _create_plan(self, question: str) -> List[PlanStep]:
        prompt = f"""Create a step-by-step plan to answer this question.

Question: {question}

Available tools: {[t.name for t in self.tools.tools.values()]}

Output JSON:
{{
    "steps": [
        {{"id": "1", "description": "step description", "tool": "tool_name", "args": {{}}}},
        ...
    ]
}}"""
        response = self.llm(prompt, temperature=0.3)
        import json
        try:
            plan_data = json.loads(response)
        except json.JSONDecodeError:
            # Fallback: criar um passo simples com a pergunta original
            return [PlanStep(id="1", description=question, tool="", args={}, status=StepStatus.PENDING)]
        return [PlanStep(**s) for s in plan_data['steps']]

    def _execute_plan(self, plan: List[PlanStep]) -> List[Any]:
        for step in plan:
            if step.status != StepStatus.PENDING:
                continue

            step.status = StepStatus.IN_PROGRESS
            try:
                tool = self.tools.get(step.tool)
                step.result = tool.execute(**step.args)
                step.status = StepStatus.COMPLETED
            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)
        return [s.result for s in plan]

    def _replan(self, question: str, plan: List[PlanStep], failed: List[PlanStep]) -> List[PlanStep]:
        # Manter passos completados, replanar falhas
        completed = [s for s in plan if s.status == StepStatus.COMPLETED]

        prompt = f"""Original question: {question}
Completed steps: {[f"{s.id}: {s.description} -> {s.result}" for s in completed]}
Failed steps: {[f"{s.id}: {s.description} (error: {s.error})" for s in failed]}

Create revised plan for remaining work. Reuse completed results.
Output JSON with new steps."""

        response = self.llm(prompt, temperature=0.3)
        import json
        new_plan_data = json.loads(response)
        new_steps = [PlanStep(**s) for s in new_plan_data['steps']]
        return completed + new_steps

    def _synthesize_answer(self, question: str, plan: List[PlanStep]) -> Dict:
        context = "\n".join([f"Step {s.id}: {s.description}\nResult: {s.result}" for s in plan])

        prompt = f"""Question: {question}
Execution log:
{context}

Final answer:"""

        answer = self.llm(prompt, temperature=0.1)
        return {'answer': answer, 'plan': plan}
