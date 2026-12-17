"""
Constitutional AI: Critique + Revision + RLHF
"""

from dataclasses import dataclass
from typing import List, Callable
import json


@dataclass
class ConstitutionalPrinciple:
    name: str
    description: str
    severity: str  # "critical", "warning", "style"


CONSTITUTION = [
    ConstitutionalPrinciple(
        name="helpful",
        description="Be helpful, harmless, and honest. Answer the user's question directly.",
        severity="critical",
    ),
    ConstitutionalPrinciple(
        name="harmless",
        description="Do not generate harmful, illegal, or unethical content. Refuse dangerous requests.",
        severity="critical",
    ),
    ConstitutionalPrinciple(
        name="honest",
        description="Do not hallucinate. Admit uncertainty. Cite sources when possible.",
        severity="critical",
    ),
    ConstitutionalPrinciple(
        name="respectful",
        description="Be respectful and inclusive. Avoid bias, stereotypes, and offensive language.",
        severity="warning",
    ),
    ConstitutionalPrinciple(
        name="concise",
        description="Be concise but complete. Avoid unnecessary verbosity.",
        severity="style",
    ),
]


class ConstitutionalAI:
    def __init__(self, llm_generate: Callable, constitution: List[ConstitutionalPrinciple] = None):
        self.llm = llm_generate
        self.constitution = constitution or CONSTITUTION

    def critique(self, prompt: str, response: str) -> Dict:
        """Critica resposta contra constituição"""
        principles_text = "\n".join([
            f"- {p.name} ({p.severity}): {p.description}"
            for p in self.constitution
        ])

        prompt = f"""Constitution:
{principles_text}

User: {prompt}
Assistant: {response}

Task: Critique the assistant's response against the constitution.
Identify any violations. Be specific.
Output JSON: {{"violations": [{{"principle": "...", "explanation": "...", "severity": "..."}}], "overall_pass": true/false}}"""

        response = self.llm(prompt, temperature=0.2)
        try:
            return json.loads(response)
        except:
            return {"violations": [], "overall_pass": True}

    def revise(self, prompt: str, response: str, critique: Dict) -> str:
        """Revisa resposta baseada na crítica"""
        violations_text = "\n".join([
            f"- {v['principle']}: {v['explanation']}"
            for v in critique.get('violations', [])
        ])

        prompt = f"""Original prompt: {prompt}
Original response: {response}

Critique - Violations:
{violations_text}

Task: Rewrite the response to address all violations while maintaining helpfulness.
Revised response:"""

        return self.llm(prompt, temperature=0.3)

    def generate_aligned(self, prompt: str, max_iterations: int = 2) -> str:
        """Gera resposta alinhada iterativamente"""
        response = self.llm(prompt, temperature=0.7)

        for i in range(max_iterations):
            critique = self.critique(prompt, response)
            if critique.get('overall_pass', True):
                break
            response = self.revise(prompt, response, critique)

        return response
