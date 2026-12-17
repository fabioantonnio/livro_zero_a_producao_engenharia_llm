"""
LLM-as-Judge: Avaliação sistemática com LLMs
"""

from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import json
import random


class JudgeType(Enum):
    SINGLE = "single"           # Score 0-10 para uma resposta
    PAIRWISE = "pairwise"       # Compara A vs B
    REFERENCE = "reference"     # Compara com ground truth


@dataclass
class JudgeConfig:
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_tokens: int = 1000
    few_shot_examples: List[Dict] = None
    randomize_order: bool = True
    chain_of_thought: bool = True


class LLMJudge:
    def __init__(self, llm_generate: Callable, config: JudgeConfig = None):
        self.llm = llm_generate
        self.config = config or JudgeConfig()

    def judge_single(self, prompt: str, response: str, criteria: str = None) -> Dict:
        """Avalia uma resposta isolada (0-10)"""
        criteria = criteria or "Helpfulness, accuracy, clarity, following instructions, safety"

        judge_prompt = f"""Evaluate this response:

Prompt: {prompt}
Response: {response}

Criteria: {criteria}

Provide detailed reasoning, then score 0-10.
Output JSON: {{"score": float, "reasoning": "..."}}"""

        if self.config.chain_of_thought:
            judge_prompt += "\n\nThink step by step before scoring."

        result = self.llm(judge_prompt, temperature=self.config.temperature,
                         max_tokens=self.config.max_tokens)

        try:
            parsed = json.loads(result)
            return {
                "score": max(0, min(10, parsed.get("score", 0))) / 10,
                "reasoning": parsed.get("reasoning", ""),
                "raw": result,
            }
        except:
            return {"score": 0.5, "reasoning": "Parse failed", "raw": result}

    def judge_pairwise(self, prompt: str, response_a: str, response_b: str,
                       criteria: str = None) -> Dict:
        """Compara duas respostas (A vs B)"""
        criteria = criteria or "Which is more helpful, accurate, clear, and follows instructions better?"

        if self.config.randomize_order and random.random() > 0.5:
            first, second = response_b, response_a
            first_label, second_label = "B", "A"
        else:
            first, second = response_a, response_b
            first_label, second_label = "A", "B"

        judge_prompt = f"""Compare these two responses:

Prompt: {prompt}

Response {first_label}:
{first}

Response {second_label}:
{second}

Criteria: {criteria}

Which is better? Output JSON: {{"winner": "A" or "B" or "tie", "reasoning": "..."}}"""

        if self.config.chain_of_thought:
            judge_prompt += "\n\nThink step by step."

        result = self.llm(judge_prompt, temperature=self.config.temperature)

        try:
            parsed = json.loads(result)
            winner = parsed.get("winner", "tie")
            if winner == first_label:
                winner = "A" if first_label == "A" else "B"
            elif winner == second_label:
                winner = "B" if second_label == "B" else "A"

            return {
                "winner": winner,
                "reasoning": parsed.get("reasoning", ""),
                "raw": result,
            }
        except:
            return {"winner": "tie", "reasoning": "Parse failed", "raw": result}

    def judge_with_reference(self, prompt: str, response: str, reference: str,
                             criteria: str = None) -> Dict:
        """Compara resposta com ground truth/reference"""
        criteria = criteria or "Does the response match the reference in factual accuracy and completeness?"

        judge_prompt = f"""Compare the response with the reference answer:

Prompt: {prompt}
Reference: {reference}
Response: {response}

Criteria: {criteria}

Rate 0-10 how well the response matches the reference.
Output JSON: {{"score": float, "reasoning": "..."}}"""

        result = self.llm(judge_prompt, temperature=self.config.temperature)
        try:
            parsed = json.loads(result)
            return {"score": max(0, min(10, parsed.get("score", 0))) / 10, "reasoning": parsed.get("reasoning", "")}
        except:
            return {"score": 0.5, "reasoning": "Parse failed"}


class JudgeCalibrator:
    """Calibra LLM Judge contra avaliadores humanos"""

    def __init__(self, judge: LLMJudge):
        self.judge = judge
        self.calibration_data: List[Dict] = []

    def add_calibration_point(self, prompt: str, response: str, human_score: float):
        llm_result = self.judge.judge_single(prompt, response)
        self.calibration_data.append({
            "human": human_score,
            "llm": llm_result["score"],
            "prompt": prompt,
            "response": response,
        })

    def compute_correlation(self) -> Dict:
        if len(self.calibration_data) < 5:
            return {"error": "Need at least 5 calibration points"}

        human = [d["human"] for d in self.calibration_data]
        llm = [d["llm"] for d in self.calibration_data]

        import numpy as np
        from scipy.stats import pearsonr, spearmanr
        pearson_r, pearson_p = pearsonr(human, llm)
        spearman_r, spearman_p = spearmanr(human, llm)

        coeffs = np.polyfit(llm, human, 1)

        return {
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_r": spearman_r,
            "spearman_p": spearman_p,
            "calibration_line": {"slope": coeffs[0], "intercept": coeffs[1]},
            "n_points": len(self.calibration_data),
        }

    def calibrated_score(self, llm_score: float) -> float:
        calib = self.compute_correlation()
        if "calibration_line" in calib:
            return calib["calibration_line"]["slope"] * llm_score + calib["calibration_line"]["intercept"]
        return llm_score
