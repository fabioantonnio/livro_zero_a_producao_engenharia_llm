"""
CI/CD para IA: Testes automatizados, Regressão, Canary Deploy
"""

import pytest
from typing import Dict, List, Callable
from dataclasses import dataclass
import json


@dataclass
class PromptTestCase:
    name: str
    prompt_template: str
    inputs: Dict
    expected_output: str = None
    expected_contains: List[str] = None
    not_contains: List[str] = None
    min_length: int = 0
    max_length: int = None
    validators: List[Callable] = None


class PromptTester:
    def __init__(self, llm_generate: Callable):
        self.llm = llm_generate

    def run_test(self, test_case: PromptTestCase) -> Dict:
        prompt = test_case.prompt_template.format(**test_case.inputs)
        response = self.llm(prompt)

        results = {"passed": True, "failures": []}

        if test_case.expected_output:
            if response.strip() != test_case.expected_output.strip():
                results["passed"] = False
                results["failures"].append(f"Exact match failed")

        if test_case.expected_contains:
            for substr in test_case.expected_contains:
                if substr not in response:
                    results["passed"] = False
                    results["failures"].append(f"Missing: {substr}")

        if test_case.not_contains:
            for substr in test_case.not_contains:
                if substr in response:
                    results["passed"] = False
                    results["failures"].append(f"Should not contain: {substr}")

        if len(response) < test_case.min_length:
            results["passed"] = False
            results["failures"].append(f"Too short: {len(response)} < {test_case.min_length}")

        if test_case.max_length and len(response) > test_case.max_length:
            results["passed"] = False
            results["failures"].append(f"Too long: {len(response)} > {test_case.max_length}")

        if test_case.validators:
            for validator in test_case.validators:
                try:
                    if not validator(response):
                        results["passed"] = False
                        results["failures"].append(f"Validator failed")
                except Exception as e:
                    results["passed"] = False
                    results["failures"].append(f"Validator error: {e}")

        return results


@pytest.fixture
def llm():
    def generate(prompt: str) -> str:
        return "mock response"
    return generate


@pytest.fixture
def prompt_tester(llm):
    return PromptTester(llm)


PROMPT_TESTS = [
    PromptTestCase(
        name="qa_basic",
        prompt_template="Answer: {question}",
        inputs={"question": "What is 2+2?"},
        expected_contains=["4"],
        validators=[lambda r: len(r) > 0],
    ),
    PromptTestCase(
        name="code_generation",
        prompt_template="Write a Python function to {task}",
        inputs={"task": "compute fibonacci"},
        expected_contains=["def", "fibonacci", "return"],
        not_contains=["TODO", "pass"],
    ),
]


@pytest.mark.parametrize("test_case", PROMPT_TESTS)
def test_prompts(prompt_tester, test_case):
    result = prompt_tester.run_test(test_case)
    assert result["passed"], f"Failures: {result['failures']}"


class PromptRegressionTester:
    def __init__(self, llm_generate: Callable, baseline_file: str = "prompt_baselines.json"):
        self.llm = llm_generate
        self.baseline_file = baseline_file
        self.baselines = self._load_baselines()

    def _load_baselines(self) -> Dict:
        import os
        if os.path.exists(self.baseline_file):
            with open(self.baseline_file) as f:
                return json.load(f)
        return {}

    def _save_baselines(self):
        with open(self.baseline_file, "w") as f:
            json.dump(self.baselines, f, indent=2)

    def test_regression(self, prompt_name: str, prompt_template: str,
                        inputs: Dict, threshold: float = 0.9) -> Dict:
        response = self.llm(prompt_template.format(**inputs))

        if prompt_name not in self.baselines:
            self.baselines[prompt_name] = {
                "template": prompt_template,
                "inputs": inputs,
                "response": self.llm(prompt_template.format(**inputs)),
                "timestamp": "now",
            }
            self._save_baselines()
            return {"status": "baseline_created", "passed": True}

        baseline = self.baselines[prompt_name]["response"]
        current = self.llm(prompt_template.format(**inputs))

        similarity = self._semantic_similarity(baseline, current)
        passed = similarity >= threshold

        return {
            "passed": passed,
            "similarity": similarity,
            "threshold": threshold,
            "baseline": baseline[:100],
            "current": current[:100],
        }

    def _semantic_similarity(self, a: str, b: str) -> float:
        return 1.0

    def update_baseline(self, prompt_name: str):
        if prompt_name in self.baselines:
            self.baselines[prompt_name]["response"] = self.llm(
                self.baselines[prompt_name]["template"].format(**self.baselines[prompt_name]["inputs"])
            )
            self._save_baselines()


class PromptCanary:
    def __init__(self):
        self.prompts: Dict[str, Dict] = {}

    def register(self, name: str, version: str, template: str, weight: float = 1.0):
        if name not in self.prompts:
            self.prompts[name] = {}
        self.prompts[name][version] = {"template": template, "weight": weight}

    def get_prompt(self, name: str, context: Dict = None) -> str:
        import random
        if name not in self.prompts:
            raise ValueError(f"Prompt {name} not registered")

        versions = self.prompts[name]
        total_weight = sum(v["weight"] for v in versions.values())
        r = random.random() * total_weight

        cumulative = 0
        for version, data in versions.items():
            cumulative += data["weight"]
            if r <= cumulative:
                return data["template"]

        return list(versions.values())[0]["template"]

    def promote(self, name: str, version: str):
        for v in self.prompts[name]:
            self.prompts[name][v]["weight"] = 1.0 if v == version else 0.0
