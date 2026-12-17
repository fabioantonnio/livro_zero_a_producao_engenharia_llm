"""
Chain-of-Thought (CoT) e variações.

Implementações educacionais de técnicas de reasoning.
"""

from typing import List, Callable, Dict
import random
from collections import Counter


ZERO_SHOT_COT = "Let's think step by step."

FEW_SHOT_COT_EXAMPLES = [
    {
        "input": "Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. How many does he have now?",
        "output": "Roger starts with 5 balls. He buys 2 cans of 3 balls each = 6 balls. 5 + 6 = 11. Answer: 11",
    },
    {
        "input": "A train travels 60 mph for 2.5 hours. How far does it go?",
        "output": "Distance = speed × time = 60 × 2.5 = 150 miles. Answer: 150",
    },
]


def self_consistency(
    llm_generate: Callable,
    prompt: str,
    n_samples: int = 10,
    temperature: float = 0.7,
    extract_answer: Callable = None,
) -> Dict:
    """
    Gera n respostas com temperature > 0, vota na resposta majoritária.

    Args:
        llm_generate: função(str, temperature) -> str
        prompt: texto de entrada
        n_samples: número de amostras a gerar
        temperature: temperatura de amostragem
        extract_answer: função opcional para extrair resposta do texto

    Returns:
        dicionário com resposta majoritária, confiança, distribuição e todas respostas
    """
    responses = []
    for _ in range(n_samples):
        resp = llm_generate(prompt, temperature=temperature)
        if extract_answer:
            ans = extract_answer(resp)
        else:
            ans = resp.strip()
        responses.append(ans)

    votes = Counter(responses)
    majority_answer, count = votes.most_common(1)[0]
    confidence = count / n_samples

    return {
        "answer": majority_answer,
        "confidence": confidence,
        "distribution": dict(votes),
        "all_responses": responses,
    }


class TreeOfThought:
    """
    ToT simplificado: busca em árvore de pensamentos com avaliação.
    """

    def __init__(
        self,
        llm_generate: Callable,
        evaluate: Callable,
        branch_factor: int = 3,
        max_depth: int = 3,
    ):
        self.llm = llm_generate
        self.evaluate = evaluate
        self.b = branch_factor
        self.max_depth = max_depth

    def _generate_options(
        self, prompt: str, n: int, temperature: float = 0.7
    ) -> List[str]:
        options = []
        for _ in range(n):
            resp = self.llm(prompt, temperature=temperature)
            options.append(resp.strip())
        return options

    def solve(self, problem: str) -> Dict:
        root = {"thought": problem, "score": 1.0, "path": []}
        current_level = [root]

        for depth in range(self.max_depth):
            next_level = []
            for node in current_level:
                prompt = f"{node['thought']}\n\nNext step (generate {self.b} options):"
                options = self._generate_options(prompt, self.b)

                for opt in options:
                    score = self.evaluate(opt)
                    next_level.append(
                        {
                            "thought": opt,
                            "score": score,
                            "path": node["path"] + [opt],
                        }
                    )

            next_level.sort(key=lambda x: x["score"], reverse=True)
            current_level = next_level[: self.b]

        best = max(current_level, key=lambda x: x["score"])
        return {
            "solution": best["thought"],
            "path": best["path"],
            "score": best["score"],
        }


class GraphOfThought:
    """
    GoT simplificado: grafo de pensamentos com agregação.
    """

    def __init__(self, llm_generate: Callable):
        self.llm = llm_generate
        self.graph = {}

    def add_node(self, content: str, score: float = 0.0) -> str:
        import uuid

        node_id = str(uuid.uuid4())[:8]
        self.graph[node_id] = {"content": content, "score": score, "edges": []}
        return node_id

    def add_edge(self, from_id: str, to_id: str, edge_type: str = "next"):
        self.graph[from_id]["edges"].append({"to": to_id, "type": edge_type})

    def aggregate(self, node_ids: list, prompt: str) -> str:
        thoughts = "\n".join(
            [f"Thought {i}: {self.graph[nid]['content']}" for i, nid in enumerate(node_ids)]
        )
        return self.llm(f"{prompt}\n\nThoughts:\n{thoughts}\n\nAggregated:")

    def refine(self, node_id: str, feedback: str) -> str:
        content = self.graph[node_id]["content"]
        return self.llm(f"Thought: {content}\nFeedback: {feedback}\n\nRefined:")

    def solve(self, problem: str, iterations: int = 5) -> str:
        import re

        initial = self.add_node(problem)
        current = [initial]

        for _ in range(iterations):
            next_nodes = []
            for nid in current:
                gen = self.llm(f"Expand: {self.graph[nid]['content']}")
                gen_id = self.add_node(gen)
                self.add_edge(nid, gen_id, "generate")

                score_str = self.llm(f"Score 0-1: {gen}")
                try:
                    score_val = float(score_str.strip())
                except (ValueError, TypeError):
                    match = re.search(r"(\d*\.?\d+)", str(score_str))
                    score_val = float(match.group(1)) if match else 0.0
                self.graph[gen_id]["score"] = max(0.0, min(1.0, score_val))

                next_nodes.append(gen_id)

            best = max(next_nodes, key=lambda x: self.graph[x]["score"])
            agg = self.aggregate([best], "Synthesize best path")
            agg_id = self.add_node(agg)
            for n in next_nodes:
                self.add_edge(n, agg_id, "aggregate")

            current = [agg_id]

        return self.graph[current[0]]["content"]