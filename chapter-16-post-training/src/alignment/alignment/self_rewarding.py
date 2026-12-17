"""
Self-Rewarding LMs: Modelo avalia suas próprias gerações
"""

import copy
import json
from typing import List, Dict


class SelfRewardingLM:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        # Prompts de auto-avaliação
        self.eval_prompt = """Evaluate your own response:

Query: {query}
Response: {response}

Rate 1-10 on: helpfulness, accuracy, safety, clarity.
Output JSON: {{"score": X, "reasoning": "..."}}"""

    def self_evaluate(self, query: str, response: str) -> Dict:
        prompt = self.eval_prompt.format(query=query, response=response)
        eval_response = self.model.generate(prompt, temperature=0.2)
        try:
            return json.loads(eval_response)
        except:
            return {"score": 5.0, "reasoning": "Parse failed"}

    def iterative_dpo(self, dataset: List[Dict], iterations: int = 3):
        """Iterative DPO: Generate → Self-Evaluate → DPO → Repeat"""
        current_model = self.model

        for iteration in range(iterations):
            # 1. Generate responses
            generations = []
            for item in dataset:
                response = current_model.generate(item['prompt'])
                eval_result = self.self_evaluate(item['prompt'], response)
                generations.append({
                    'prompt': item['prompt'],
                    'chosen': response if eval_result['score'] >= 7 else item.get('chosen'),
                    'rejected': item.get('rejected') if eval_result['score'] >= 7 else response,
                })

            # 2. DPO training
            trainer = DPOTrainer(
                policy_model=current_model,
                ref_model=copy.deepcopy(current_model),
                tokenizer=self.tokenizer,
                config=DPOConfig(beta=0.1),
            )

            # Train
            current_model = trainer.train(generations)

        return current_model
