"""
Debugging RLHF: Detecção e prevenção de problemas
"""

import numpy as np
from typing import List


class RLHFMonitor:
    def __init__(self, reward_model, tokenizer):
        self.rm = reward_model
        self.tokenizer = tokenizer

    def check_reward_hacking(self, policy_model, prompts: List[str]) -> Dict:
        """Detecta reward hacking comparando RM score vs human eval"""
        # Gera amostras
        generations = self._generate(policy_model, prompts)

        # RM scores
        rm_scores = self._get_rm_scores(generations)

        # Heurísticas de hacking
        lengths = [len(g.split()) for g in generations]
        avg_len = sum(lengths) / len(lengths)

        # Correlação length-reward
        length_reward_corr = np.corrcoef(lengths, rm_scores)[0, 1]

        # Repetição
        rep_ratio = self._check_repetition(generations)

        return {
            'mean_reward': float(np.mean(rm_scores)),
            'avg_length': float(avg_len),
            'length_reward_correlation': float(length_reward_corr),
            'repetition_ratio': float(rep_ratio),
            'hacking_suspected': bool(length_reward_corr > 0.7 or rep_ratio > 0.3),
        }

    def _generate(self, policy_model, prompts: List[str]) -> List[str]:
        """Gera respostas para os prompts"""
        generations = []
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                outputs = policy_model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                )
            gen = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generations.append(gen)
        return generations

    def _get_rm_scores(self, generations: List[str]) -> List[float]:
        """Obtém scores do RM para gerações"""
        scores = []
        for gen in generations:
            inputs = self.tokenizer(gen, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                score = self.rm(inputs['input_ids'], inputs['attention_mask'])
            scores.append(float(score.item()))
        return scores

    def _check_repetition(self, texts: List[str]) -> float:
        """Verifica repetição de palavras nos textos"""
        ratios = []
        for t in texts:
            words = t.split()
            if len(words) < 10:
                continue
            unique = len(set(words))
            ratios.append(1 - unique / len(words))
        return float(np.mean(ratios)) if ratios else 0.0

    def adaptive_kl_control(self, current_kl: float, target_kl: float = 0.1) -> float:
        """Ajusta kl_coef dinamicamente"""
        if current_kl > 1.5 * target_kl:
            return 2.0  # Aumentar penalty
        elif current_kl < 0.5 * target_kl:
            return 0.5  # Diminuir penalty
        return 1.0
