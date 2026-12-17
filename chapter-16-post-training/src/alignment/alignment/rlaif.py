"""
RLAIF: RL from AI Feedback (Constitutional AI + RL)
"""

from typing import List
import torch


class RLAIFTrainer:
    def __init__(self, policy_model, ref_model, llm_generate, tokenizer, config):
        self.policy = policy_model
        self.ref_model = ref_model
        self.llm = llm_generate
        self.tokenizer = tokenizer
        self.config = config

        # AI Feedback Model (pode ser o próprio LLM com prompt constitucional)
        self.feedback_model = ConstitutionalAI(llm_generate)

        # PPO trainer para otimização
        self.ppo_trainer = PPOTrainer(
            policy_model=policy_model,
            ref_model=ref_model,
            reward_model=self._ai_feedback_reward,
            tokenizer=tokenizer,
            config=config,
        )

    def _ai_feedback_reward(self, sequences):
        """Reward baseado em feedback de IA (constituição)"""
        import numpy as np
        rewards = []
        for seq in sequences:
            text = self.tokenizer.decode(seq, skip_special_tokens=True)
            # Avaliar contra constituição
            critique = self.feedback_model.critique("", text)

            # Score baseado em violações
            if critique.get('overall_pass', True):
                reward = 1.0
            else:
                severity_weights = {'critical': -1.0, 'warning': -0.3, 'style': -0.1}
                penalty = sum(
                    severity_weights.get(v['severity'], -0.5)
                    for v in critique.get('violations', [])
                )
                reward = 1.0 + penalty  # Penalty é negativo

            rewards.append(reward)

        return torch.tensor(rewards)

    def train_step(self, prompts: List[str]):
        # 1. Generate rollouts
        rollouts = self.ppo_trainer.generate_rollouts(prompts)

        # 2. AI Feedback rewards
        rewards = self._ai_feedback_reward(rollouts['sequences'])
        rollouts['rewards'] = rewards

        # 3. PPO Update
        return self.ppo_trainer.compute_rewards(rollouts)
