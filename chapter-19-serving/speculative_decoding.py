"""
Speculative Decoding Implementation
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class SpeculativeConfig:
    num_draft_tokens: int = 5  # Gamma
    acceptance_threshold: float = 0.1
    use_tree_search: bool = False  # Tree search vs linear
    temperature: float = 1.0


class SpeculativeDecoder:
    """
    Speculative Decoding with Draft + Target Model
    """

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        config: SpeculativeConfig = None,
    ):
        self.target = target_model
        self.draft = draft_model
        self.tokenizer = tokenizer
        self.config = config or SpeculativeConfig()

        # Freeze both models
        for p in self.target.parameters():
            p.requires_grad = False
        for p in self.draft.parameters():
            p.requires_grad = False

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
    ) -> torch.Tensor:
        """
        Speculative decoding main loop
        """
        generated = input_ids.clone()
        total_generated = 0

        while total_generated < max_new_tokens:
            # 1. Draft model generates gamma tokens
            draft_tokens, draft_logits = self._draft_generate(
                generated, self.config.num_draft_tokens
            )

            # 2. Target model verifies all gamma tokens in parallel
            target_logits = self._target_verify(generated, draft_tokens)

            # 3. Accept/Reject each token
            accepted_tokens, num_accepted = self._accept_reject(
                draft_tokens, draft_logits, target_logits
            )

            # 4. Append accepted tokens
            generated = torch.cat([generated, accepted_tokens[:num_accepted]], dim=-1)
            total_generated += num_accepted

            # 5. If all rejected, target generates 1 token
            if num_accepted == 0:
                next_token = self._target_generate_one(generated)
                generated = torch.cat([generated, next_token], dim=-1)
                total_generated += 1

            # Check EOS
            if (
                num_accepted > 0
                and accepted_tokens[0, num_accepted - 1].item()
                == self.tokenizer.eos_token_id
            ):
                break

        return generated

    def _draft_generate(
        self,
        input_ids: torch.Tensor,
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draft model generates tokens autoregressively
        """
        draft_tokens = []
        draft_logits = []

        current_ids = input_ids
        for _ in range(num_tokens):
            with torch.no_grad():
                outputs = self.draft(current_ids)
                next_logits = outputs.logits[:, -1, :]
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

                draft_logits.append(next_logits)
                draft_tokens.append(next_token)
                current_ids = torch.cat([current_ids, next_token], dim=-1)

        draft_tokens = torch.cat(draft_tokens, dim=1)
        draft_logits = torch.stack(draft_logits, dim=1)
        return draft_tokens, draft_logits

    def _target_verify(
        self,
        input_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Target model verifies all draft tokens in ONE forward pass
        """
        # Concatenate input + draft tokens
        verify_input = torch.cat([input_ids, draft_tokens], dim=1)

        with torch.no_grad():
            outputs = self.target(verify_input)

        # Get logits for draft token positions only
        prompt_len = input_ids.size(1)
        target_logits = outputs.logits[
            :, prompt_len : prompt_len + draft_tokens.size(1), :
        ]
        return target_logits

    def _accept_reject(
        self,
        draft_tokens: torch.Tensor,
        draft_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """
        Accept/Reject each draft token based on probability ratio
        """
        batch_size, gamma, vocab_size = draft_logits.shape
        accepted = []
        num_accepted = 0

        for i in range(gamma):
            draft_token = draft_tokens[:, i : i + 1]
            draft_logit = draft_logits[:, i, :]
            target_logit = target_logits[:, i, :]

            # Probabilities
            draft_probs = F.softmax(draft_logit / self.config.temperature, dim=-1)
            target_probs = F.softmax(target_logit / self.config.temperature, dim=-1)

            # Probability of draft token under both distributions
            draft_prob = torch.gather(draft_probs, -1, draft_token).squeeze(-1)
            target_prob = torch.gather(target_probs, -1, draft_token).squeeze(-1)

            # Acceptance probability: min(1, target_prob / draft_prob)
            ratio = target_prob / (draft_prob + 1e-10)
            accept_prob = torch.min(torch.ones_like(ratio), ratio)

            # Sample acceptance
            accept = torch.rand_like(accept_prob) < accept_prob

            if accept.all():
                accepted.append(draft_token)
                num_accepted += 1
            else:
                # Reject: stop here
                break

        if accepted:
            accepted_tokens = torch.cat(accepted, dim=1)
        else:
            accepted_tokens = torch.empty_like(draft_tokens[:, :0])
            num_accepted = 0

        return accepted_tokens, num_accepted

    def _target_generate_one(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Target generates a single token
        """
        with torch.no_grad():
            outputs = self.target(input_ids)
            next_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        return next_token


# ---------------------------------------------------------
# TREE SPECULATIVE DECODING (EAGLE style)
# ---------------------------------------------------------
class TreeSpeculativeDecoder:
    """
    Tree Speculative Decoding: Draft model generates tree of tokens
    Target verifies all paths in parallel
    """

    def __init__(self, target_model, draft_model, tokenizer, config):
        self.target = target_model
        self.draft = draft_model
        self.tokenizer = tokenizer
        self.config = config

    def build_tree(self, input_ids: torch.Tensor, branching: int = 3, depth: int = 3):
        """
        Build token tree using draft model
        """
        pass

    def verify_tree(self, tree_tokens: torch.Tensor):
        """
        Target verifies all paths in tree in parallel
        """
        pass


# ---------------------------------------------------------
# MULTI-HEAD SPECULATIVE (Medusa/EAGLE)
# ---------------------------------------------------------
class MedusaSpeculativeDecoder:
    """
    Medusa: Multiple decoding heads on target model
    Each head predicts next token at different positions
    """

    def __init__(self, target_model, medusa_heads, tokenizer):
        self.target = target_model
        self.medusa_heads = medusa_heads
        self.tokenizer = tokenizer

    def generate(self, input_ids, max_new_tokens=512):
        """
        Medusa speculative decoding
        """
        # Medusa heads predict multiple future tokens in parallel
        pass
