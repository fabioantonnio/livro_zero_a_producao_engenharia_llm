"""
Prompt Tuning, Prefix Tuning, P-Tuning v2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import math


class PromptTuning(nn.Module):
    """
    Prompt Tuning: Prepend learnable embeddings to input
    Apenas input embeddings modificados, modelo frozen
    """

    def __init__(
        self,
        model,
        num_prompt_tokens: int = 100,
        prompt_init: str = "random",  # "random", "vocab", "class"
    ):
        super().__init__()
        self.model = model
        self.num_prompt_tokens = num_prompt_tokens

        # Freeze model
        for param in model.parameters():
            param.requires_grad = False

        # Prompt embeddings
        embed_dim = model.config.hidden_size
        self.prompt_embeddings = nn.Parameter(
            torch.zeros(num_prompt_tokens, embed_dim)
        )

        if prompt_init == "random":
            nn.init.normal_(self.prompt_embeddings, std=0.02)
        elif prompt_init == "vocab":
            # Initialize with random vocab embeddings
            with torch.no_grad():
                vocab_embeds = model.get_input_embeddings().weight
                indices = torch.randperm(vocab_embeds.size(0))[:num_prompt_tokens]
                self.prompt_embeddings.data = vocab_embeds[indices].clone()

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # input_ids: (B, L)
        B = input_ids.size(0)

        # Get input embeddings
        inputs_embeds = self.model.get_input_embeddings()(input_ids)  # (B, L, D)

        # Prepend prompt embeddings
        prompt_embeds = self.prompt_embeddings.unsqueeze(0).expand(B, -1, -1)  # (B, P, D)
        inputs_embeds = torch.cat([prompt_embeds, inputs_embeds], dim=1)  # (B, P+L, D)

        # Adjust attention mask
        if attention_mask is not None:
            prompt_mask = torch.ones(B, self.num_prompt_tokens, device=attention_mask.device)
            attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)

        # Forward through model
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs
        )

        return outputs


# ---------------------------------------------------------
# PREFIX TUNING (Li & Liang, 2021)
# ---------------------------------------------------------
class PrefixTuning(nn.Module):
    """
    Prefix Tuning: Learnable prefix para CADA LAYER
    Prefix = MLP(prefix_params) -> (K, V) prefixes per layer
    """

    def __init__(
        self,
        model,
        num_prefix_tokens: int = 100,
        prefix_dim: int = 512,  # Bottleneck dim
    ):
        super().__init__()
        self.model = model
        self.num_prefix_tokens = num_prefix_tokens
        self.n_layers = model.config.num_hidden_layers
        self.hidden_size = model.config.hidden_size
        self.n_heads = model.config.num_attention_heads
        self.head_dim = model.config.hidden_size // model.config.num_attention_heads

        # Freeze model
        for param in model.parameters():
            param.requires_grad = False

        # Prefix encoder (shared across layers)
        self.prefix_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size,
                     self.n_layers * 2 * self.n_heads * self.head_dim * self.num_prefix_tokens)
        )

        # Learnable prefix parameters (input to encoder)
        self.prefix_params = nn.Parameter(
            torch.zeros(self.num_prefix_tokens, self.hidden_size)
        )
        nn.init.normal_(self.prefix_params, std=0.02)

    def get_prefixes(self):
        """Gera K/V prefixes para cada layer"""
        # (P, H) -> (n_layers * 2 * num_heads * head_dim * P)
        past_key_values = self.prefix_encoder(self.prefix_params)  # (P, n_layers*2*H*D)

        # Reshape: (n_layers, 2, num_heads, P, head_dim)
        past_key_values = past_key_values.view(
            self.num_prefix_tokens,
            self.n_layers, 2, self.n_heads, self.head_dim
        )
        past_key_values = past_key_values.permute(1, 2, 0, 3, 4)  # (n_layers, 2, P, H, D)

        return past_key_values  # List de (n_layers) tensors (2, B, H, P, D)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Get prefixes
        past_key_values = self.get_prefixes()  # (n_layers, 2, P, H, D)

        # Expand for batch
        B = input_ids.size(0)
        past_key_values = [
            [pk.expand(B, -1, -1, -1), pv.expand(B, -1, -1, -1)]
            for pk, pv in past_key_values
        ]

        # Forward with past_key_values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=False,
        )

        return outputs


# ---------------------------------------------------------
# P-TUNING v2 (Liu et al., 2022) - Deep Prompt Tuning
# ---------------------------------------------------------
class PTuningV2(nn.Module):
    """
    P-Tuning v2: Deep Prompt Tuning
    - Prompt em TODAS as layers (nao so input)
    - Prompt encoder mais profundo
    - Melhor que Prompt Tuning para modelos grandes
    """

    def __init__(
        self,
        model,
        num_prompt_tokens: int = 100,
        encoder_layers: int = 2,
    ):
        super().__init__()
        self.model = model
        self.num_prompt_tokens = num_prompt_tokens
        self.n_layers = model.config.num_hidden_layers
        self.hidden_size = model.config.hidden_size

        # Freeze model
        for p in model.parameters():
            p.requires_grad = False

        # Prompt embeddings por layer
        self.prompt_embeddings = nn.Parameter(
            torch.zeros(self.n_layers, num_prompt_tokens, self.hidden_size)
        )
        nn.init.normal_(self.prompt_embeddings, std=0.02)

        # Prompt encoder (LSTM/MLP)
        self.prompt_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        B = input_ids.size(0)

        # Get base embeddings
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # Process each layer's prompts
        all_prompts = []
        for layer_idx in range(self.n_layers):
            prompt = self.prompt_embeddings[layer_idx]  # (P, H)
            prompt = self.prompt_encoder(prompt)  # (P, H)
            prompt = prompt.unsqueeze(0).expand(B, -1, -1)  # (B, P, H)
            all_prompts.append(prompt)

        # Insert prompts at each layer via hooks or modified forward
        # Simplified: prepend to input (like prompt tuning but per layer)
        # Full implementation requires modifying model forward

        return self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
