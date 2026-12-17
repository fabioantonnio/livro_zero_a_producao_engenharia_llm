"""
Exemplo de treino MLP com MoE (Mixture of Experts).
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sota.moe import MoELayer


def main():
    d_model = 256
    num_experts = 8
    top_k = 2
    batch_size = 4
    seq_len = 16

    model = MoELayer(
        d_model=d_model,
        num_experts=num_experts,
        top_k=top_k,
        d_ff=1024,
        dropout=0.1,
    )

    x = torch.randn(batch_size, seq_len, d_model)
    output, router_logits = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Router logits shape: {router_logits.shape}")
    print("Sucesso: MLP com MoE funcionando!")


if __name__ == "__main__":
    main()