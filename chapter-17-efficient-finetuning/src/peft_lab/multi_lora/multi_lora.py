"""
Multi-LoRA: Serving multiplos LoRAs, Composicao, Switching Dinamico
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional


class MultiLoRAModel(nn.Module):
    """
    Modelo base + multiplos LoRAs carregados dinamicamente
    """

    def __init__(self, base_model: nn.Module, lora_configs: Dict[str, Dict]):
        super().__init__()
        self.base_model = base_model
        self.lora_configs = lora_configs
        self.loaded_loras: Dict[str, nn.Module] = {}
        self.active_lora: Optional[str] = None

        # Freeze base
        for p in self.base_model.parameters():
            p.requires_grad = False

    def load_lora(self, name: str, lora_weights: Dict[str, torch.Tensor],
                  config: Dict = None):
        """Carrega LoRA weights no modelo"""
        # Aplica weights aos modulos LoRA
        for name, module in self.base_model.named_modules():
            if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
                lora_name = f"{name}.lora_A"
                if lora_name in lora_weights:
                    module.lora_A.data = lora_weights[lora_name]
                lora_name = f"{name}.lora_B"
                if lora_name in lora_weights:
                    module.lora_B.data = lora_weights[lora_name]

        self.loaded_loras[name] = config or {}
        print(f"Loaded LoRA: {name}")

    def switch_lora(self, name: str):
        """Switch active LoRA (merge/unmerge)"""
        if self.active_lora == name:
            return

        # Unmerge current
        if self.active_lora:
            self._unmerge_lora(self.active_lora)

        # Merge new
        if name:
            self._merge_lora(name)

        self.active_lora = name
        print(f"Switched to LoRA: {name}")

    def _merge_lora(self, name: str):
        """Merge LoRA weights into base"""
        for module in self.base_model.modules():
            if hasattr(module, 'merge'):
                module.merge()

    def _unmerge_lora(self, name: str):
        """Unmerge (requires storing original weights)"""
        pass

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)


# ---------------------------------------------------------
# BATCHED MULTI-LORA (Parallel LoRA inference)
# ---------------------------------------------------------
class BatchedLoRA(nn.Module):
    """
    Processa multiplos LoRAs em paralelo no mesmo batch
    Utl para serving: diferentes usuarios, diferentes LoRAs
    """

    def __init__(self, base_model: nn.Module, lora_configs: Dict[str, Dict]):
        super().__init__()
        self.base_model = base_model
        self.lora_configs = lora_configs
        self.loras: Dict[str, nn.Module] = {}

        # Criar copias do modelo para cada LoRA
        for name, config in lora_configs.items():
            lora_model = copy.deepcopy(base_model)
            # Aplicar LoRA especifico
            apply_lora_to_model(lora_model, **config)
            # Carregar weights
            # ...
            self.loras[name] = lora_model

        # Freeze base
        for p in base_model.parameters():
            p.requires_grad = False

    def forward(self, input_ids, lora_ids: List[str], **kwargs):
        """
        input_ids: (B, L)
        lora_ids: lista de nomes de LoRA por sample no batch
        """
        B = input_ids.size(0)
        assert len(lora_ids) == B

        # Group by LoRA
        groups = {}
        for i, lora_id in enumerate(lora_ids):
            if lora_id not in groups:
                groups[lora_id] = []
            groups[lora_id].append(i)

        outputs = [None] * B

        for lora_id, indices in groups.items():
            if lora_id not in self.loras:
                continue
            # Get sub-batch
            sub_input = input_ids[indices]
            # Forward with specific LoRA
            sub_output = self.loras[lora_id](sub_input)
            # Place back
            for idx, out in zip(indices, sub_output):
                outputs[idx] = out

        return torch.stack(outputs)


# ---------------------------------------------------------
# LoRA COMPOSITION (Matematica)
# ---------------------------------------------------------
def compose_loras(lora_a: Dict, lora_b: Dict, alpha: float = 1.0) -> Dict:
    """
    Compose two LoRAs: W + DeltaA + alpha*DeltaB
    """
    composed = {}
    for key in lora_a:
        if key in lora_b:
            composed[key] = lora_a[key] + alpha * lora_b[key]
        else:
            composed[key] = lora_a[key]
    for key in lora_b:
        if key not in composed:
            composed[key] = lora_b[key]
    return composed


def merge_loras_sequential(lora_weights: List[Dict], alphas: List[float] = None) -> Dict:
    """Merge multiplos LoRAs sequencialmente"""
    if alphas is None:
        alphas = [1.0] * len(lora_weights)

    result = lora_weights[0]
    for i, (lora, alpha) in enumerate(zip(lora_weights[1:], alphas[1:])):
        result = compose_loras(result, lora, alpha)
    return result
