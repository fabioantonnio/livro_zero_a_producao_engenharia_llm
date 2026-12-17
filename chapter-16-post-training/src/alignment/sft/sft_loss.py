"""
SFT Loss: Máscara de tokens do usuário (aprender apenas respostas do assistant)
"""

import torch
import torch.nn.functional as F
from typing import List, Dict


def create_sft_labels(
    input_ids: torch.Tensor,
    tokenizer,
    messages: List[Dict],
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Cria labels para SFT: -100 (ignore) para tokens do user/system,
    token IDs para tokens do assistant.
    """
    labels = input_ids.clone()

    current_pos = 0
    for msg in messages:
        role = msg['role']
        content = msg['content']

        # Tokenizar apenas esta mensagem
        msg_tokens = tokenizer.encode(content, add_special_tokens=False)
        msg_len = len(msg_tokens)

        if role != 'assistant':
            # Mask user/system tokens
            labels[current_pos:current_pos + msg_len] = ignore_index

        current_pos += msg_len

        # Adicionar tokens especiais (im_start, im_end, etc.)
        # Depende do template - simplificado aqui

    return labels


# ---------------------------------------------------------
# SFT TRAINER COM MASKING AUTOMÁTICO (TRL / Custom)
# ---------------------------------------------------------
class SFTTrainer:
    def __init__(self, model, tokenizer, config: Dict):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.ignore_index = -100

    def prepare_batch(self, batch: Dict) -> Dict:
        """Prepara batch com labels mascarados"""
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']

        # Se já veio com labels (dataset processado), usar
        if 'labels' in batch:
            return batch

        # Senão, criar labels baseado em chat template
        labels = self._create_labels_from_template(input_ids)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }

    def _create_labels_from_template(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Heurística: tokens após '<|start_header_id|>assistant<|end_header_id|>'
        até '<|eot_id|>' são labels válidos. Resto = -100.
        """
        labels = input_ids.clone()
        labels[:] = self.ignore_index

        # Encontrar posições de assistant tokens
        assistant_start_id = self.tokenizer.convert_tokens_to_ids('<|start_header_id|>')
        assistant_end_id = self.tokenizer.convert_tokens_to_ids('<|eot_id|>')

        for b in range(input_ids.size(0)):
            seq = input_ids[b]
            in_assistant = False
            for i, token_id in enumerate(seq):
                if token_id == assistant_start_id:
                    in_assistant = True
                    continue
                elif token_id == assistant_end_id:
                    in_assistant = False
                    continue

                if in_assistant:
                    labels[b, i] = seq[i]

        return labels


# ---------------------------------------------------------
# DATASET SFT (Formato padrão)
# ---------------------------------------------------------
class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, data_path: str, tokenizer, max_len: int = 4096,
                 template: str = "llama3"):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.template = get_template(template)
        tokenizer.chat_template = self.template

        import json
        with open(data_path) as f:
            self.data = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        messages = item['messages']

        # Apply chat template
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            max_length=self.max_len,
            truncation=True,
            return_tensors="pt",
        ).squeeze(0)

        # Create labels (mask user tokens)
        labels = self._create_labels(input_ids)

        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': torch.ones_like(input_ids),
        }

    def _create_labels(self, input_ids):
        # Para causal LM padrão, labels = input_ids
        # Masking avançado requer identificar assistant tokens
        return input_ids.clone()


def get_template(name: str) -> str:
    from .chat_templates import get_template as _get_template
    return _get_template(name)
