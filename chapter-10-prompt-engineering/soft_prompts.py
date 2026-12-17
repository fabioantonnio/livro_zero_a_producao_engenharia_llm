"""
Prompt Tuning / Soft Prompts: Parâmetros aprendíveis contínuos
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class SoftPromptEmbedding(nn.Module):
    """
    Soft Prompt: vetores aprendíveis pré-concatenados aos embeddings de input
    """
    def __init__(self, n_tokens: int, embed_dim: int, init_range: float = 0.5):
        super().__init__()
        self.n_tokens = n_tokens
        self.soft_prompt = nn.Parameter(
            torch.empty(n_tokens, embed_dim).uniform_(-init_range, init_range)
        )
    
    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        """
        input_embeds: (B, L, D)
        Retorna: (B, L + n_tokens, D)
        """
        B = input_embeds.shape[0]
        soft = self.soft_prompt.unsqueeze(0).expand(B, -1, -1)
        return torch.cat([soft, input_embeds], dim=1)

class PrefixTuning(nn.Module):
    """
    Prefix Tuning (Li & Liang, 2021): Soft prompts por camada (keys/values)
    """
    def __init__(self, n_layers: int, n_heads: int, head_dim: int, 
                 prefix_len: int, hidden_dim: int = 512):
        super().__init__()
        self.prefix_len = prefix_len
        self.n_layers = n_layers
        
        # MLP para gerar prefix keys/values
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * n_layers * n_heads * head_dim * prefix_len)
        )
        
        # Parâmetros iniciais
        self.prefix_params = nn.Parameter(
            torch.randn(n_layers, 2, n_heads, prefix_len, head_dim) * 0.02
        )
    
    def forward(self, batch_size: int) -> List[torch.Tensor]:
        """Retorna prefix keys/values para cada camada"""
        # Pode usar MLP ou parâmetros diretos
        # Simplificado: retorna parâmetros expandidos
        prefix = self.prefix_params.unsqueeze(1).expand(-1, batch_size, -1, -1, -1)
        # prefix: (n_layers, B, 2, n_heads, prefix_len, head_dim)
        return [prefix[i] for i in range(self.n_layers)]

# ---------------------------------------------------------
# TREINO DE SOFT PROMPT
# ---------------------------------------------------------
def train_soft_prompt(
    model_name: str = "gpt2",
    n_soft_tokens: int = 20,
    task: str = "sentiment",
    lr: float = 1e-3,
    epochs: int = 10,
):
    # Carregar modelo base (congelado)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Congelar modelo
    for param in model.parameters():
        param.requires_grad = False
    
    # Soft prompt
    embed_dim = model.config.hidden_size
    soft_prompt = SoftPromptEmbedding(n_soft_tokens, embed_dim)
    
    # Optimizer apenas no soft prompt
    optimizer = torch.optim.AdamW(soft_prompt.parameters(), lr=lr)
    
    # Dados de treino (exemplo: classificação de sentimento)
    train_texts = [
        "I love this movie! Positive",
        "Terrible film. Negative",
        "Great acting and plot. Positive",
        "Boring and slow. Negative",
        "Amazing cinematography. Positive",
    ]
    train_labels = [1, 0, 1, 0, 1]
    
    for epoch in range(epochs):
        total_loss = 0
        for text, label in zip(train_texts, train_labels):
            # Tokenize
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            
            # Get input embeddings
            input_embeds = model.get_input_embeddings()(inputs.input_ids)
            
            # Prepend soft prompt
            inputs_embeds = soft_prompt(input_embeds)
            
            # Adjust attention mask: (B, L) -> (B, L + n_soft_tokens)
            B = input_embeds.shape[0]
            attention_mask = torch.cat([
                torch.ones(B, n_soft_tokens, dtype=torch.long, device=inputs.input_ids.device),
                inputs.attention_mask
            ], dim=1)
            
            # Labels: ignore soft prompt tokens (-100)
            labels = torch.cat([
                torch.full((inputs.input_ids.shape[0], n_soft_tokens), -100, dtype=torch.long, device=inputs.input_ids.device),
                inputs.input_ids
            ], dim=1)
            
            # Forward
            outputs = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch}: Loss = {total_loss/len(train_texts):.4f}")
    
    return soft_prompt
