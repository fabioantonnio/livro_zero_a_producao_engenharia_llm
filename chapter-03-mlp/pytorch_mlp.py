"""
MLP em PyTorch — produção grade: typed, config-driven, com hooks.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass
class MLPConfig:
    """Configuração declarativa — facilita sweep, logging, reprodutibilidade."""
    input_dim: int = 784
    hidden_dims: List[int] = None  # ex: [256, 128]
    output_dim: int = 10
    activation: str = 'gelu'       # 'relu', 'gelu', 'silu', 'tanh', 'leaky_relu'
    dropout: float = 0.1
    bias: bool = True
    init_std: float = 0.02         # Para GELU/Transformers; use 0.02 ou kaiming
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [256, 128]


class MLP(nn.Module):
    """
    MLP flexível: profundidade arbitrária, ativação configurável, dropout.
    """
    
    ACTIVATIONS = {
        'relu': nn.ReLU,
        'gelu': nn.GELU,           # PyTorch ≥1.12: default approximate='none' (exato); use nn.GELU(approximate='tanh') para aproximação rápida
        'silu': nn.SiLU,           # Swish
        'tanh': nn.Tanh,
        'leaky_relu': lambda: nn.LeakyReLU(0.01),
    }
    
    def __init__(self, config: MLPConfig):
        super().__init__()
        self.config = config
        
        # Camadas
        dims = [config.input_dim] + config.hidden_dims + [config.output_dim]
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.activation = self.ACTIVATIONS[config.activation]()
        
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i + 1], bias=config.bias)
            self.layers.append(linear)
        
        # Inicialização
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            # Para GELU/SiLU em Transformers: trunc_normal std=0.02
            # Para ReLU: kaiming_normal com nonlinearity='relu'
            # Para LeakyReLU: kaiming_normal com nonlinearity='leaky_relu'
            # Para Tanh/Sigmoid: xavier_normal
            act = self.config.activation
            if act in ('gelu', 'silu'):
                nn.init.trunc_normal_(module.weight, std=self.config.init_std)
            elif act in ('relu', 'leaky_relu'):
                nn.init.kaiming_normal_(module.weight, nonlinearity=act)
            else:
                nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, D) ou (B, *, D) — achata automaticamente
        """
        # Achatar se necessário (ex: imagens 28x28 -> 784)
        if x.dim() > 2:
            x = x.flatten(1)
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:  # Não ativar na última camada
                x = self.activation(x)
                x = self.dropout(x)
        return x  # Logits (pré-softmax)


# ============================================================
# TREINAMENTO COM PYTORCH LIGHTNING-STYLE (MAS SEM DEPENDÊNCIA)
# ============================================================

class Trainer:
    """Loop de treino minimalista, configurável, com logging."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        device: str = None,
        grad_clip: float = 1.0,
    ):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.step = 0
        self.epoch = 0
        
        # Critério: CrossEntropy espera logits + índices
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self) -> dict:
        self.model.train()
        total_loss, total_acc, total_samples = 0.0, 0.0, 0
        
        for xb, yb in self.train_loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            
            # Forward
            logits = self.model(xb)
            loss = self.criterion(logits, yb)
            
            # Backward
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            
            # Gradient clipping (estabiliza treino)
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()
            
            # Métricas
            total_loss += loss.item() * xb.size(0)
            total_acc += (logits.argmax(dim=1) == yb).float().sum().item()
            total_samples += xb.size(0)
            self.step += 1
        
        return {'loss': total_loss / total_samples, 'acc': total_acc / total_samples}
    
    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> dict:
        """Avalia o modelo no loader especificado (default: val_loader)."""
        self.model.eval()
        loader = loader if loader is not None else self.val_loader
        total_loss, total_acc, total_samples = 0.0, 0.0, 0
        
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            logits = self.model(xb)
            loss = self.criterion(logits, yb)
            
            total_loss += loss.item() * xb.size(0)
            total_acc += (logits.argmax(dim=1) == yb).float().sum().item()
            total_samples += xb.size(0)
        
        return {'loss': total_loss / total_samples, 'acc': total_acc / total_samples}
    
    def fit(self, epochs: int, log_every: int = 1) -> List[dict]:
        history = []
        for epoch in range(1, epochs + 1):
            self.epoch = epoch
            train_metrics = self.train_epoch()
            val_metrics = self.evaluate()
            
            history.append({'epoch': epoch, **train_metrics, **{f'val_{k}': v for k, v in val_metrics.items()}})
            
            if epoch % log_every == 0:
                print(f"Epoch {epoch:3d} | "
                      f"Train: Loss={train_metrics['loss']:.4f} Acc={train_metrics['acc']:.4f} | "
                      f"Val: Loss={val_metrics['loss']:.4f} Acc={val_metrics['acc']:.4f} | "
                      f"LR={self.optimizer.param_groups[0]['lr']:.2e}")
        
        return history


# ============================================================
# DATA LOADERS OTIMIZADOS
# ============================================================

def get_mnist_loaders(
    batch_size: int = 256,
    num_workers: int = 4,
    data_dir: str = './data',
    val_split: float = 0.1,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Retorna train_loader, val_loader, test_loader com normalização correta."""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Mean/Std do MNIST
    ])
    
    train_full = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    
    # Split train/val
    val_size = int(len(train_full) * val_split)
    train_size = len(train_full) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        train_full, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


# ============================================================
# MAIN
# ============================================================

def main():
    # Config
    config = MLPConfig(
        input_dim=784,
        hidden_dims=[512, 256],
        output_dim=10,
        activation='gelu',
        dropout=0.1,
    )
    
    model = MLP(config)
    print(f"Modelo: {sum(p.numel() for p in model.parameters()):,} parâmetros")
    print(model)
    
    # Data
    train_loader, val_loader, test_loader = get_mnist_loaders(batch_size=256)
    
    # Otimizador + Scheduler
    EPOCHS = 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    # T_max = total steps = epochs * batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS * len(train_loader), eta_min=1e-6
    )
    
    # Trainer
    trainer = Trainer(model, train_loader, val_loader, optimizer, scheduler, grad_clip=1.0)
    
    # Treino
    history = trainer.fit(epochs=EPOCHS, log_every=1)
    
    # Teste final
    test_metrics = trainer.evaluate(test_loader)
    print(f"\n🏁 Test: Loss={test_metrics['loss']:.4f} Acc={test_metrics['acc']:.4f}")
    
    # Salvar checkpoint
    torch.save({
        'model_state': model.state_dict(),
        'config': config,
        'optimizer_state': optimizer.state_dict(),
        'history': history,
    }, 'mlp_mnist.pt')
    print("✅ Checkpoint salvo em mlp_mnist.pt")


if __name__ == '__main__':
    main()