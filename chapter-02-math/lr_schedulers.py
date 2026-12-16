import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

def plot_scheduler(scheduler, optimizer, steps=1000, title=""):
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    plt.plot(lrs)
    plt.title(title)
    plt.xlabel('Step')
    plt.ylabel('LR')
    plt.grid(True, alpha=0.3)

def make_scheduler(name, optimizer):
    """Cria scheduler novo para evitar reutilização de estado."""
    if name == "Constant":
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    elif name == "Linear Decay":
        return optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.01, total_iters=1000)
    elif name == "Cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-6)
    elif name == "Cosine + Warmup":
        return optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=100),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=900, eta_min=1e-6)
            ],
            milestones=[100]
        )
    elif name == "OneCycle":
        return optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=1000, pct_start=0.3)
    elif name == "ReduceOnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)
    raise ValueError(f"Unknown scheduler: {name}")

# Model dummy
model = torch.nn.Linear(10, 2)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
scheduler_names = ["Constant", "Linear Decay", "Cosine", "Cosine + Warmup", "OneCycle", "ReduceOnPlateau"]

for (name, ax) in zip(scheduler_names, axes.flat):
    # Criar optimizer e scheduler FRESCOS para cada gráfico
    model = torch.nn.Linear(10, 2)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    sched = make_scheduler(name, optimizer)
    
    lrs = []
    for step in range(1000):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        if isinstance(sched, optim.lr_scheduler.ReduceLROnPlateau):
            # Métrica dummy que melhora depois estabiliza (simula plateau real)
            metric = 1.0 / (1.0 + step * 0.01) + 0.01 * np.random.randn()
            sched.step(metric)
        else:
            sched.step()
    ax.plot(lrs)
    ax.set_title(name)
    ax.set_xlabel('Step')
    ax.set_ylabel('LR')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lr_schedules.png', dpi=150)
print("✅ lr_schedules.png salvo")