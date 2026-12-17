from .muP_scaling import mup_init_linear, mup_init_embedding, BASE_LR
from .scaling_laws import kaplan_loss, chinchilla_optimal_N_D, compute_optimal_loss, training_steps_from_compute

__all__ = [
    "mup_init_linear",
    "mup_init_embedding",
    "BASE_LR",
    "kaplan_loss",
    "chinchilla_optimal_N_D",
    "compute_optimal_loss",
    "training_steps_from_compute",
]