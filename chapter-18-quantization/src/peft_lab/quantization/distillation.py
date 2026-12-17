"""
Knowledge Distillation: Logit KD, Feature KD, Progressive, MiniLM, PKD
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List


# ---------------------------------------------------------
# LOGIT-BASED KD (Hinton et al., 2015)
# ---------------------------------------------------------
@dataclass
class DistillationConfig:
    temperature: float = 4.0
    alpha: float = 0.5  # Weight for KD loss
    hard_label_weight: float = 0.5

class KnowledgeDistillation:
    def __init__(self, teacher_model, student_model, config: DistillationConfig):
        self.teacher = teacher_model
        self.student = student_model
        self.config = config

        # Freeze teacher
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.student.parameters(), lr=5e-5, weight_decay=0.01
        )

    def kd_loss(self, student_logits, teacher_logits, labels=None):
        """
        KD Loss = alpha * CE(hard) + (1-alpha) * T^2 * KL(teacher || student)
        """
        T = self.config.temperature

        # Soft labels (teacher)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)

        # KL divergence
        kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
        kl_loss = kl_loss * (T ** 2)

        # Hard labels loss
        if labels is not None:
            ce_loss = F.cross_entropy(student_logits, labels)
            loss = self.config.alpha * kl_loss + self.config.hard_label_weight * ce_loss
        else:
            loss = kl_loss

        return loss

    def train_step(self, batch):
        input_ids = batch['input_ids']
        labels = batch.get('labels')

        with torch.no_grad():
            teacher_outputs = self.teacher(input_ids=batch['input_ids'])
            teacher_logits = teacher_outputs.logits

        student_outputs = self.student(input_ids=input_ids)
        student_logits = student_outputs.logits

        loss = self.kd_loss(student_logits, teacher_logits, labels)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()


# ---------------------------------------------------------
# FEATURE-BASED KD (Hint Loss, FitNets)
# ---------------------------------------------------------
class FeatureKD:
    """
    Feature-based Knowledge Distillation (Hint Loss)
    """

    def __init__(self, teacher, student, hint_layers: List[int] = None):
        self.teacher = teacher
        self.student = student
        self.hint_layers = hint_layers or [-2, -1]  # Last 2 layers

        # Projection layers se dims diferentes
        self.projections = nn.ModuleDict()
        for i in self.hint_layers:
            t_dim = teacher.config.hidden_size
            s_dim = student.config.hidden_size
            if t_dim != s_dim:
                self.projections[str(i)] = nn.Linear(s_dim, t_dim)

    def feature_loss(self, student_hidden, teacher_hidden):
        """MSE between hidden states"""
        loss = 0
        for i, layer_idx in enumerate(self.hint_layers):
            t_h = teacher_hidden[layer_idx]
            s_h = student_hidden[layer_idx]

            if str(i) in self.projections:
                s_h = self.projections[str(i)](s_h)

            loss += F.mse_loss(s_h, t_h.detach())

        return loss / len(self.hint_layers)


# ---------------------------------------------------------
# PROGRESSIVE KD (Layer-wise)
# ---------------------------------------------------------
class ProgressiveKD:
    """
    Progressive KD: Distill layer by layer
    Treina student layer-by-layer imitando teacher
    """

    def __init__(self, teacher, student):
        self.teacher = teacher
        self.student = student

        # Freeze teacher
        for p in teacher.parameters():
            p.requires_grad = False

    def progressive_train(self, dataloader, epochs_per_layer: int = 1):
        """Treina layer por layer"""
        n_layers = self.student.config.num_hidden_layers

        for layer_idx in range(n_layers):
            # Freeze all student layers except current
            for name, param in self.student.named_parameters():
                if f"layer.{layer_idx}." in name or "embed" in name or "norm" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            # Train this layer
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.student.parameters()),
                lr=1e-4
            )

            for epoch in range(epochs_per_layer):
                for batch in dataloader:
                    # Forward teacher
                    with torch.no_grad():
                        t_out = self.teacher(**batch, output_hidden_states=True)

                    # Forward student
                    s_out = self.student(**batch, output_hidden_states=True)

                    # Match hidden states at this layer
                    loss = F.mse_loss(
                        s_out.hidden_states[layer_idx],
                        t_out.hidden_states[layer_idx].detach()
                    )

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()


# ---------------------------------------------------------
# MINILM (Wang et al., 2020) - Deep Self-Attention Distillation
# ---------------------------------------------------------
class MiniLMDistillation:
    """
    MiniLM: Deep Self-Attention Distillation
    Match: Attention matrices + Hidden states
    """

    def __init__(self, teacher, student):
        self.teacher = teacher
        self.student = student
        self.teacher.eval()

    def compute_losses(self, student_out, teacher_out):
        losses = {}

        # Attention loss (all layers)
        attn_loss = 0
        for s_attn, t_attn in zip(student_out.attentions, teacher_out.attentions):
            # s_attn, t_attn: (B, H, L, L)
            # Compute head-wise correlation matrices
            s_flat = s_attn.flatten(2)  # (B, H, L*L)
            t_flat = t_attn.flatten(2)

            # Correlation matrix: (H, H)
            s_corr = torch.matmul(s_flat, s_flat.transpose(-2, -1))
            t_corr = torch.matmul(t_flat, t_flat.transpose(-2, -1))

            loss += F.mse_loss(s_corr, t_corr.detach())
        losses['attention'] = attn_loss / len(student_out.attentions)

        # Hidden state loss (last layer)
        losses['hidden'] = F.mse_loss(
            student_out.hidden_states[-1],
            teacher_out.hidden_states[-1].detach()
        )

        # Relation loss (attention head relations)
        rel_loss = self.relation_loss(student_out.attentions, teacher_out.attentions)
        losses['relation'] = rel_loss

        return losses

    def relation_loss(self, student_attns, teacher_attns):
        """Match attention head relations"""
        loss = 0
        for s_attn, t_attn in zip(student_attns, teacher_attns):
            # s_attn: (B, H, L, L)
            s_flat = s_attn.flatten(2)  # (B, H, L*L)
            t_flat = t_attn.flatten(2)

            # Correlation matrix: (H, H)
            s_corr = torch.matmul(s_flat, s_flat.transpose(-2, -1))
            t_corr = torch.matmul(t_flat, t_flat.transpose(-2, -1))

            loss += F.mse_loss(s_corr, t_corr.detach())

        return loss / len(teacher_attns)


# ---------------------------------------------------------
# PKD (Patient Knowledge Distillation) - Sun et al., 2019
# ---------------------------------------------------------
class PatientKD:
    """
    PKD: Patient Knowledge Distillation
    Multi-teacher, multi-step distillation
    """

    def __init__(self, teachers: List[nn.Module], student: nn.Module):
        self.teachers = teachers
        self.student = student

        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad = False

    def multi_teacher_loss(self, student_logits, teacher_logits_list: List[torch.Tensor], labels):
        """
        Multi-ensemble de varios teachers
        """
        # Average teacher logits
        avg_teacher_logits = torch.stack(teacher_logits_list).mean(dim=0)

        # Standard KD loss
        return self.kd_loss(student_logits, avg_teacher_logits, labels)

    def kd_loss(self, student_logits, teacher_logits, labels, T=4.0):
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        return F.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * T**2
