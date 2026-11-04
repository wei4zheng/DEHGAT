from __future__ import annotations

import torch
from torch.nn import functional as F


def weighted_binary_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    positive_weight: float,
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_tensor(0.0)
    pos_weight = torch.tensor(positive_weight, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def pseudo_label_loss(
    student_probabilities: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    unlabeled_mask: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    confidence = torch.maximum(teacher_probabilities, 1.0 - teacher_probabilities)
    selected = unlabeled_mask & (confidence >= threshold)
    if not selected.any():
        return student_probabilities.new_tensor(0.0), selected
    pseudo_labels = (teacher_probabilities[selected] >= 0.5).float()
    loss = F.binary_cross_entropy(student_probabilities[selected], pseudo_labels)
    return loss, selected


def cosine_subgraph_consistency(
    first_view: torch.Tensor,
    second_view: torch.Tensor,
    sample_mask: torch.Tensor,
) -> torch.Tensor:
    if not sample_mask.any():
        return first_view.new_tensor(0.0)
    first = F.normalize(first_view[sample_mask], dim=-1)
    second = F.normalize(second_view[sample_mask], dim=-1)
    return (1.0 - (first * second).sum(dim=-1)).mean()


def info_nce_subgraph_loss(
    first_view: torch.Tensor,
    second_view: torch.Tensor,
    sample_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if sample_mask.sum() < 2:
        return first_view.new_tensor(0.0)
    first = F.normalize(first_view[sample_mask], dim=-1)
    second = F.normalize(second_view[sample_mask], dim=-1)
    logits = first @ second.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )
