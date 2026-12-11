"""v2 损失：加权 BCE（式 24）、类控节点一致性（式 26—27）、方向对齐（式 30）、
投影正则（式 31—33）。

官方的 ``pseudo_label_loss`` / ``cosine_subgraph_consistency`` / ``info_nce_subgraph_loss``
保留在文件末尾，只为让旧脚本与旧测试仍能 import；v2 训练循环不用它们。
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


# --------------------------------------------------------------------------- 式 (24)


def weighted_binary_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    positive_weight: float,
) -> torch.Tensor:
    """式 (24)：``w+ * y * softplus(-l) + (1-y) * softplus(l)``，softplus 展开更稳。"""
    if logits.numel() == 0:
        return logits.new_tensor(0.0)
    return (
        float(positive_weight) * labels * F.softplus(-logits)
        + (1.0 - labels) * F.softplus(logits)
    ).mean()


# --------------------------------------------------------------------- 式 (26)(27)


def class_controlled_consistency(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    shift: float,
    tau: float,
    n_min: float = 8.0,
    lambda_pos: float = 1.0,
    lambda_neg: float = 0.25,
) -> tuple[torch.Tensor, dict[str, int]]:
    """式 (26)(27)：教师弱视图出硬标签，学生强视图拟合，按类控幅。

    分母取 ``max(n_c, n_min)``：某一类被接收的样本少于 ``n_min`` 时，该类贡献按
    ``n_c / n_min`` 线性缩小；空集一侧分子为 0，整项为 0，不会出现 0/0。
    """
    n = student_logits.numel()
    if n == 0:
        return student_logits.new_tensor(0.0), {"n": 0, "accept_pos": 0, "accept_neg": 0}
    with torch.no_grad():
        q_teacher = torch.sigmoid(teacher_logits - shift)
        hard = (q_teacher >= 0.5).to(student_logits.dtype)
        pos_mask = (q_teacher >= tau).to(student_logits.dtype)
        neg_mask = (q_teacher <= 1.0 - tau).to(student_logits.dtype)
        accept_pos = int(pos_mask.sum().item())
        accept_neg = int(neg_mask.sum().item())
    per_sample = F.binary_cross_entropy_with_logits(
        student_logits - shift, hard, reduction="none"
    )
    loss_pos = (per_sample * pos_mask).sum() / max(float(accept_pos), float(n_min))
    loss_neg = (per_sample * neg_mask).sum() / max(float(accept_neg), float(n_min))
    return lambda_pos * loss_pos + lambda_neg * loss_neg, {
        "n": n,
        "accept_pos": accept_pos,
        "accept_neg": accept_neg,
    }


# --------------------------------------------------------------------------- 式 (30)


def direction_alignment(
    student_unit: torch.Tensor, teacher_unit: torch.Tensor
) -> torch.Tensor:
    """式 (30)：``1 - sg(s_hat^w)^T s_hat^s``（教师侧不回传梯度）。"""
    if student_unit.numel() == 0:
        return student_unit.new_tensor(0.0)
    return (1.0 - (teacher_unit.detach() * student_unit).sum(dim=-1)).mean()


# --------------------------------------------------------------------- 式 (31)—(33)


def projection_regularizers(
    raw: torch.Tensor, v0: float, eps_v: float
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """总体方差下界 + 原始协方差非对角平方（VICReg 式 (31)—(33)）。"""
    n, d_s = raw.shape
    if n < 2:
        zero = raw.new_tensor(0.0)
        return zero, zero, {"m_raw": 0.0, "v_raw": 0.0, "v_dir": 0.0}
    raw32 = raw.to(torch.float32)
    mean = raw32.mean(dim=0)
    centered = raw32 - mean
    cov = centered.t() @ centered / float(n)
    diag = torch.diagonal(cov)
    var_loss = torch.clamp(v0 - torch.sqrt(diag + eps_v), min=0.0).mean()
    off = cov - torch.diag_embed(diag)
    cov_loss = (off**2).sum() / float(d_s)
    unit = raw32 / raw32.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_dir = ((unit - unit.mean(dim=0)) ** 2).sum(dim=1).mean()
    return var_loss, cov_loss, {
        "m_raw": float(mean.norm().item()),
        "v_raw": float(diag.sum().item()),
        "v_dir": float(v_dir.item()),
    }


# --------------------------------------------------- 兼容：官方旧损失（v2 不用）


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
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


__all__ = [
    "weighted_binary_cross_entropy",
    "class_controlled_consistency",
    "direction_alignment",
    "projection_regularizers",
    "pseudo_label_loss",
    "cosine_subgraph_consistency",
    "info_nce_subgraph_loss",
]
