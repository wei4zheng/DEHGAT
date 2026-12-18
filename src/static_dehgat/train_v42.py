#!/usr/bin/env python3
"""DEHGAT v4.2 训练与评估（静态 / 时序双适配）。

DEHGAT 训练入口（论文方法第 3 章）；
本脚本是 v4.2 规范（``DEHGAT_v4_2_method_EN_revised.md``）的并行实现：

* 双流采样：每步 64 个可见标签中心（有放回）+ 192 个无标签中心（每 epoch 无放回分块）；
* 五项损失：式 (24) 加权 BCE、式 (27) 类控节点一致性、式 (30) 方向对齐、
  式 (32)(33) 原始投影方差/协方差；式 (34) 用 ω(t) 只乘一次；
* 式 (27) 的类控：``L_node = λ_pl,+ L_+ + λ_pl,- L_-``，分母 ``max(n_c, n_min)``，
  默认 ``n_min=8``、``λ_pl,+=1``、``λ_pl,-=0.25``；
* EMA μ=0.999，``T_warm+1`` 前硬复制学生到教师（式 (35)）；
* 全部评估与阈值选择使用权重校正分数 q = sigmoid(ℓ − log w₊)（式 (23)(36)）；
* 优化器按 v4.2 §3.5.2 分组：weight decay 只打矩阵参数，bias / LayerNorm / γ 免罚；
* 诊断：伪标签接收数、原始均值/总方差/方向总方差、图规模与
  「统计口径 c 与图内可见历史 |H| 的比值」（对应审查报告 A1）。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch.nn import functional as F

from dehgat.config import load_config
from dehgat.data import ReviewFraudDataset
from dehgat.metrics import choose_threshold, compute_metrics
from dehgat.training.ema import EMATeacher
from dehgat.utils import set_seed

from graph_v42 import V42Batch, V42GraphBuilder
from builders import make_builder, make_dataset
from model_v42 import DEHGATV42
from paths import CKPT_DIR, CONFIG_DIR, pick_device


# ----------------------------- 式 (24)(27)(30)(32)(33) -----------------------------


def supervised_loss(logits: torch.Tensor, labels: torch.Tensor, w_plus: float) -> torch.Tensor:
    """式 (24)：加权 BCE，用 softplus 展开，数值稳定。"""
    if logits.numel() == 0:
        return logits.new_tensor(0.0)
    return (w_plus * labels * F.softplus(-logits) + (1.0 - labels) * F.softplus(logits)).mean()


def node_consistency(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    shift: float,
    tau: float,
    n_min: float = 8.0,
    lambda_pos: float = 1.0,
    lambda_neg: float = 0.25,
) -> tuple[torch.Tensor, dict[str, int]]:
    """式 (26)(27)：教师弱视图给标签，学生强视图拟合，按类控幅。

    分母是 ``max(n_c, n_min)``，因此某一类被接受的样本少于 ``n_min`` 时，该类对总损失的
    贡献按 ``n_c / n_min`` 线性缩小；两类各自的均值项再按 ``λ_pl,+`` / ``λ_pl,-`` 加权相加。
    空集一侧分子为 0、整项为 0，不会出现 0/0；``B_u=∅`` 时两项都为 0。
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
    loss = lambda_pos * loss_pos + lambda_neg * loss_neg
    return loss, {"n": n, "accept_pos": accept_pos, "accept_neg": accept_neg}


def direction_alignment(
    student_unit: torch.Tensor, teacher_unit: torch.Tensor
) -> torch.Tensor:
    """式 (30)：1 − sg(ŝ^w)ᵀ ŝ^s。"""
    if student_unit.numel() == 0:
        return student_unit.new_tensor(0.0)
    return (1.0 - (teacher_unit.detach() * student_unit).sum(dim=-1)).mean()


def projection_regularizers(
    raw: torch.Tensor, v0: float, eps_v: float
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """式 (31)—(33)：总体方差、原始协方差非对角平方。"""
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
    cov_loss = (off ** 2).sum() / float(d_s)
    unit = raw32 / raw32.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_dir = ((unit - unit.mean(dim=0)) ** 2).sum(dim=1).mean()
    stats = {
        "m_raw": float(mean.norm().item()),
        "v_raw": float(diag.sum().item()),
        "v_dir": float(v_dir.item()),
    }
    return var_loss, cov_loss, stats


# ----------------------------- 采样与评估 -----------------------------


def metrics_block(result) -> dict[str, float | int]:
    """把官方 ``MetricResult`` 摊平成表格口径，并补出正/负类各自的 F1。

    论文表要 8 列：AUPRC / AUROC / macro-F1 / Fraud-Precision / Fraud-Recall /
    Legitimate-F1 / Fraud-F1 / Recall@FPR=1%。官方只给前三项与欺诈类，负类 F1 由混淆矩阵补：
    ``Legit-F1 = 2·TN / (2·TN + FP + FN)``。
    """
    tn, fp, fn, tp = int(result.tn), int(result.fp), int(result.fn), int(result.tp)
    legit_f1 = 0.0 if (2 * tn + fp + fn) == 0 else 2.0 * tn / (2 * tn + fp + fn)
    return {
        "auprc": float(result.auprc),
        "auroc": float(result.auroc),
        "macro_f1": float(result.macro_f1),
        "fraud_precision": float(result.fraud_precision),
        "fraud_recall": float(result.fraud_recall),
        "fraud_f1": float(result.fraud_f1),
        "legit_f1": float(legit_f1),
        "recall_at_fpr_1pct": float(result.recall_at_fpr_1pct),
        "brier": float(result.brier_score),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def build_loader(dataset, config, label_rate: float):
    """按数据集类型分派：静态关系图 / 时序交易流，输出同一个 V42Batch。"""
    return make_builder(dataset, config)


def eval_split(dataset, split: str, config: dict, seed: int) -> np.ndarray:
    """评估索引；``eval_fraction < 1`` 时按固定种子分层抽子集（大时序集必需）。

    Amazon / YelpChi 默认 1.0，行为与旧版逐位一致；IEEE-CIS 验证集 11.8 万条，
    全量评估每 epoch 要 4 分钟，实际只能抽子集。抽样是**分层**的，保证正例比例不变，
    抽样比例写入结果记录，避免误读成全量验证。

    ``test`` 的抽样由 ``training.test_fraction`` 单独控制，默认 1.0；只在冒烟时调小。
    """
    indices = np.asarray(dataset.indices(split), dtype=np.int64)
    key = "test_fraction" if split == "test" else "eval_fraction"
    fraction = float(config.get("training", {}).get(key, 1.0))
    if fraction >= 1.0 or indices.size == 0:
        return indices
    labels = np.asarray(dataset.labels(indices), dtype=np.int64)
    rng = np.random.default_rng(seed * 7919 + 17)
    keep: list[np.ndarray] = []
    for cls in (0, 1):
        pool = indices[labels == cls]
        if pool.size == 0:
            continue
        count = max(1, int(round(pool.size * fraction)))
        keep.append(rng.choice(pool, size=min(count, pool.size), replace=False))
    return np.sort(np.concatenate(keep)) if keep else indices[:1]


@torch.no_grad()
def predict(model, builder: V42GraphBuilder, indices, batch_size: int, device, w_plus: float):
    was_training = model.training
    model.eval()
    scores, labels = [], []
    shift = math.log(max(w_plus, 1e-12))
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        batch = builder.sample_batch(chunk).to(device)
        out = model(batch, w_plus)
        scores.append(torch.sigmoid(out["logits"] - shift).cpu().numpy())
        labels.append(batch.target_label.cpu().numpy())
    model.train(was_training)
    return np.concatenate(labels).astype(np.int64), np.concatenate(scores)


@torch.no_grad()
def pseudo_label_diagnostics(model, builder, indices, config, w_plus, device):
    """附录 C.1：在验证集上按训练弱视图协议统计接收数与分标签精度。"""
    tau = float(config["loss"]["pseudo_positive_threshold"])
    negative_bound = float(config["loss"]["pseudo_negative_score_upper_bound"])
    was_training = model.training
    model.eval()
    shift = math.log(max(w_plus, 1e-12))
    rows = {"label": [], "q": []}
    for start in range(0, len(indices), 128):
        chunk = indices[start : start + 128]
        batch = builder.sample_batch(
            chunk,
            edge_drop=float(config["views"]["weak"]["historical_edge_pair_drop"]),
            feature_mask=float(config["views"]["weak"]["non_target_coordinate_mask"]),
            seed=12345 + start,
        ).to(device)
        out = model(batch, w_plus)
        rows["q"].append(torch.sigmoid(out["logits"] - shift).cpu().numpy())
        rows["label"].append(batch.target_label.cpu().numpy())
    q = np.concatenate(rows["q"])
    y = np.concatenate(rows["label"]).astype(np.int64)
    pos = q >= tau
    neg = q <= negative_bound
    report = {
        "n": int(len(y)),
        "accept_pos": int(pos.sum()),
        "accept_neg": int(neg.sum()),
        "coverage_pos": float(pos.mean()),
        "coverage_neg": float(neg.mean()),
        "precision_pos": float(y[pos].mean()) if pos.any() else None,
        "precision_neg": float(1.0 - y[neg].mean()) if neg.any() else None,
        "recall_pos": float((y[pos] == 1).sum() / max(1, int((y == 1).sum()))),
        "positives_total": int((y == 1).sum()),
    }
    model.train(was_training)
    return report


# ----------------------------- 训练主流程 -----------------------------


def train_v42(dataset, config, seed: int, device, label_rate: float, variant: str, out_dir: Path):
    graph_cfg = config["graph"]
    loss_cfg = config["loss"]
    train_cfg = config["training"]
    views = config["views"]

    builder = build_loader(dataset, config, label_rate)
    input_dims = builder.input_dims
    model = DEHGATV42(
        input_dims=input_dims,
        num_fields=builder.num_fields,
        hidden_dim=int(graph_cfg["hidden_dim"]),
        num_layers=int(graph_cfg["layers"]),
        num_heads=int(graph_cfg["heads"]),
        edge_attr_dim=3,
        time_frequencies=int(graph_cfg["time_frequencies"]),
        relation_dim=int(graph_cfg["relation_dim"]),
        subgraph_dim=int(graph_cfg["subgraph_dim"]),
        subgraph_hidden=int(graph_cfg["subgraph_hidden"]),
        center_skip=bool(graph_cfg.get("center_skip", False)),
    ).to(device)
    teacher = EMATeacher(model, momentum=float(train_cfg["ema_decay"]))
    teacher.model.to(device)
    # v4.2 §3.5.2：weight decay 只作用于矩阵参数；bias、LayerNorm 仿射与残差尺度 γ 免罚。
    # 投影头 bias b_{2,m} 落在免罚组，与论文「共同平移方向不受优化器抑制」的表述一致：
    # 式 (30) 的退化解只能由损失本身排除，不能指望 weight decay 兜底。
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(train_cfg["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg["adam_betas"]),
        eps=float(train_cfg["adam_eps"]),
    )

    train_indices = dataset.indices("train")
    visible = train_indices[dataset.data.labeled_mask[train_indices]]
    hidden = train_indices[~dataset.data.labeled_mask[train_indices]]
    labels_all = dataset.data.labels
    positives = max(1, int((labels_all[visible] == 1).sum()))
    negatives = max(1, int((labels_all[visible] == 0).sum()))
    w_plus = float(negatives / positives)
    shift = math.log(w_plus)

    n_lab = int(train_cfg["labeled_centers_per_step"])
    n_unlab = min(int(train_cfg["unlabeled_centers_per_step"]), max(1, len(hidden)))
    if len(hidden) == 0:
        # η=1：v4.2 §3.5.2 的纯监督口径，S_epoch = ceil(|I_tr| / 256)
        steps_per_epoch = max(
            1, math.ceil(len(visible) / int(train_cfg.get("supervised_batch_size", 256)))
        )
        # 大数据集按 steps_per_epoch 截断步预算时，记录的是**实际**步数（否则会写成一遍的步数）
        cap_steps = int(train_cfg.get("steps_per_epoch", 0) or 0)
        if cap_steps > 0:
            steps_per_epoch = min(steps_per_epoch, cap_steps)
    else:
        steps_per_epoch = int(train_cfg.get("steps_per_epoch", 0) or 0) or max(
            1, math.ceil(len(hidden) / n_unlab)
        )
    warmup_steps = int(train_cfg["warmup_epochs"]) * steps_per_epoch
    ramp_steps = max(1, int(train_cfg["ramp_epochs"]) * steps_per_epoch)

    aux_enabled = variant != "supervised_only"
    weights = {
        "node": float(loss_cfg["node_weight"]),
        "sub": float(loss_cfg["subgraph_weight"]),
        "var": float(loss_cfg["variance_weight"]),
        "cov": float(loss_cfg["covariance_weight"]),
    }
    # 式 (27) 的三个类控参数：n_min、λ_pl,+、λ_pl,-
    n_min = float(loss_cfg.get("node_min_count", 8.0))
    pl_pos = float(loss_cfg.get("pseudo_positive_weight", 1.0))
    pl_neg = float(loss_cfg.get("pseudo_negative_weight", 0.25))
    if not aux_enabled:
        weights = {key: 0.0 for key in weights}

    rng = np.random.default_rng(seed)
    global_step = 0
    synced = False
    best_auprc = -np.inf
    best_state = None
    best_teacher = None
    patience = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        started = time.perf_counter()
        # η=1：没有隐藏标签池，按 v4.2 §3.5.2 走纯监督路径——打乱可见中心、每批 256。
        full_supervised = len(hidden) == 0
        if full_supervised:
            sup_batch = int(train_cfg.get("supervised_batch_size", 256))
            epoch_pool = rng.permutation(visible)
            step_size = sup_batch
            # 大数据集（IEEE 训练段 35 万）按需截断步预算；截断量写进结果记录。
            cap = int(train_cfg.get("steps_per_epoch", 0) or 0)
            if cap > 0:
                epoch_pool = epoch_pool[: cap * step_size]
        else:
            # 每 epoch 的步数：不设上限时走一遍全部无标签池（Amazon 的行为，约 25 步）；
            # IEEE-CIS 的无标签池有 35 万条，走一遍是 1843 步 ≈ 20 分钟，
            # 因此大时序集用 training.steps_per_epoch 固定步数，每步另抽无标签中心。
            epoch_steps = int(train_cfg.get("steps_per_epoch", 0) or 0)
            if epoch_steps > 0:
                need = epoch_steps * n_unlab
                epoch_hidden = rng.choice(
                    hidden, size=min(need, len(hidden)), replace=need > len(hidden)
                )
            else:
                epoch_hidden = rng.permutation(hidden)
            epoch_pool = epoch_hidden
            step_size = n_unlab
        totals = {"loss": 0.0, "sup": 0.0, "node": 0.0, "sub": 0.0, "var": 0.0, "cov": 0.0}
        accept_pos = accept_neg = seen_unlabeled = 0
        batches = 0
        stats_acc: dict[str, list[float]] = {"m_raw": [], "v_raw": [], "v_dir": []}

        for start in range(0, len(epoch_pool), step_size):
            chunk = epoch_pool[start : start + step_size]
            if full_supervised:
                labeled_batch = chunk
                targets = chunk
            else:
                labeled_batch = rng.choice(visible, size=min(n_lab, len(visible)), replace=True)
                targets = np.concatenate([labeled_batch, chunk])

            global_step += 1
            if (not synced) and global_step == warmup_steps + 1:
                teacher.model.load_state_dict(copy.deepcopy(model.state_dict()))
                synced = True

            omega = 0.0
            if global_step > warmup_steps:
                omega = min(1.0, (global_step - warmup_steps) / ramp_steps)

            # 两视图共用同一候选预算 b，只在边对丢弃与输入遮蔽上不同（v4.2 §3.2.2）
            student_batch = builder.sample_batch(
                targets,
                edge_drop=float(views["strong"]["historical_edge_pair_drop"]),
                feature_mask=float(views["strong"]["non_target_coordinate_mask"]),
                seed=int(rng.integers(0, 2**31 - 1)),
            ).to(device)
            student = model(student_batch, w_plus)
            n_labeled = len(labeled_batch)
            student_logits = student["logits"]
            sup = supervised_loss(
                student_logits[:n_labeled],
                student_batch.target_label[:n_labeled],
                w_plus,
            )

            node_loss = sup.new_tensor(0.0)
            sub_loss = sup.new_tensor(0.0)
            var_loss = sup.new_tensor(0.0)
            cov_loss = sup.new_tensor(0.0)

            if omega > 0 and aux_enabled and len(chunk) > 0:
                unlab_student = student_logits[n_labeled:]
                raw_student = student["raw_projection"][n_labeled:]
                unit_student = student["unit_projection"][n_labeled:]

                weak_batch = builder.sample_batch(
                    chunk,
                    edge_drop=float(views["weak"]["historical_edge_pair_drop"]),
                    feature_mask=float(views["weak"]["non_target_coordinate_mask"]),
                    seed=int(rng.integers(0, 2**31 - 1)),
                ).to(device)
                with torch.no_grad():
                    teacher_out = teacher.model(weak_batch, w_plus)

                node_loss, counts = node_consistency(
                    unlab_student,
                    teacher_out["logits"],
                    shift,
                    float(loss_cfg["pseudo_positive_threshold"]),
                    n_min=n_min,
                    lambda_pos=pl_pos,
                    lambda_neg=pl_neg,
                )
                sub_loss = direction_alignment(unit_student, teacher_out["unit_projection"])
                var_loss, cov_loss, stats = projection_regularizers(
                    raw_student, float(loss_cfg["variance_target"]), float(loss_cfg["variance_eps"])
                )
                for key, value in stats.items():
                    stats_acc[key].append(value)
                accept_pos += counts["accept_pos"]
                accept_neg += counts["accept_neg"]
                seen_unlabeled += counts["n"]

            total = sup + omega * (
                weights["node"] * node_loss
                + weights["sub"] * sub_loss
                + weights["var"] * var_loss
                + weights["cov"] * cov_loss
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["gradient_clip"]))
            optimizer.step()
            teacher.update(model)

            totals["loss"] += float(total.detach())
            totals["sup"] += float(sup.detach())
            totals["node"] += float(node_loss.detach())
            totals["sub"] += float(sub_loss.detach())
            totals["var"] += float(var_loss.detach())
            totals["cov"] += float(cov_loss.detach())
            batches += 1

        val_labels, val_scores = predict(
            teacher.model, builder, eval_split(dataset, "validation", config, seed),
            int(train_cfg["eval_batch_size"]), device, w_plus,
        )
        threshold = choose_threshold(val_labels, val_scores)
        val_metrics = compute_metrics(val_labels, val_scores, threshold)
        record = {
            "epoch": epoch,
            "loss": totals["loss"] / max(1, batches),
            "sup": totals["sup"] / max(1, batches),
            "node": totals["node"] / max(1, batches),
            "sub": totals["sub"] / max(1, batches),
            "var": totals["var"] / max(1, batches),
            "cov": totals["cov"] / max(1, batches),
            "accept_pos_rate": accept_pos / max(1, seen_unlabeled),
            "accept_neg_rate": accept_neg / max(1, seen_unlabeled),
            "m_raw": float(np.mean(stats_acc["m_raw"])) if stats_acc["m_raw"] else 0.0,
            "v_raw": float(np.mean(stats_acc["v_raw"])) if stats_acc["v_raw"] else 0.0,
            "v_dir": float(np.mean(stats_acc["v_dir"])) if stats_acc["v_dir"] else 0.0,
            "val_auprc": float(val_metrics.auprc),
            "val_auroc": float(val_metrics.auroc),
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        print(json.dumps({"event": "epoch", **record}), flush=True)

        improved = val_metrics.auprc > best_auprc
        if improved:
            best_auprc = float(val_metrics.auprc)
            best_state = copy.deepcopy(model.state_dict())
            best_teacher = copy.deepcopy(teacher.model.state_dict())
            patience = 0
        elif epoch > int(train_cfg["warmup_epochs"]) + int(train_cfg["ramp_epochs"]):
            patience += 1
            if patience >= int(train_cfg["patience"]):
                break

    if best_state is None or best_teacher is None:
        raise RuntimeError("训练结束但未得到有效检查点")
    model.load_state_dict(best_state)
    teacher.model.load_state_dict(best_teacher)
    teacher.model.eval()

    val_labels, val_scores = predict(
        teacher.model, builder, eval_split(dataset, "validation", config, seed),
        int(train_cfg["eval_batch_size"]), device, w_plus
    )
    threshold = choose_threshold(val_labels, val_scores)
    test_labels, test_scores = predict(
        teacher.model, builder, eval_split(dataset, "test", config, seed), int(train_cfg["eval_batch_size"]), device, w_plus
    )
    test_metrics = compute_metrics(test_labels, test_scores, threshold)
    # 诊断：同一检查点的学生分支，用于分离「模型没学到」与「EMA 教师滞后」
    student_test_labels, student_test_scores = predict(
        model, builder, eval_split(dataset, "test", config, seed), int(train_cfg["eval_batch_size"]), device, w_plus
    )
    student_metrics = compute_metrics(student_test_labels, student_test_scores, threshold)
    with torch.no_grad():
        param_sq = sum(float((p ** 2).sum()) for p in model.parameters())
        lag_sq = sum(
            float(((tp - sp) ** 2).sum())
            for tp, sp in zip(teacher.model.parameters(), model.parameters())
        )
    ema_lag = float(math.sqrt(lag_sq / max(param_sq, 1e-12)))
    diagnostics = pseudo_label_diagnostics(
        teacher.model, builder, eval_split(dataset, "validation", config, seed),
        config, w_plus, device
    )

    node_counts = []
    degree_ratio = []
    probe = builder.sample_batch(dataset.indices("test")[:64])
    for graph in range(probe.num_graphs):
        node_counts.append(int((probe.graph_id == graph).sum()))
    if hasattr(builder, "degree"):
        # 静态图：E[log(1+deg) - log(1+min(deg,b))] 只在探针批上统计
        for field in range(builder.num_fields):
            deg = builder.degree[field][dataset.indices("test")[:64]]
            degree_ratio.append(float(np.mean(np.log1p(deg) - np.log1p(np.minimum(deg, builder.b)))))
    elif hasattr(builder, "history_capacity_gap"):
        # 时序图：同一量按全量窗口统计口径给出
        degree_ratio = [float(value) for value in builder.history_capacity_gap()]

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(teacher.model.state_dict(), out_dir / "best_teacher_v42.pt")
    result = {
        "variant": variant,
        "seed": seed,
        "label_rate": label_rate,
        "loss_switches": {
            "lambda_node": weights["node"],
            "lambda_sub": weights["sub"],
            "lambda_var": float(loss_cfg["variance_weight"]),
            "lambda_cov": float(loss_cfg["covariance_weight"]),
            "node_min_count": n_min,
            "lambda_pl_pos": pl_pos,
            "lambda_pl_neg": pl_neg,
        },
        "epochs_ran": len(history),
        "steps_per_epoch": steps_per_epoch,
        "eval_fraction": float(train_cfg.get("eval_fraction", 1.0)),
        "test_fraction": float(train_cfg.get("test_fraction", 1.0)),
        "positive_weight": w_plus,
        "best_val_auprc": best_auprc,
        "threshold": threshold,
        "auprc": float(test_metrics.auprc),
        "auroc": float(test_metrics.auroc),
        "student_auprc": float(student_metrics.auprc),
        "student_auroc": float(student_metrics.auroc),
        "ema_lag_relative": ema_lag,
        "ema_decay": float(train_cfg["ema_decay"]),
        "fraud_f1": float(test_metrics.fraud_f1),
        "fraud_precision": float(test_metrics.fraud_precision),
        "fraud_recall": float(test_metrics.fraud_recall),
        "metrics": metrics_block(test_metrics),
        "student_metrics": metrics_block(student_metrics),
        "test_positives": int((test_labels == 1).sum()),
        "pseudo_label_diagnostics": diagnostics,
        "mean_nodes_per_graph": float(np.mean(node_counts)),
        "graph_invisible_history_log_gap": degree_ratio,
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(json.dumps({"event": "run_done", **result}, indent=2), flush=True)
    return result, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_DIR / "amazon.yaml"))
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--variants", default="full,supervised_only")
    parser.add_argument("--label-rate", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda / mps / cpu; default picks cuda > mps > cpu")
    parser.add_argument("--out", default=None, help="default: <DEHGAT_CKPT_DIR>/<dataset name>")
    parser.add_argument(
        "--feature-clip",
        default=None,
        help="IEEE-CIS only: override graph.feature_clip ('none' disables the +-10 clipping)",
    )
    parser.add_argument(
        "--history-candidates", type=int, default=None, help="override graph.history_candidates (b)"
    )
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--lambda-var", type=float, default=None)
    parser.add_argument("--lambda-cov", type=float, default=None)
    parser.add_argument("--node-min", type=float, default=None)
    parser.add_argument("--pl-pos", type=float, default=None)
    parser.add_argument("--pl-neg", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    # 官方 ReviewFraudDataset 只读取 config["model"]["edge_attr_dim"]；这里补一个兼容键，
    # 不改动官方文件。v4.2 的边属性固定为 3 维 z_{jf}。
    config.setdefault("model", {}).setdefault("edge_attr_dim", 3)
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.ema_decay is not None:
        config["training"]["ema_decay"] = float(args.ema_decay)
    if args.lambda_var is not None:
        config["loss"]["variance_weight"] = float(args.lambda_var)
    if args.lambda_cov is not None:
        config["loss"]["covariance_weight"] = float(args.lambda_cov)
    if args.node_min is not None:
        config["loss"]["node_min_count"] = float(args.node_min)
    if args.pl_pos is not None:
        config["loss"]["pseudo_positive_weight"] = float(args.pl_pos)
    if args.pl_neg is not None:
        config["loss"]["pseudo_negative_weight"] = float(args.pl_neg)
    if args.feature_clip is not None:
        clip = str(args.feature_clip).strip().lower()
        config["graph"]["feature_clip"] = None if clip in ("none", "null", "off", "0") else float(clip)
    if args.history_candidates is not None:
        config["graph"]["history_candidates"] = int(args.history_candidates)
    device = pick_device(args.device)
    out_root = Path(args.out) if args.out else CKPT_DIR / str(config["dataset"]["name"]).lower()

    print(json.dumps({
        "event": "start",
        "device": str(device),
        "torch": torch.__version__,
        "variants": args.variants,
        "label_rate": args.label_rate,
        "epochs": config["training"]["epochs"],
    }, indent=2), flush=True)

    rows = []
    for variant in args.variants.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            set_seed(seed)
            started = time.perf_counter()
            dataset = make_dataset(config, seed, args.label_rate)
            result, _ = train_v42(
                dataset, config, seed, device, args.label_rate, variant,
                out_root / variant / f"seed_{seed}",
            )
            result["total_seconds"] = time.perf_counter() - started
            rows.append(result)
            (out_root / "runs_v42.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(json.dumps({"event": "summary", "rows": rows}, indent=2), flush=True)
    (out_root / "summary_v42.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
