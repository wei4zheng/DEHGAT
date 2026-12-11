"""v2 训练循环：两视图同预算 + 类控一致性 + 方向对齐 + 投影正则 + EMA 教师。

对外契约与官方 `trainer.py` 完全一致：``train_dehgat(dataset, config, output_dir, device, seed)``
返回同名的 ``TrainingArtifacts``，落盘文件名也一样（``best_teacher.pt`` /
``training_history.json`` / ``validation_metrics.json`` / ``test_metrics.json`` /
``*_predictions.npz``），所以 ``scripts/train.py``、``run_label_rates.py`` 不用改一行。

三处内部改动：

1. 图不再由 ``dataset.sample_batch`` 出，而是由 ``data/v2_graph.make_graph_builder``
   按统一预算 ``b`` 构造（弱/强视图共用同一 ``H_if``）；
2. 损失换成 v2 的四项（式 24 / 26—27 / 30 / 31—33），辅助项按 ``omega`` 线性爬坡；
3. 优化器按参数形状分组：矩阵参数带 weight decay，bias / LayerNorm / 残差尺度免罚。
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from dehgat.data.v2_graph import make_graph_builder
from dehgat.metrics import choose_threshold, compute_metrics
from dehgat.models.dehgat import DEHGAT
from dehgat.utils import ensure_dir, write_json

from .ema import EMATeacher
from .losses import (
    class_controlled_consistency,
    direction_alignment,
    projection_regularizers,
    weighted_binary_cross_entropy,
)


@dataclass
class TrainingArtifacts:
    model: nn.Module
    teacher: nn.Module
    threshold: float
    history: list[dict[str, float]]
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    validation_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]


# --------------------------------------------------------------------- 工具函数


def _cfg(block: dict, key: str, default):
    value = block.get(key, default)
    return default if value is None else value


def _eval_indices(dataset, split: str, config: dict, seed: int) -> np.ndarray:
    """评估索引；``eval_fraction`` / ``test_fraction`` < 1 时按类别分层抽样（大时序集必需）。"""
    indices = np.asarray(dataset.indices(split), dtype=np.int64)
    key = "test_fraction" if split == "test" else "eval_fraction"
    fraction = float(_cfg(config.get("training", {}), key, 1.0))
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
def predict_dataset(
    model: nn.Module,
    builder,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    positive_weight: float = 1.0,
) -> dict[str, np.ndarray]:
    """对给定中心逐批打分；返回 ``id / label / probability`` 三列（与官方一致）。"""
    was_training = model.training
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    identifiers: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        batch = builder.sample_batch(chunk).to(device)
        output = model(batch, positive_weight)
        probabilities.append(output.probabilities.cpu().numpy())
        labels.append(batch.target_label.cpu().numpy())
        identifiers.append(np.asarray(chunk).copy())
    model.train(was_training)
    return {
        "id": np.concatenate(identifiers),
        "label": np.concatenate(labels).astype(np.int64),
        "probability": np.concatenate(probabilities),
    }


@torch.no_grad()
def pseudo_label_diagnostics(
    model: nn.Module, builder, indices: np.ndarray, config: dict, w_plus: float, device
) -> dict[str, float | int | None]:
    """附录口径：在验证集上按训练弱视图协议统计接收数与分标签精度。"""
    loss_cfg = config.get("loss", {})
    tau = float(_cfg(loss_cfg, "pseudo_positive_threshold", 0.95))
    views = config.get("views", {}).get("weak", {})
    edge_drop = float(_cfg(views, "historical_edge_pair_drop", 0.05))
    feature_mask = float(_cfg(views, "non_target_coordinate_mask", 0.05))
    was_training = model.training
    model.eval()
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for start in range(0, len(indices), 128):
        chunk = indices[start : start + 128]
        batch = builder.sample_batch(
            chunk, edge_drop=edge_drop, feature_mask=feature_mask, seed=12345 + start
        ).to(device)
        output = model(batch, w_plus)
        scores.append(output.probabilities.cpu().numpy())
        labels.append(batch.target_label.cpu().numpy())
    model.train(was_training)
    q = np.concatenate(scores)
    y = np.concatenate(labels).astype(np.int64)
    pos = q >= tau
    neg = q <= 1.0 - tau
    return {
        "n": int(len(y)),
        "accept_pos": int(pos.sum()),
        "accept_neg": int(neg.sum()),
        "coverage_pos": float(pos.mean()),
        "coverage_neg": float(neg.mean()),
        "precision_pos": float(y[pos].mean()) if pos.any() else None,
        "precision_neg": float(1.0 - y[neg].mean()) if neg.any() else None,
        "recall_pos": float((y[pos] == 1).sum() / max(1, int((y == 1).sum()))),
    }


def _metrics_block(result) -> dict[str, float | int]:
    """把 ``MetricResult`` 摊平成论文表口径，并补负类 F1（式：2TN/(2TN+FP+FN)）。"""
    tn, fp, fn, tp = int(result.tn), int(result.fp), int(result.fn), int(result.tp)
    legit = 0.0 if (2 * tn + fp + fn) == 0 else 2.0 * tn / (2 * tn + fp + fn)
    block = result.to_dict()
    block["legit_f1"] = float(legit)
    return block


# --------------------------------------------------------------------- 主流程


def train_dehgat(
    dataset,
    config: dict,
    output_dir: str | Path,
    device: torch.device,
    seed: int,
) -> TrainingArtifacts:
    graph_cfg = config.get("graph", {})
    loss_cfg = config.get("loss", {})
    train_cfg = config.get("training", {})
    views_cfg = config.get("views", {})
    output_path = ensure_dir(output_dir)

    builder = make_graph_builder(dataset, config)
    hidden_dim = int(_cfg(graph_cfg, "hidden_dim", 64))
    model = DEHGAT(
        input_dims=builder.input_dims,
        num_fields=builder.num_fields,
        hidden_dim=hidden_dim,
        num_layers=int(_cfg(graph_cfg, "layers", 2)),
        num_heads=int(_cfg(graph_cfg, "heads", 4)),
        edge_attr_dim=int(config.get("model", {}).get("edge_attr_dim", 3)),
        time_frequencies=int(_cfg(graph_cfg, "time_frequencies", 16)),
        relation_dim=int(_cfg(graph_cfg, "relation_dim", 32)),
        subgraph_dim=int(_cfg(graph_cfg, "subgraph_dim", 32)),
        subgraph_hidden=int(_cfg(graph_cfg, "subgraph_hidden", 128)),
        window=float(_cfg(graph_cfg, "history_window_seconds", 1.0)),
        center_skip=bool(_cfg(graph_cfg, "center_skip", False)),
    ).to(device)
    teacher = EMATeacher(model, momentum=float(_cfg(train_cfg, "ema_decay", 0.999)))
    teacher.model.to(device)

    # weight decay 只作用于矩阵参数；bias / LayerNorm 仿射 / 残差尺度 gamma 免罚。
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(_cfg(train_cfg, "weight_decay", 1e-4))},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(_cfg(train_cfg, "learning_rate", 1e-3)),
        betas=tuple(_cfg(train_cfg, "adam_betas", (0.9, 0.999))),
        eps=float(_cfg(train_cfg, "adam_eps", 1e-8)),
    )

    train_indices = np.asarray(dataset.indices("train"), dtype=np.int64)
    validation_indices = _eval_indices(dataset, "validation", config, seed)
    test_indices = _eval_indices(dataset, "test", config, seed)

    labeled_mask = np.asarray(dataset.data.labeled_mask, dtype=bool)
    labels_all = np.asarray(dataset.data.labels, dtype=np.int64)
    visible = train_indices[labeled_mask[train_indices]]
    hidden = train_indices[~labeled_mask[train_indices]]
    positives = max(1, int((labels_all[visible] == 1).sum()))
    negatives = max(1, int((labels_all[visible] == 0).sum()))
    w_plus = float(negatives / positives)
    shift = math.log(w_plus)

    sup_batch = int(_cfg(train_cfg, "supervised_batch_size", 256))
    n_lab = int(_cfg(train_cfg, "labeled_centers_per_step", 64))
    n_unlab = min(
        int(_cfg(train_cfg, "unlabeled_centers_per_step", 192)), max(1, len(hidden))
    )
    step_cap = int(_cfg(train_cfg, "steps_per_epoch", 0))
    if len(hidden) == 0:
        natural_steps = max(1, math.ceil(len(visible) / sup_batch))
    elif step_cap > 0:
        natural_steps = step_cap
    else:
        natural_steps = max(1, math.ceil(len(hidden) / max(1, n_unlab)))
    if step_cap > 0:
        steps_per_epoch = min(natural_steps, step_cap)
    else:
        steps_per_epoch = natural_steps

    warmup_steps = int(_cfg(train_cfg, "warmup_epochs", 0)) * steps_per_epoch
    ramp_steps = max(1, int(_cfg(train_cfg, "ramp_epochs", 1)) * steps_per_epoch)
    aux_enabled = (
        len(hidden) > 0
        and (
            float(_cfg(loss_cfg, "node_weight", 1.0)) > 0
            or float(_cfg(loss_cfg, "subgraph_weight", 1.0)) > 0
            or float(_cfg(loss_cfg, "variance_weight", 1.0)) > 0
            or float(_cfg(loss_cfg, "covariance_weight", 1.0)) > 0
        )
    )
    n_min = float(_cfg(loss_cfg, "node_min_count", 8))
    pl_pos = float(_cfg(loss_cfg, "pseudo_positive_weight", 1.0))
    pl_neg = float(_cfg(loss_cfg, "pseudo_negative_weight", 0.25))
    tau = float(_cfg(loss_cfg, "pseudo_positive_threshold", 0.95))
    weak = views_cfg.get("weak", {})
    strong = views_cfg.get("strong", {})
    weak_drop = float(_cfg(weak, "historical_edge_pair_drop", 0.05))
    weak_mask = float(_cfg(weak, "non_target_coordinate_mask", 0.05))
    strong_drop = float(_cfg(strong, "historical_edge_pair_drop", 0.15))
    strong_mask = float(_cfg(strong, "non_target_coordinate_mask", 0.20))

    rng = np.random.default_rng(seed)
    global_step = 0
    synced = False
    best_score = -np.inf
    best_state = None
    best_teacher_state = None
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(_cfg(train_cfg, "epochs", 30)) + 1):
        model.train()
        epoch_start = time.perf_counter()
        totals = {"loss": 0.0, "sup": 0.0, "node": 0.0, "sub": 0.0, "var": 0.0, "cov": 0.0}
        accept_pos = accept_neg = seen_unlabeled = 0
        batches = 0

        full_supervised = len(hidden) == 0
        if full_supervised:
            epoch_pool = rng.permutation(visible)
            if step_cap > 0:
                epoch_pool = epoch_pool[: step_cap * sup_batch]
            step_size = sup_batch
        else:
            need = steps_per_epoch * n_unlab
            epoch_pool = rng.choice(
                hidden, size=min(need, len(hidden)), replace=need > len(hidden)
            )
            step_size = n_unlab

        for start in range(0, len(epoch_pool), step_size):
            chunk = epoch_pool[start : start + step_size]
            if len(chunk) == 0:
                continue
            if full_supervised:
                labeled_batch = chunk
                targets = chunk
            else:
                labeled_batch = rng.choice(
                    visible, size=min(n_lab, len(visible)), replace=True
                )
                targets = np.concatenate([labeled_batch, chunk])

            global_step += 1
            if (not synced) and global_step == warmup_steps + 1:
                teacher.model.load_state_dict(copy.deepcopy(model.state_dict()))
                synced = True
            omega = 0.0
            if global_step > warmup_steps:
                omega = min(1.0, (global_step - warmup_steps) / ramp_steps)

            # 强视图：学生；弱视图：教师（同预算 b，只差边对丢弃与输入遮蔽）
            student_batch = builder.sample_batch(
                targets,
                edge_drop=strong_drop,
                feature_mask=strong_mask,
                seed=int(rng.integers(0, 2**31 - 1)),
            ).to(device)
            student = model(student_batch, w_plus)
            n_labeled = len(labeled_batch)
            sup_loss = weighted_binary_cross_entropy(
                student.logits[:n_labeled], student_batch.target_label[:n_labeled], w_plus
            )

            node_loss = sup_loss.new_tensor(0.0)
            sub_loss = sup_loss.new_tensor(0.0)
            var_loss = sup_loss.new_tensor(0.0)
            cov_loss = sup_loss.new_tensor(0.0)

            if omega > 0 and aux_enabled:
                unlab_student = student.logits[n_labeled:]
                raw_student = student.raw_projection[n_labeled:]
                unit_student = student.unit_projection[n_labeled:]
                if unlab_student.numel() > 0:
                    weak_batch = builder.sample_batch(
                        chunk,
                        edge_drop=weak_drop,
                        feature_mask=weak_mask,
                        seed=int(rng.integers(0, 2**31 - 1)),
                    ).to(device)
                    with torch.no_grad():
                        teacher_out = teacher.model(weak_batch, w_plus)
                    node_loss, counts = class_controlled_consistency(
                        unlab_student,
                        teacher_out.logits,
                        shift,
                        tau,
                        n_min=n_min,
                        lambda_pos=pl_pos,
                        lambda_neg=pl_neg,
                    )
                    sub_loss = direction_alignment(unit_student, teacher_out.unit_projection)
                    var_loss, cov_loss, _ = projection_regularizers(
                        raw_student,
                        float(_cfg(loss_cfg, "variance_target", 1.0)),
                        float(_cfg(loss_cfg, "variance_eps", 1e-4)),
                    )
                    accept_pos += counts["accept_pos"]
                    accept_neg += counts["accept_neg"]
                    seen_unlabeled += counts["n"]

            total = sup_loss + omega * (
                float(_cfg(loss_cfg, "node_weight", 1.0)) * node_loss
                + float(_cfg(loss_cfg, "subgraph_weight", 1.0)) * sub_loss
                + float(_cfg(loss_cfg, "variance_weight", 1.0)) * var_loss
                + float(_cfg(loss_cfg, "covariance_weight", 1.0)) * cov_loss
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(_cfg(train_cfg, "gradient_clip", 5.0))
            )
            optimizer.step()
            teacher.update(model)

            totals["loss"] += float(total.detach().cpu())
            totals["sup"] += float(sup_loss.detach().cpu())
            totals["node"] += float(node_loss.detach().cpu())
            totals["sub"] += float(sub_loss.detach().cpu())
            totals["var"] += float(var_loss.detach().cpu())
            totals["cov"] += float(cov_loss.detach().cpu())
            batches += 1

        validation_predictions = predict_dataset(
            teacher.model,
            builder,
            validation_indices,
            int(_cfg(train_cfg, "eval_batch_size", 256)),
            device,
            w_plus,
        )
        threshold = choose_threshold(
            validation_predictions["label"], validation_predictions["probability"]
        )
        validation_metrics = compute_metrics(
            validation_predictions["label"],
            validation_predictions["probability"],
            threshold,
            calibration_bins=int(config.get("metrics", {}).get("calibration_bins", 15)),
        )
        record = {
            "epoch": float(epoch),
            "loss": totals["loss"] / max(1, batches),
            "supervised_loss": totals["sup"] / max(1, batches),
            "node_loss": totals["node"] / max(1, batches),
            "subgraph_loss": totals["sub"] / max(1, batches),
            "variance_loss": totals["var"] / max(1, batches),
            "covariance_loss": totals["cov"] / max(1, batches),
            "accept_pos_rate": accept_pos / max(1, seen_unlabeled),
            "accept_neg_rate": accept_neg / max(1, seen_unlabeled),
            "validation_auprc": validation_metrics.auprc,
            "validation_auroc": validation_metrics.auroc,
            "validation_fraud_f1": validation_metrics.fraud_f1,
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(record)

        if validation_metrics.auprc > best_score:
            best_score = validation_metrics.auprc
            best_state = copy.deepcopy(model.state_dict())
            best_teacher_state = copy.deepcopy(teacher.model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= int(_cfg(train_cfg, "patience", 12)):
                break

    if best_state is None or best_teacher_state is None:
        raise RuntimeError("Training ended without a valid model state")
    model.load_state_dict(best_state)
    teacher.model.load_state_dict(best_teacher_state)

    validation_predictions = predict_dataset(
        teacher.model,
        builder,
        validation_indices,
        int(_cfg(train_cfg, "eval_batch_size", 256)),
        device,
        w_plus,
    )
    threshold = choose_threshold(
        validation_predictions["label"], validation_predictions["probability"]
    )
    validation_metrics = compute_metrics(
        validation_predictions["label"],
        validation_predictions["probability"],
        threshold,
        calibration_bins=int(config.get("metrics", {}).get("calibration_bins", 15)),
    )
    test_predictions = predict_dataset(
        teacher.model,
        builder,
        test_indices,
        int(_cfg(train_cfg, "eval_batch_size", 256)),
        device,
        w_plus,
    )
    test_metrics = compute_metrics(
        test_predictions["label"],
        test_predictions["probability"],
        threshold,
        calibration_bins=int(config.get("metrics", {}).get("calibration_bins", 15)),
    )
    pseudo_report = pseudo_label_diagnostics(
        teacher.model, builder, validation_indices[:20000], config, w_plus, device
    )

    summary = {
        "method_version": "DEHGAT-v2",
        "seed": int(seed),
        "positive_weight": w_plus,
        "threshold": float(threshold),
        "hidden_centers": int(len(hidden)),
        "labeled_centers": int(len(visible)),
        "steps_per_epoch": int(steps_per_epoch),
        "epochs_ran": len(history),
        "best_validation_auprc": float(best_score),
        "history_budget_b": int(builder.b),
        "num_fields": int(builder.num_fields),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "eval_fraction": float(_cfg(train_cfg, "eval_fraction", 1.0)),
        "test_fraction": float(_cfg(train_cfg, "test_fraction", 1.0)),
        "pseudo_label_diagnostics": pseudo_report,
        "validation_metrics": _metrics_block(validation_metrics),
        "test_metrics": _metrics_block(test_metrics),
    }

    torch.save(teacher.model.state_dict(), output_path / "best_teacher.pt")
    write_json(history, output_path / "training_history.json")
    write_json(_metrics_block(validation_metrics), output_path / "validation_metrics.json")
    write_json(_metrics_block(test_metrics), output_path / "test_metrics.json")
    write_json(summary, output_path / "run_summary.json")
    np.savez_compressed(output_path / "validation_predictions.npz", **validation_predictions)
    np.savez_compressed(output_path / "test_predictions.npz", **test_predictions)

    return TrainingArtifacts(
        model=model,
        teacher=teacher.model,
        threshold=threshold,
        history=history,
        validation_metrics=_metrics_block(validation_metrics),
        test_metrics=_metrics_block(test_metrics),
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
    )
