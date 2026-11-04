from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from dehgat.metrics import choose_threshold, compute_metrics
from dehgat.models.dehgat import DEHGAT
from dehgat.utils import ensure_dir, write_json
from .ema import EMATeacher
from .losses import (
    cosine_subgraph_consistency,
    info_nce_subgraph_loss,
    pseudo_label_loss,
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


def iter_batches(indices: np.ndarray, batch_size: int, rng: np.random.Generator):
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    for start in range(0, len(shuffled), batch_size):
        yield shuffled[start : start + batch_size]


def _positive_weight(labels: np.ndarray, labeled_mask: np.ndarray, train_indices: np.ndarray) -> float:
    visible = train_indices[labeled_mask[train_indices]]
    visible_labels = labels[visible]
    positives = max(1, int((visible_labels == 1).sum()))
    negatives = max(1, int((visible_labels == 0).sum()))
    return float(negatives / positives)


def _subgraph_loss(
    method: str,
    first: torch.Tensor,
    second: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if method == "cosine":
        return cosine_subgraph_consistency(first, second, mask)
    if method == "info_nce":
        return info_nce_subgraph_loss(first, second, mask, temperature)
    raise ValueError(f"Unknown subgraph loss: {method}")


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    identifiers: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch = dataset.sample_batch(batch_indices).to(device)
        output = model(batch)
        probabilities.append(output.probabilities.cpu().numpy())
        labels.append(batch.target_label.cpu().numpy())
        identifiers.append(batch_indices.copy())
    return {
        "id": np.concatenate(identifiers),
        "label": np.concatenate(labels).astype(np.int64),
        "probability": np.concatenate(probabilities),
    }


def train_dehgat(
    dataset,
    config: dict,
    output_dir: str | Path,
    device: torch.device,
    seed: int,
) -> TrainingArtifacts:
    training_config = config["training"]
    model_config = config["model"]
    ssl_config = config["semi_supervised"]
    output_path = ensure_dir(output_dir)

    model = DEHGAT(
        input_dims=dataset.input_dims,
        num_relations=dataset.num_relations,
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        num_heads=int(model_config["num_heads"]),
        edge_attr_dim=int(model_config["edge_attr_dim"]),
        time_frequencies=int(model_config["time_frequencies"]),
        dropout=float(model_config["dropout"]),
        negative_slope=float(model_config["negative_slope"]),
        classifier_dropout=float(model_config["classifier_dropout"]),
    ).to(device)
    teacher = EMATeacher(model, momentum=float(ssl_config["ema_momentum"]))
    teacher.model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    train_indices = dataset.indices("train")
    validation_indices = dataset.indices("validation")
    test_indices = dataset.indices("test")
    positive_weight = _positive_weight(
        dataset.data.labels, dataset.data.labeled_mask, train_indices
    )
    rng = np.random.default_rng(seed)
    best_score = -np.inf
    best_state = None
    best_teacher_state = None
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        epoch_start = time.perf_counter()
        loss_total = 0.0
        loss_supervised = 0.0
        loss_node = 0.0
        loss_subgraph = 0.0
        selected_pseudo = 0
        batches = 0

        for batch_indices in iter_batches(
            train_indices, int(training_config["batch_size"]), rng
        ):
            weak_batch = dataset.sample_batch(
                batch_indices,
                feature_mask_rate=float(ssl_config["weak_feature_mask"]),
                edge_drop_rate=float(ssl_config["weak_edge_drop"]),
                seed=int(rng.integers(0, 2**31 - 1)),
            ).to(device)
            strong_batch = dataset.sample_batch(
                batch_indices,
                feature_mask_rate=float(ssl_config["strong_feature_mask"]),
                edge_drop_rate=float(ssl_config["strong_edge_drop"]),
                seed=int(rng.integers(0, 2**31 - 1)),
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            student_output = model(strong_batch)
            labeled_mask = strong_batch.target_is_labeled
            supervised_loss = weighted_binary_cross_entropy(
                student_output.logits[labeled_mask],
                strong_batch.target_label[labeled_mask],
                positive_weight,
            )
            node_loss = student_output.logits.new_tensor(0.0)
            subgraph_loss = student_output.logits.new_tensor(0.0)

            if epoch > int(ssl_config["warmup_epochs"]):
                with torch.no_grad():
                    teacher_output = teacher.model(weak_batch)
                unlabeled_mask = ~strong_batch.target_is_labeled
                node_loss, selected = pseudo_label_loss(
                    student_output.probabilities,
                    teacher_output.probabilities,
                    unlabeled_mask,
                    float(ssl_config["pseudo_label_threshold"]),
                )
                selected_pseudo += int(selected.sum().item())
                subgraph_loss = _subgraph_loss(
                    str(ssl_config["subgraph_loss"]),
                    student_output.subgraph_embeddings,
                    teacher_output.subgraph_embeddings,
                    unlabeled_mask,
                    float(ssl_config["contrastive_temperature"]),
                )

            total_loss = (
                supervised_loss
                + float(ssl_config["node_loss_weight"]) * node_loss
                + float(ssl_config["subgraph_loss_weight"]) * subgraph_loss
            )
            if not total_loss.requires_grad:
                continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training_config["gradient_clip_norm"])
            )
            optimizer.step()
            teacher.update(model)

            loss_total += float(total_loss.detach().cpu())
            loss_supervised += float(supervised_loss.detach().cpu())
            loss_node += float(node_loss.detach().cpu())
            loss_subgraph += float(subgraph_loss.detach().cpu())
            batches += 1

        validation_predictions = predict_dataset(
            teacher.model,
            dataset,
            validation_indices,
            int(training_config["batch_size"]),
            device,
        )
        threshold = choose_threshold(
            validation_predictions["label"], validation_predictions["probability"]
        )
        validation_metrics = compute_metrics(
            validation_predictions["label"],
            validation_predictions["probability"],
            threshold,
            calibration_bins=int(config["metrics"]["calibration_bins"]),
        )
        epoch_record = {
            "epoch": float(epoch),
            "loss": loss_total / max(1, batches),
            "supervised_loss": loss_supervised / max(1, batches),
            "node_loss": loss_node / max(1, batches),
            "subgraph_loss": loss_subgraph / max(1, batches),
            "selected_pseudo_labels": float(selected_pseudo),
            "validation_auprc": validation_metrics.auprc,
            "validation_auroc": validation_metrics.auroc,
            "validation_fraud_f1": validation_metrics.fraud_f1,
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(epoch_record)

        if validation_metrics.auprc > best_score:
            best_score = validation_metrics.auprc
            best_state = copy.deepcopy(model.state_dict())
            best_teacher_state = copy.deepcopy(teacher.model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= int(training_config["patience"]):
                break

    if best_state is None or best_teacher_state is None:
        raise RuntimeError("Training ended without a valid model state")
    model.load_state_dict(best_state)
    teacher.model.load_state_dict(best_teacher_state)

    validation_predictions = predict_dataset(
        teacher.model,
        dataset,
        validation_indices,
        int(training_config["batch_size"]),
        device,
    )
    threshold = choose_threshold(
        validation_predictions["label"], validation_predictions["probability"]
    )
    validation_metrics = compute_metrics(
        validation_predictions["label"],
        validation_predictions["probability"],
        threshold,
        calibration_bins=int(config["metrics"]["calibration_bins"]),
    )
    test_predictions = predict_dataset(
        teacher.model,
        dataset,
        test_indices,
        int(training_config["batch_size"]),
        device,
    )
    test_metrics = compute_metrics(
        test_predictions["label"],
        test_predictions["probability"],
        threshold,
        calibration_bins=int(config["metrics"]["calibration_bins"]),
    )

    torch.save(teacher.model.state_dict(), output_path / "best_teacher.pt")
    write_json(history, output_path / "training_history.json")
    write_json(validation_metrics.to_dict(), output_path / "validation_metrics.json")
    write_json(test_metrics.to_dict(), output_path / "test_metrics.json")
    np.savez_compressed(output_path / "validation_predictions.npz", **validation_predictions)
    np.savez_compressed(output_path / "test_predictions.npz", **test_predictions)

    return TrainingArtifacts(
        model=model,
        teacher=teacher.model,
        threshold=threshold,
        history=history,
        validation_metrics=validation_metrics.to_dict(),
        test_metrics=test_metrics.to_dict(),
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
    )
