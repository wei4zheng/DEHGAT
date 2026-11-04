from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class MetricResult:
    auprc: float
    auroc: float
    macro_f1: float
    fraud_precision: float
    fraud_recall: float
    fraud_f1: float
    recall_at_fpr_1pct: float
    brier_score: float
    ece: float
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.nanargmax(f1))])


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    total = len(labels)
    error = 0.0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        include_right = right == 1.0
        mask = (probabilities >= left) & (
            (probabilities <= right) if include_right else (probabilities < right)
        )
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        accuracy = float(labels[mask].mean())
        error += mask.sum() / total * abs(accuracy - confidence)
    return float(error)


def recall_at_fpr(labels: np.ndarray, probabilities: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, probabilities)
    eligible = np.flatnonzero(fpr <= target_fpr)
    if eligible.size == 0:
        return 0.0
    return float(tpr[eligible[-1]])


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    calibration_bins: int = 15,
) -> MetricResult:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return MetricResult(
        auprc=float(average_precision_score(labels, probabilities)),
        auroc=float(roc_auc_score(labels, probabilities)),
        macro_f1=float(f1_score(labels, predictions, average="macro", zero_division=0)),
        fraud_precision=float(precision_score(labels, predictions, zero_division=0)),
        fraud_recall=float(recall_score(labels, predictions, zero_division=0)),
        fraud_f1=float(f1_score(labels, predictions, zero_division=0)),
        recall_at_fpr_1pct=recall_at_fpr(labels, probabilities, 0.01),
        brier_score=float(brier_score_loss(labels, probabilities)),
        ece=expected_calibration_error(labels, probabilities, calibration_bins),
        threshold=float(threshold),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )
