from __future__ import annotations

import numpy as np

from dehgat.metrics import choose_threshold, compute_metrics


def test_metric_bundle() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.02, 0.10, 0.35, 0.55, 0.80, 0.95])
    threshold = choose_threshold(labels, probabilities)
    metrics = compute_metrics(labels, probabilities, threshold)
    assert 0.0 <= metrics.auprc <= 1.0
    assert 0.0 <= metrics.auroc <= 1.0
    assert 0.0 <= metrics.ece <= 1.0
    assert metrics.tp + metrics.tn + metrics.fp + metrics.fn == len(labels)
