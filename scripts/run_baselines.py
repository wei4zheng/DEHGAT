#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dehgat.config import load_config
from dehgat.data import ReviewFraudDataset, SyntheticTemporalDataset, TemporalIEEECISDataset
from dehgat.metrics import choose_threshold, compute_metrics
from dehgat.models.baselines import build_sklearn_baseline, positive_probability
from dehgat.utils import ensure_dir, set_seed


def build_dataset(config: dict, seed: int):
    name = config["dataset"]["name"]
    if name == "synthetic":
        return SyntheticTemporalDataset(config, seed)
    if name in {"ieee_cis", "ieee_cis_hf"}:
        return TemporalIEEECISDataset(config, seed, label_rate=1.0)
    return ReviewFraudDataset(config, seed, label_rate=1.0)


def tabular_arrays(dataset):
    if hasattr(dataset.data, "transaction_x"):
        return dataset.data.transaction_x, dataset.data.labels
    if hasattr(dataset.data, "transaction_features"):
        return np.asarray(dataset.data.transaction_features), np.asarray(dataset.data.labels)
    return dataset.data.features, dataset.data.labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tabular fraud baselines")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic_regression", "random_forest", "xgboost", "lightgbm"],
    )
    parser.add_argument("--seed", type=int, default=717)
    parser.add_argument("--output-dir", default="results/baselines")
    args = parser.parse_args()
    set_seed(args.seed)
    config = load_config(args.config)
    dataset = build_dataset(config, args.seed)
    features, labels = tabular_arrays(dataset)
    train_indices = dataset.indices("train")
    validation_indices = dataset.indices("validation")
    test_indices = dataset.indices("test")
    output_dir = ensure_dir(args.output_dir)
    rows = []

    for model_name in args.models:
        model = build_sklearn_baseline(model_name, args.seed)
        model.fit(features[train_indices], labels[train_indices])
        validation_probability = positive_probability(model, features[validation_indices])
        threshold = choose_threshold(labels[validation_indices], validation_probability)
        test_probability = positive_probability(model, features[test_indices])
        metrics = compute_metrics(
            labels[test_indices],
            test_probability,
            threshold,
            calibration_bins=int(config["metrics"]["calibration_bins"]),
        )
        row = {"model": model_name, **metrics.to_dict()}
        rows.append(row)
        np.savez_compressed(
            output_dir / f"{model_name}_predictions.npz",
            id=test_indices,
            label=labels[test_indices],
            probability=test_probability,
        )
        print(json.dumps(row, indent=2))

    pd.DataFrame(rows).to_csv(output_dir / "baseline_metrics.csv", index=False)


if __name__ == "__main__":
    main()
