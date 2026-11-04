#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def save_roc_pr(prediction_path: Path, output_dir: Path) -> None:
    data = np.load(prediction_path)
    labels = data["label"]
    probability = data["probability"]

    figure, axis = plt.subplots(figsize=(6.2, 5.0))
    RocCurveDisplay.from_predictions(labels, probability, ax=axis)
    axis.set_title("Receiver operating characteristic")
    figure.tight_layout()
    figure.savefig(output_dir / "roc_curve.png", dpi=300)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 5.0))
    PrecisionRecallDisplay.from_predictions(labels, probability, ax=axis)
    axis.set_title("Precision–recall curve")
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall_curve.png", dpi=300)
    plt.close(figure)

    observed, predicted = calibration_curve(labels, probability, n_bins=15, strategy="quantile")
    figure, axis = plt.subplots(figsize=(6.2, 5.0))
    axis.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    axis.plot(predicted, observed, marker="o", label="Model")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed fraud frequency")
    axis.set_title("Reliability curve")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "reliability_curve.png", dpi=300)
    plt.close(figure)


def save_label_rate(path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(path)
    summary = frame.groupby("label_rate")["auprc"].agg(["mean", "std"]).reset_index()
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.errorbar(
        summary["label_rate"] * 100.0,
        summary["mean"],
        yerr=summary["std"].fillna(0.0),
        marker="o",
        capsize=4,
    )
    axis.set_xlabel("Visible training labels (%)")
    axis.set_ylabel("AUPRC")
    axis.set_title("Label efficiency")
    figure.tight_layout()
    figure.savefig(output_dir / "label_rate_auprc.png", dpi=300)
    plt.close(figure)


def save_rolling(path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(path)
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.plot(frame["window"], frame["auprc"], marker="o")
    axis.set_xlabel("Consecutive test window")
    axis.set_ylabel("AUPRC")
    axis.set_title("Out-of-time performance")
    axis.set_xticks(frame["window"])
    figure.tight_layout()
    figure.savefig(output_dir / "rolling_window_auprc.png", dpi=300)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create result figures from saved files")
    parser.add_argument("--predictions")
    parser.add_argument("--label-rates")
    parser.add_argument("--rolling-windows")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.predictions:
        save_roc_pr(Path(args.predictions), output_dir)
    if args.label_rates:
        save_label_rate(Path(args.label_rates), output_dir)
    if args.rolling_windows:
        save_rolling(Path(args.rolling_windows), output_dir)


if __name__ == "__main__":
    main()
