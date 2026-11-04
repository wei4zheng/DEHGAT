#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from dehgat.config import load_config
from dehgat.data import ReviewFraudDataset, SyntheticTemporalDataset, TemporalIEEECISDataset
from dehgat.training import train_dehgat
from dehgat.utils import ensure_dir, resolve_device, set_seed


def build_dataset(config: dict, seed: int, label_rate: float):
    name = config["dataset"]["name"]
    if name in {"ieee_cis", "ieee_cis_hf"}:
        return TemporalIEEECISDataset(config, seed, label_rate)
    if name in {"yelpchi", "amazon"}:
        return ReviewFraudDataset(config, seed, label_rate)
    smoke = copy.deepcopy(config)
    smoke["dataset"]["label_rate"] = label_rate
    return SyntheticTemporalDataset(smoke, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate visible-label rates")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="results/label_rates")
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(str(config.get("device", "auto")))
    label_rates = config["dataset"].get("label_rates", [0.01, 0.05, 0.10, 0.20, 1.0])
    seeds = config["training"].get("seeds", [config.get("seed", 717)])
    output_dir = ensure_dir(args.output_dir)
    rows = []

    for label_rate in label_rates:
        for seed in seeds:
            set_seed(int(seed))
            dataset = build_dataset(config, int(seed), float(label_rate))
            run_dir = output_dir / f"label_{label_rate:.2f}" / f"seed_{seed}"
            artifacts = train_dehgat(dataset, config, run_dir, device, int(seed))
            row = {
                "label_rate": float(label_rate),
                "seed": int(seed),
                **artifacts.test_metrics,
            }
            rows.append(row)
            print(json.dumps(row, indent=2))

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "label_rate_runs.csv", index=False)
    numeric = [column for column in frame.columns if column not in {"label_rate", "seed"}]
    summary = frame.groupby("label_rate")[numeric].agg(["mean", "std"])
    summary.to_csv(output_dir / "label_rate_summary.csv")


if __name__ == "__main__":
    main()
