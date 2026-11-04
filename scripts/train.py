#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import json
from pathlib import Path

from dehgat.config import load_config
from dehgat.data import ReviewFraudDataset, SyntheticTemporalDataset, TemporalIEEECISDataset
from dehgat.training import train_dehgat
from dehgat.utils import environment_summary, resolve_device, set_seed, write_json


def build_dataset(config: dict, seed: int, label_rate: float | None):
    name = config["dataset"]["name"]
    if name == "synthetic":
        return SyntheticTemporalDataset(config, seed)
    if name in {"ieee_cis", "ieee_cis_hf"}:
        rate = 0.10 if label_rate is None else label_rate
        return TemporalIEEECISDataset(config, seed, rate)
    if name in {"yelpchi", "amazon"}:
        return ReviewFraudDataset(config, seed, label_rate)
    raise ValueError(f"Unknown dataset: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DEHGAT")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--label-rate", type=float)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 717))
    set_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    dataset = build_dataset(config, seed, args.label_rate)
    output_dir = Path(args.output_dir or config["output_dir"]) / f"seed_{seed}"
    artifacts = train_dehgat(dataset, config, output_dir, device, seed)
    write_json(environment_summary(), output_dir / "environment.json")
    print(json.dumps(artifacts.test_metrics, indent=2))


if __name__ == "__main__":
    main()
