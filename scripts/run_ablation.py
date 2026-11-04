#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import copy
import json

import pandas as pd

from dehgat.config import load_config
from dehgat.data import ReviewFraudDataset, SyntheticTemporalDataset, TemporalIEEECISDataset
from dehgat.training import train_dehgat
from dehgat.utils import ensure_dir, resolve_device, set_seed


ABLATIONS = {
    "full": {},
    "no_node_ssl": {"semi_supervised.node_loss_weight": 0.0},
    "no_subgraph_ssl": {"semi_supervised.subgraph_loss_weight": 0.0},
    "supervised_only": {
        "semi_supervised.node_loss_weight": 0.0,
        "semi_supervised.subgraph_loss_weight": 0.0,
    },
    "no_time_encoding": {"model.time_frequencies": 1, "runtime.zero_time": True},
    "no_edge_attributes": {"runtime.zero_edge_attributes": True},
    "single_relation": {"runtime.single_relation": True},
}


def assign(config: dict, dotted_key: str, value) -> None:
    cursor = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def build_dataset(config: dict, seed: int):
    name = config["dataset"]["name"]
    if name in {"ieee_cis", "ieee_cis_hf"}:
        return TemporalIEEECISDataset(config, seed, 0.10)
    if name in {"yelpchi", "amazon"}:
        return ReviewFraudDataset(config, seed, 0.10)
    return SyntheticTemporalDataset(config, seed)


def patch_dataset(dataset, runtime: dict):
    original = dataset.sample_batch

    def sample_batch(*args, **kwargs):
        batch = original(*args, **kwargs)
        if runtime.get("zero_time"):
            batch.edge_time_delta.zero_()
        if runtime.get("zero_edge_attributes"):
            batch.edge_attr.zero_()
        if runtime.get("single_relation"):
            batch.edge_type.zero_()
        return batch

    dataset.sample_batch = sample_batch
    if runtime.get("single_relation"):
        dataset.num_relations = 1
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DEHGAT component ablations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="results/ablation")
    parser.add_argument("--seed", type=int, default=717)
    args = parser.parse_args()
    base = load_config(args.config)
    output_dir = ensure_dir(args.output_dir)
    device = resolve_device(str(base.get("device", "auto")))
    rows = []

    for name, changes in ABLATIONS.items():
        config = copy.deepcopy(base)
        for key, value in changes.items():
            assign(config, key, value)
        set_seed(args.seed)
        dataset = build_dataset(config, args.seed)
        dataset = patch_dataset(dataset, config.get("runtime", {}))
        artifacts = train_dehgat(
            dataset,
            config,
            output_dir / name,
            device,
            args.seed,
        )
        row = {"variant": name, **artifacts.test_metrics}
        rows.append(row)
        print(json.dumps(row, indent=2))

    pd.DataFrame(rows).to_csv(output_dir / "ablation_metrics.csv", index=False)


if __name__ == "__main__":
    main()
