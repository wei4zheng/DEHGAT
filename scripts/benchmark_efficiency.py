#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from dehgat.config import load_config
from dehgat.data import (
    ReviewFraudDataset,
    SyntheticTemporalDataset,
    TemporalIEEECISDataset,
    make_graph_builder,
)
from dehgat.models import DEHGAT
from dehgat.utils import ensure_dir, resolve_device, set_seed


def build_dataset(config: dict, seed: int):
    name = config["dataset"]["name"]
    if name in {"ieee_cis", "ieee_cis_hf"}:
        return TemporalIEEECISDataset(config, seed, 0.10)
    if name in {"yelpchi", "amazon"}:
        return ReviewFraudDataset(config, seed, 0.10)
    return SyntheticTemporalDataset(config, seed)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure streaming batch latency and throughput")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", default="results/efficiency")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config.get("seed", 717))
    set_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    dataset = build_dataset(config, seed)
    builder = make_graph_builder(dataset, config)
    graph_cfg = config.get("graph", {})
    model = DEHGAT(
        input_dims=builder.input_dims,
        num_fields=builder.num_fields,
        hidden_dim=int(graph_cfg["hidden_dim"]),
        num_layers=int(graph_cfg["layers"]),
        num_heads=int(graph_cfg["heads"]),
        edge_attr_dim=int(config.get("model", {}).get("edge_attr_dim", 3)),
        time_frequencies=int(graph_cfg["time_frequencies"]),
        relation_dim=int(graph_cfg["relation_dim"]),
        subgraph_dim=int(graph_cfg["subgraph_dim"]),
        subgraph_hidden=int(graph_cfg["subgraph_hidden"]),
        negative_slope=float(graph_cfg.get("negative_slope", 0.2)),
    ).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    test_indices = dataset.indices("test")
    rng = np.random.default_rng(seed)

    for _ in range(args.warmup):
        chosen = rng.choice(test_indices, size=args.batch_size, replace=False)
        batch = builder.sample_batch(chosen).to(device)
        with torch.no_grad():
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()

    sampling_ms: list[float] = []
    inference_ms: list[float] = []
    end_to_end_ms: list[float] = []
    nodes: list[int] = []
    edges: list[int] = []
    for _ in range(args.repeats):
        chosen = rng.choice(test_indices, size=args.batch_size, replace=False)
        total_start = time.perf_counter()
        sampling_start = time.perf_counter()
        batch = builder.sample_batch(chosen)
        sampling_end = time.perf_counter()
        batch = batch.to(device)
        inference_start = time.perf_counter()
        with torch.no_grad():
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_end = time.perf_counter()
        sampling_ms.append((sampling_end - sampling_start) * 1000.0)
        inference_ms.append((inference_end - inference_start) * 1000.0)
        end_to_end_ms.append((inference_end - total_start) * 1000.0)
        nodes.append(batch.num_nodes)
        edges.append(batch.num_edges)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    total_seconds = sum(end_to_end_ms) / 1000.0
    throughput = args.repeats * args.batch_size / max(total_seconds, 1e-9)
    result = {
        "device": str(device),
        "batch_size": args.batch_size,
        "warmup_iterations": args.warmup,
        "measurement_iterations": args.repeats,
        "parameters": parameter_count,
        "mean_nodes": float(np.mean(nodes)),
        "mean_edges": float(np.mean(edges)),
        "sampling_mean_ms": float(np.mean(sampling_ms)),
        "inference_mean_ms": float(np.mean(inference_ms)),
        "end_to_end_p50_ms": percentile(end_to_end_ms, 50),
        "end_to_end_p95_ms": percentile(end_to_end_ms, 95),
        "end_to_end_p99_ms": percentile(end_to_end_ms, 99),
        "transactions_per_second": throughput,
    }
    output_dir = ensure_dir(args.output_dir)
    with (output_dir / "efficiency.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    pd.DataFrame(
        {
            "sampling_ms": sampling_ms,
            "inference_ms": inference_ms,
            "end_to_end_ms": end_to_end_ms,
            "nodes": nodes,
            "edges": edges,
        }
    ).to_csv(output_dir / "efficiency_runs.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
