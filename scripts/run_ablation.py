#!/usr/bin/env python3
"""v2 消融：只动损失权重与历史预算，不动数据划分与可见标签。

官方版本按「关掉哪个旧组件」组织（node SSL / subgraph SSL / 时间编码 / 边属性 / 单关系），
v2 的四项辅助损失与图预算本身就不同，因此这里改成：

* ``full``              四项辅助损失全开
* ``no_node_ssl``       节点一致性权重 0
* ``no_subgraph_ssl``   方向对齐权重 0
* ``no_vicreg``         方差项 + 协方差项权重 0
* ``supervised_only``   四项全 0（等价于纯监督）
* ``budget_10``         历史预算 b 从配置值降到 10（只测图大小的影响）
"""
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

ABLATIONS: dict[str, dict[str, float]] = {
    "full": {},
    "no_node_ssl": {"loss.node_weight": 0.0},
    "no_subgraph_ssl": {"loss.subgraph_weight": 0.0},
    "no_vicreg": {"loss.variance_weight": 0.0, "loss.covariance_weight": 0.0},
    "supervised_only": {
        "loss.node_weight": 0.0,
        "loss.subgraph_weight": 0.0,
        "loss.variance_weight": 0.0,
        "loss.covariance_weight": 0.0,
    },
    "budget_10": {"graph.history_candidates": 10},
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DEHGAT-v2 component ablations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="results/ablation")
    parser.add_argument("--seed", type=int, default=0)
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
        artifacts = train_dehgat(dataset, config, output_dir / name, device, args.seed)
        row = {"variant": name, **artifacts.test_metrics}
        rows.append(row)
        print(json.dumps(row, indent=2))

    pd.DataFrame(rows).to_csv(output_dir / "ablation_metrics.csv", index=False)


if __name__ == "__main__":
    main()
