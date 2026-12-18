#!/usr/bin/env python3
"""对已保存的 v4.2 检查点重算论文表口径的 8 项指标（不重新训练）。

用法::

    python src/static_dehgat/eval_metrics.py --config configs/amazon.yaml \
        --ckpt checkpoints/amazon/full/seed_0/best_teacher_v42.pt --label-rate 0.10

    python src/static_dehgat/eval_metrics.py --config configs/yelpchi.yaml \
        --ckpt checkpoints/yelpchi/full/seed_0/best_teacher_v42.pt --label-rate 0.10

阈值按规范在**验证集**上选（最大化 F1），冻结后只在 test 评估一次。
输出：AUPRC / AUROC / macro-F1 / Fraud-Precision / Fraud-Recall / Legitimate-F1 /
Fraud-F1 / Recall@FPR=1%。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # src/ (dehgat package and paths.py)
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from dehgat.config import load_config
from dehgat.metrics import choose_threshold, compute_metrics

from builders import make_builder, make_dataset
from model_v42 import DEHGATV42
from paths import pick_device
from train_v42 import eval_split, metrics_block, predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--label-rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="结果 json 路径；默认不写文件")
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("model", {}).setdefault("edge_attr_dim", 3)
    graph_cfg = config["graph"]
    train_cfg = config["training"]
    device = pick_device(args.device)

    dataset = make_dataset(config, args.seed, args.label_rate)
    builder = make_builder(dataset, config)

    train_indices = dataset.indices("train")
    visible = train_indices[dataset.data.labeled_mask[train_indices]]
    labels_all = dataset.data.labels
    positives = max(1, int((labels_all[visible] == 1).sum()))
    negatives = max(1, int((labels_all[visible] == 0).sum()))
    w_plus = float(negatives / positives)

    model = DEHGATV42(
        input_dims=builder.input_dims,
        num_fields=builder.num_fields,
        hidden_dim=int(graph_cfg["hidden_dim"]),
        num_layers=int(graph_cfg["layers"]),
        num_heads=int(graph_cfg["heads"]),
        edge_attr_dim=3,
        time_frequencies=int(graph_cfg["time_frequencies"]),
        relation_dim=int(graph_cfg["relation_dim"]),
        subgraph_dim=int(graph_cfg["subgraph_dim"]),
        subgraph_hidden=int(graph_cfg["subgraph_hidden"]),
    ).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    val_labels, val_scores = predict(
        model, builder, eval_split(dataset, "validation", config, args.seed),
        int(train_cfg["eval_batch_size"]), device, w_plus,
    )
    threshold = choose_threshold(val_labels, val_scores)
    test_labels, test_scores = predict(
        model, builder, eval_split(dataset, "test", config, args.seed),
        int(train_cfg["eval_batch_size"]), device, w_plus,
    )
    block = metrics_block(compute_metrics(test_labels, test_scores, threshold))
    block.update(
        {
            "config": str(args.config),
            "checkpoint": str(args.ckpt),
            "label_rate": args.label_rate,
            "positive_weight": w_plus,
            "val_auprc": float(
                compute_metrics(val_labels, val_scores, threshold).auprc
            ),
            "n_test": int(len(test_labels)),
            "n_test_pos": int((test_labels == 1).sum()),
        }
    )
    print(json.dumps(block, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(block, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
