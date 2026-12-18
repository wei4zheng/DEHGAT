#!/usr/bin/env python3
"""Export full-validation and full-test scores of a trained 100%-label IEEE-CIS graph branch.

The fusion, window, bootstrap and figure scripts read these arrays instead of re-running
the graph model. Three checkpoints are used in the paper:

=============  =====================================  ==========================================
tag            checkpoint folder (train_v42 --out)    training command
=============  =====================================  ==========================================
b12c10         checkpoints/ieee_cis                   main model (b=12, +-10 input clipping)
b12_noclip     checkpoints/ieee_cis_b12_noclip        --feature-clip none
b50_noclip     checkpoints/ieee_cis_b50_noclip        --feature-clip none --history-candidates 50
=============  =====================================  ==========================================

Outputs (``<DEHGAT_OUTPUT_DIR>/ieee_dehgat_scores/<tag>/``):
``ieee_dehgat_val_scores.npy``, ``ieee_dehgat_test_scores.npy``,
``ieee_dehgat_test_labels.npy``, ``ieee_dehgat_test_times.npy`` and ``export_meta.json``.

Scores are the weight-corrected probabilities q = sigmoid(logit - log w+) used everywhere
in the paper, computed with the vectorized model (state_dict-compatible with model_v42).
``--check-builder`` additionally scores the test set with the reference per-transaction
builder of ``train_v42.py`` and reports the largest difference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import (  # noqa: E402
    CACHE_DIR,
    CONFIG_DIR,
    IEEE_SCORE_TAGS,
    ieee_score_file,
    pick_device,
    setup_sys_path,
)

setup_sys_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from vectorized_dehgat import VectorizedDEHGAT, fast_predict_dehgat, load_ieee_cached_data  # noqa: E402

DEFAULT_CLIP = {"b12c10": 10.0, "b12_noclip": None, "b50_noclip": None}
DEFAULT_B = {"b12c10": 12, "b12_noclip": 12, "b50_noclip": 50}


def builder_test_scores(ckpt: Path, feature_clip: float | None, b: int, device: torch.device, w_plus: float):
    """Reference scores from the per-transaction builder used during training."""
    from builders import make_builder, make_dataset
    from dehgat.config import load_config
    from model_v42 import DEHGATV42
    from train_v42 import predict

    config = load_config(CONFIG_DIR / "ieee_cis.yaml")
    config.setdefault("model", {}).setdefault("edge_attr_dim", 3)
    config["graph"]["feature_clip"] = feature_clip
    config["graph"]["history_candidates"] = int(b)
    graph_cfg = config["graph"]
    dataset = make_dataset(config, 0, 1.0)
    builder = make_builder(dataset, config)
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
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
    test_idx = np.asarray(dataset.indices("test"), dtype=np.int64)
    labels, scores = predict(model, builder, test_idx, int(config["training"]["eval_batch_size"]), device, w_plus)
    return labels, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="b12c10", choices=sorted(IEEE_SCORE_TAGS))
    parser.add_argument("--ckpt", default=None, help="default: <checkpoint folder of --tag>/full/seed_0/best_teacher_v42.pt")
    parser.add_argument("--cache-dir", default=None, help="default: DEHGAT_CACHE_DIR (b=12) or <DEHGAT_CACHE_DIR>_b50")
    parser.add_argument("--device", default=None)
    parser.add_argument("--check-builder", action="store_true")
    args = parser.parse_args()

    tag = args.tag
    feature_clip = DEFAULT_CLIP[tag]
    b = DEFAULT_B[tag]
    ckpt = Path(args.ckpt) if args.ckpt else IEEE_SCORE_TAGS[tag] / "full" / "seed_0" / "best_teacher_v42.pt"
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    else:
        cache_dir = CACHE_DIR if b == 12 else CACHE_DIR.parent / f"{CACHE_DIR.name}_b{b}"
    device = pick_device(args.device)
    t0 = time.perf_counter()

    data = load_ieee_cached_data(feature_clip=feature_clip, static_graph=False, in_memory=True, cache_dir=cache_dir)
    if data.b != b:
        raise SystemExit(f"cache {cache_dir} has b={data.b}, tag {tag} needs b={b}; run precompute_ieee_candidate_cache.py --b {b}")
    y_tr = data.labels[data.split_train]
    w_plus = float((y_tr == 0).sum() / (y_tr == 1).sum())

    model = VectorizedDEHGAT(
        tx_dim=data.feature_dim, proxy_dim=5, num_fields=data.num_fields,
        hidden_dim=64, num_layers=2, num_heads=4, edge_attr_dim=3,
        time_frequencies=16, relation_dim=32, subgraph_dim=32, subgraph_hidden=128,
        window=1.0, replicate_v42_reverse_mask=True,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)

    val_scores = fast_predict_dehgat(model, data, data.split_val, w_plus=w_plus, device=device)
    test_scores = fast_predict_dehgat(model, data, data.split_test, w_plus=w_plus, device=device)
    y_val = data.labels[data.split_val]
    y_test = data.labels[data.split_test]

    out = {
        "val_scores": val_scores.astype(np.float32),
        "test_scores": test_scores.astype(np.float32),
        "test_labels": y_test.astype(np.int64),
        "test_times": data.times[data.split_test].astype(np.float64),
    }
    for name, arr in out.items():
        path = ieee_score_file(tag, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)

    meta = {
        "tag": tag,
        "checkpoint": str(ckpt),
        "cache_dir": str(cache_dir),
        "feature_clip": feature_clip,
        "b": b,
        "device": str(device),
        "w_plus": w_plus,
        "val_n": int(len(y_val)),
        "test_n": int(len(y_test)),
        "val_auprc": float(average_precision_score(y_val, val_scores)),
        "test_auprc": float(average_precision_score(y_test, test_scores)),
        "test_auroc": float(roc_auc_score(y_test, test_scores)),
    }
    if args.check_builder:
        labels_b, scores_b = builder_test_scores(ckpt, feature_clip, b, device, w_plus)
        assert np.array_equal(labels_b, y_test), "builder test order differs from split_test"
        np.save(ieee_score_file(tag, "test_scores_builder"), scores_b.astype(np.float32))
        meta["builder_test_auprc"] = float(average_precision_score(y_test, scores_b))
        meta["builder_max_abs_diff"] = float(np.max(np.abs(scores_b - test_scores)))
    meta["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    ieee_score_file(tag, "val_scores").parent.joinpath("export_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
