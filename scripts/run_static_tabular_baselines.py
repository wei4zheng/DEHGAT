#!/usr/bin/env python3
"""Tabular rows of Table 12 on YelpChi and Amazon (10% visible training labels, seed 0).

Models, all fitted on the same visible training nodes as the graph models
(ReviewFraudDataset split and label mask):

* Logistic Regression, MLP, Random Forest  (no graph)
* GBDT = HistGradientBoosting (no graph; same settings as eval_static_gbdt_dehgat_fusion.py)
* GBDT + first-order graph statistics: the original node features concatenated, for each
  relation r, with the node degree deg_r(v) and the mean raw feature vector of the
  first-order neighbours of v under r (self excluded; zeros for isolated nodes).
  Degrees and neighbour means use the graph structure and node features only, never labels.

Outputs (``<DEHGAT_OUTPUT_DIR>/static_tabular_baselines/``):
``baselines_<dataset>_lr0.10.json`` and ``gbdt_graphstats.json`` (seed 0; other seeds add ``_seed<k>``).

This script was added for the public release. HistGBDT reproduces the earlier numbers
exactly; the paper's Logistic Regression, MLP, Random Forest and graph-statistics rows are
the values printed by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import CONFIG_DIR, OUTPUT_DIR, setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from dehgat.config import load_config  # noqa: E402
from dehgat.data.review_graph import ReviewFraudDataset  # noqa: E402
from run_ieee_graph_baselines import choose_best_f1_threshold, compute_verified_metrics  # noqa: E402

OUT_DIR = OUTPUT_DIR / "static_tabular_baselines"


def first_order_graph_stats(features: np.ndarray, relations: list[sp.csr_matrix]) -> np.ndarray:
    """[deg_r, mean neighbour features under r] for every relation r (self loops removed)."""
    blocks = []
    for rel in relations:
        adj = sp.csr_matrix(rel, dtype=np.float64)
        adj.setdiag(0.0)
        adj.eliminate_zeros()
        adj.data[:] = 1.0
        deg = np.asarray(adj.sum(axis=1)).reshape(-1)
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        mean_nb = sp.diags(inv) @ adj @ features.astype(np.float64)
        blocks.append(deg[:, None])
        blocks.append(np.asarray(mean_nb))
    return np.hstack(blocks).astype(np.float32)


def hist_gbdt(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)


def evaluate(name: str, y_val, val_prob, y_test, test_prob) -> dict:
    thr = choose_best_f1_threshold(y_val, val_prob)
    m = compute_verified_metrics(y_test, test_prob, thr)
    print(
        f"  [{name:<34}] AP={m['auprc']:.4f} AUC={m['auroc']:.4f} F1={m['fraud_f1']:.4f} "
        f"mF1={m['macro_f1']:.4f} R@1%={m['recall_at_fpr_1pct']:.4f}",
        flush=True,
    )
    return {"model": name, **m}


def run_dataset(name: str, seed: int, label_rate: float) -> tuple[list[dict], dict]:
    config = load_config(CONFIG_DIR / f"{name}.yaml")
    config.setdefault("model", {})["edge_attr_dim"] = 3
    ds = ReviewFraudDataset(config, seed=seed, label_rate=label_rate)
    X = np.asarray(ds.data.features, dtype=np.float32)
    y = np.asarray(ds.data.labels, dtype=np.int64)
    train_idx, val_idx, test_idx = ds.indices("train"), ds.indices("validation"), ds.indices("test")
    vis = train_idx[ds.data.labeled_mask[train_idx]]
    y_vis, y_val, y_test = y[vis], y[val_idx], y[test_idx]
    print(
        f"\n=== {name}: nodes={len(y)} visible={len(vis)} (pos {int(y_vis.sum())}) "
        f"val={len(val_idx)} test={len(test_idx)} (pos {int(y_test.sum())})",
        flush=True,
    )

    # Scaler for LR / MLP is fitted on the training split only.
    scaler = StandardScaler().fit(X[train_idx])
    Xs = scaler.transform(X).astype(np.float32)

    rows = []
    # Same LR settings as the IEEE-CIS tabular baseline (run_ieee_tabular_baselines.py).
    lr = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", class_weight="balanced", random_state=seed)
    lr.fit(X[vis], y_vis)
    rows.append(evaluate("LogisticRegression", y_val, lr.predict_proba(X[val_idx])[:, 1], y_test, lr.predict_proba(X[test_idx])[:, 1]))

    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed)
    mlp.fit(Xs[vis], y_vis)
    rows.append(evaluate("MLP", y_val, mlp.predict_proba(Xs[val_idx])[:, 1], y_test, mlp.predict_proba(Xs[test_idx])[:, 1]))

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    rf.fit(X[vis], y_vis)
    rows.append(evaluate("RandomForest", y_val, rf.predict_proba(X[val_idx])[:, 1], y_test, rf.predict_proba(X[test_idx])[:, 1]))

    gb = hist_gbdt(seed).fit(X[vis], y_vis)
    rows.append(evaluate("GBDT", y_val, gb.predict_proba(X[val_idx])[:, 1], y_test, gb.predict_proba(X[test_idx])[:, 1]))

    G = np.hstack([X, first_order_graph_stats(X, ds.data.relations)])
    gs = hist_gbdt(seed).fit(G[vis], y_vis)
    gs_row = evaluate("GBDT+graphstats", y_val, gs.predict_proba(G[val_idx])[:, 1], y_test, gs.predict_proba(G[test_idx])[:, 1])
    rows.append(gs_row)

    graphstats = {
        "base": rows[3]["auprc"],
        "base+graphstats": gs_row["auprc"],
        "base+graphstats_auroc": gs_row["auroc"],
        "n_features": int(G.shape[1]),
        "relations": list(ds.data.relation_names),
    }
    return rows, graphstats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["yelpchi", "amazon"], choices=["yelpchi", "amazon"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-rate", type=float, default=0.10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gs_all = {}
    for name in args.datasets:
        rows, gs = run_dataset(name, args.seed, args.label_rate)
        gs_all[name] = gs
        suffix = "" if args.seed == 0 else f"_seed{args.seed}"
        (OUT_DIR / f"baselines_{name}_lr{args.label_rate:.2f}{suffix}.json").write_text(
            json.dumps({"dataset": name, "seed": args.seed, "label_rate": args.label_rate, "baselines": rows}, indent=2),
            encoding="utf-8",
        )
    gs_path = OUT_DIR / ("gbdt_graphstats.json" if args.seed == 0 else f"gbdt_graphstats_seed{args.seed}.json")
    old = json.loads(gs_path.read_text(encoding="utf-8")) if gs_path.exists() else {}
    old.update(gs_all)
    gs_path.write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
