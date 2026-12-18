#!/usr/bin/env python3
"""Multi-seed IEEE-CIS experiments (revision): label ratios 1/5/10/20/100%, seeds 0-4.

For every seed s and label ratio r the same nested stratified label mask (drawn with seed s) is
shared by all models, and the seed also sets parameter initialisation and sampling:

  lgbm        LightGBM on the 431 transaction features
  lgbmagg     LightGBM on the 431 features + 75 label-free, time-respecting proxy aggregates
              (build_ieee_proxy_aggregates.py)
  hgt, tgn    HGT / TGN with parameter EMA (decay 0.999) for early stopping and inference
  dehgat_sup  DEHGAT-Graph, supervised loss only (EMA teacher)
  dehgat_full DEHGAT-Graph with the semi-supervised objectives (EMA teacher)

All graph models use the corrected time encoding (periods from 1 minute to 30 days, see
static_dehgat.model_v42.time_frequencies). With 100% of the training labels no label is hidden,
so dehgat_sup and dehgat_full coincide and only dehgat_full is trained.

Optional ``--ablations``: component ablations of DEHGAT-Graph at the given ratios.

Outputs: <OUTPUT_DIR>/ieee_multiseed/seed_<s>/<tag>_p<pct>.npz/.json (val_probs, test_probs).
Evaluate with eval_ieee_multiseed.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import OUTPUT_DIR, pick_device, setup_sys_path

setup_sys_path()

import numpy as np

import run_ieee_lowlabel_and_ablations as LL
from run_ieee_graph_baselines import (TemporalGAT, TemporalGraphSAGE, TemporalHGT, TemporalRGCN, TemporalTGN,
                                      choose_best_f1_threshold, compute_verified_metrics)
from vectorized_dehgat import load_ieee_cached_data, make_nested_stratified_mask

ROOT_OUT = OUTPUT_DIR / "ieee_multiseed"
AGG_PATH = OUTPUT_DIR / "ieee_proxy_aggregates" / "proxy_aggregates.npy"

SCHEDULES = {
    1: dict(epochs=16, steps_per_epoch=60, warmup_epochs=2, ramp_epochs=2, patience=5),
    5: dict(epochs=18, steps_per_epoch=200, warmup_epochs=4, ramp_epochs=4, patience=5),
    10: dict(epochs=18, steps_per_epoch=200, warmup_epochs=4, ramp_epochs=4, patience=5),
    20: dict(epochs=18, steps_per_epoch=200, warmup_epochs=4, ramp_epochs=4, patience=5),
    100: dict(epochs=12, steps_per_epoch=300, warmup_epochs=5, ramp_epochs=5, patience=5),
}

ABLATIONS = {
    "abl_wo_rel": dict(share_relations=True),
    "abl_wo_edge": dict(ablate_edge_attr=True),
    "abl_wo_time": dict(ablate_time=True),
    "abl_wo_summary": dict(ablate_proxy_summary=True),
    "abl_wo_node": dict(lambda_node=0.0),
    "abl_wo_sub": dict(lambda_sub=0.0),
    "abl_wo_varcov": dict(lambda_var=0.0, lambda_cov=0.0),
    # static graph: proxy index and statistics frozen from the training period, time gaps zeroed
    "abl_static": dict(ablate_time=True),
}
SSL_ABLATIONS = {"abl_wo_node", "abl_wo_sub", "abl_wo_varcov"}


def run_lgbm(tag, out_dir, data, extra, rate, seed):
    import lightgbm as lgb

    pct = int(round(rate * 100))
    npz_path, meta_path = out_dir / f"{tag}_p{pct}.npz", out_dir / f"{tag}_p{pct}.json"
    if npz_path.exists() and meta_path.exists():
        print(f"  [skip-cached] {tag}_p{pct}", flush=True)
        return
    mask = make_nested_stratified_mask(data.split_train, data.labels, rate, seed=seed)
    vis = data.split_train[mask[data.split_train]]

    def feats(idx):
        return data.x_tx[idx] if extra is None else np.hstack([data.x_tx[idx], extra[idx]])

    x_tr, y_tr = feats(vis), data.labels[vis]
    x_va, y_va = feats(data.split_val), data.labels[data.split_val]
    x_te, y_te = feats(data.split_test), data.labels[data.split_test]
    t0 = time.perf_counter()
    mdl = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63 if len(vis) >= 15000 else 31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=max(10, min(50, len(vis) // 200)),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    mdl.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    val_probs = mdl.predict_proba(x_va)[:, 1]
    test_probs = mdl.predict_proba(x_te)[:, 1]
    thr = choose_best_f1_threshold(y_va, val_probs)
    test_m = compute_verified_metrics(y_te, test_probs, thr)
    np.savez_compressed(npz_path, val_probs=val_probs.astype(np.float32), test_probs=test_probs.astype(np.float32),
                        val_labels=y_va.astype(np.int64), test_labels=y_te.astype(np.int64),
                        threshold=np.array([thr]))
    rec = {"key": f"{tag}_p{pct}", "model": tag, "seed": seed, "label_rate": rate,
           "visible_train_n": int(len(vis)), "visible_train_fraud": int(y_tr.sum()),
           "n_features": int(x_tr.shape[1]), "trees": int(mdl.best_iteration_ or mdl.n_estimators),
           "train_seconds": round(time.perf_counter() - t0, 2),
           "val_metrics": compute_verified_metrics(y_va, val_probs, thr), "test_metrics": test_m}
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"==> [{tag}_p{pct}] TEST AP={test_m['auprc']:.4f} AUC={test_m['auroc']:.4f} "
          f"({rec['train_seconds']:.1f}s, {rec['trees']} trees)", flush=True)


def _save_tabular(tag, out_dir, pct, seed, rate, vis, y_tr, y_va, y_te, val_probs, test_probs, t0, extra):
    thr = choose_best_f1_threshold(y_va, val_probs)
    test_m = compute_verified_metrics(y_te, test_probs, thr)
    np.savez_compressed(out_dir / f"{tag}_p{pct}.npz", val_probs=val_probs.astype(np.float32),
                        test_probs=test_probs.astype(np.float32), val_labels=y_va.astype(np.int64),
                        test_labels=y_te.astype(np.int64), threshold=np.array([thr]))
    rec = {"key": f"{tag}_p{pct}", "model": tag, "seed": seed, "label_rate": rate,
           "visible_train_n": int(len(vis)), "visible_train_fraud": int(y_tr.sum()),
           "train_seconds": round(time.perf_counter() - t0, 2), **extra,
           "val_metrics": compute_verified_metrics(y_va, val_probs, thr), "test_metrics": test_m}
    (out_dir / f"{tag}_p{pct}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"==> [{tag}_p{pct}] TEST AP={test_m['auprc']:.4f} AUC={test_m['auroc']:.4f} "
          f"({rec['train_seconds']:.1f}s)", flush=True)


def run_other_tabular(tag, out_dir, data, rate, seed, device):
    """XGBoost (all ratios), logistic regression and random forest on the 431 clipped features."""
    pct = int(round(rate * 100))
    if (out_dir / f"{tag}_p{pct}.npz").exists() and (out_dir / f"{tag}_p{pct}.json").exists():
        print(f"  [skip-cached] {tag}_p{pct}", flush=True)
        return
    mask = make_nested_stratified_mask(data.split_train, data.labels, rate, seed=seed)
    vis = data.split_train[mask[data.split_train]]
    x_tr, y_tr = data.x_tx[vis], data.labels[vis]
    x_va, y_va = data.x_tx[data.split_val], data.labels[data.split_val]
    x_te, y_te = data.x_tx[data.split_test], data.labels[data.split_test]
    t0 = time.perf_counter()
    if tag == "xgb":
        import xgboost as xgb
        w_plus = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        mdl = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=w_plus, tree_method="hist",
                                device="cuda" if str(device).startswith("cuda") else "cpu",
                                eval_metric="aucpr", early_stopping_rounds=50, random_state=seed, n_jobs=-1)
        mdl.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
        extra = {"trees": int(mdl.best_iteration + 1)}
    elif tag == "lr":
        from sklearn.linear_model import LogisticRegression
        mdl = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", class_weight="balanced", random_state=seed)
        mdl.fit(x_tr, y_tr)
        extra = {}
    elif tag == "rf":
        from sklearn.ensemble import RandomForestClassifier
        mdl = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=5, max_features="sqrt",
                                     class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        mdl.fit(x_tr, y_tr)
        extra = {"trees": 200}
    else:
        raise ValueError(tag)
    _save_tabular(tag, out_dir, pct, seed, rate, vis, y_tr, y_va, y_te,
                  mdl.predict_proba(x_va)[:, 1], mdl.predict_proba(x_te)[:, 1], t0, extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20, 1.0])
    ap.add_argument("--parts", nargs="+", default=["lgbm", "lgbmagg", "hgt", "tgn", "dehgat"],
                    choices=["lgbm", "lgbmagg", "hgt", "tgn", "dehgat", "xgb", "lr", "rf", "sage", "gat", "rgcn"])
    ap.add_argument("--ablations", nargs="*", type=float, default=None,
                    help="label ratios for DEHGAT-Graph component ablations, e.g. --ablations 0.01 0.10 1.0")
    ap.add_argument("--only-ablations", nargs="*", default=None,
                    help="restrict --ablations to these keys, e.g. abl_static")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = pick_device(args.device)
    print(f"multi-seed run on {device}: seeds={args.seeds} rates={args.rates} parts={args.parts} "
          f"ablations={args.ablations}", flush=True)

    data = load_ieee_cached_data(feature_clip=10.0, static_graph=False, in_memory=True)
    agg = np.load(AGG_PATH) if "lgbmagg" in args.parts else None
    static_data = None
    t_all = time.perf_counter()

    for seed in args.seeds:
        out_dir = ROOT_OUT / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        LL.OUT_DIR = out_dir
        for rate in (args.rates if args.ablations is None else []):
            pct = int(round(rate * 100))
            print(f"\n======== seed {seed} | {pct}% ========", flush=True)
            if "lgbm" in args.parts:
                run_lgbm("lgbm", out_dir, data, None, rate, seed)
            if "lgbmagg" in args.parts:
                run_lgbm("lgbmagg", out_dir, data, agg, rate, seed)
            if "hgt" in args.parts:
                LL.run_lowlabel_graph_baseline(
                    "HGT", "hgt", lambda: TemporalHGT(data.feature_dim, 5, 5, 64, num_heads=4),
                    data, rate, device=device, seed=seed, ema_decay=0.999)
            if "tgn" in args.parts:
                LL.run_lowlabel_graph_baseline(
                    "TGN", "tgn", lambda: TemporalTGN(data.feature_dim, 5, 5, 64, num_heads=4, time_dim=16),
                    data, rate, device=device, seed=seed, ema_decay=0.999)
            for tag in ("xgb", "lr", "rf"):
                if tag in args.parts:
                    run_other_tabular(tag, out_dir, data, rate, seed, device)
            for tag, name, factory in (
                    ("sage", "GraphSAGE", lambda: TemporalGraphSAGE(data.feature_dim, 5, 64)),
                    ("gat", "GAT", lambda: TemporalGAT(data.feature_dim, 5, 64, num_heads=4)),
                    ("rgcn", "R-GCN", lambda: TemporalRGCN(data.feature_dim, 5, 5, 64))):
                if tag in args.parts:
                    LL.run_lowlabel_graph_baseline(name, tag, factory, data, rate, device=device, seed=seed,
                                                   ema_decay=0.999)
            if "dehgat" in args.parts:
                sched = SCHEDULES[pct]
                if pct < 100:
                    LL.train_dehgat_variant(run_key=f"dehgat_sup_p{pct}", display_name=f"DEHGAT sup ({pct}%)",
                                            data=data, label_rate=rate, device=device, seed=seed,
                                            lambda_node=0.0, lambda_sub=0.0, lambda_var=0.0, lambda_cov=0.0,
                                            **sched)
                LL.train_dehgat_variant(run_key=f"dehgat_full_p{pct}", display_name=f"DEHGAT full ({pct}%)",
                                        data=data, label_rate=rate, device=device, seed=seed, **sched)
            print(f"  elapsed {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)

        for rate in (args.ablations or []):
            pct = int(round(rate * 100))
            print(f"\n======== seed {seed} | {pct}% ablations ========", flush=True)
            for key, kw in ABLATIONS.items():
                if args.only_ablations and key not in args.only_ablations:
                    continue
                if pct == 100 and key in SSL_ABLATIONS:
                    continue  # no hidden labels at 100%: the semi-supervised terms are inactive
                if key == "abl_static":
                    if static_data is None:
                        static_data = load_ieee_cached_data(feature_clip=10.0, static_graph=True, in_memory=True,
                                                            shared_x_tx=data.x_tx)
                    run_data = static_data
                else:
                    run_data = data
                LL.train_dehgat_variant(run_key=f"{key}_p{pct}", display_name=f"{key} ({pct}%)",
                                        data=run_data, label_rate=rate, device=device, seed=seed,
                                        **{**SCHEDULES[pct], **kw})
            print(f"  elapsed {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
    print(f"\nall done in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
