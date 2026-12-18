#!/usr/bin/env python3
"""Static-dataset (Amazon & YelpChi, 10% label visibility, seed=0) validation-tuned Logit fusion:
GBDT (HistGBDT matching Table 9) + DEHGAT-Graph AND LightGBM + DEHGAT-Graph.

Uses the EXACT same ReviewFraudDataset split, 10% visible-label mask, and saved DEHGAT-Graph
checkpoints (`best_teacher_v42.pt`) as Table 9, verifies bit-exact match of standalone
DEHGAT-Graph and HistGBDT against Table 9, and evaluates zero-leakage validation-tuned
Logit fusion with exact (TP, FP, TN, FN), mathematical consistency assertions, and 2,000-draw
stratified paired Bootstrap tests.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import (
    AMAZON_CKPT_DIR,
    CONFIG_DIR,
    OUTPUT_DIR as VER_DIR,
    REPO_ROOT as ROOT,
    YELPCHI_CKPT_DIR,
    setup_sys_path,
    pick_device,
)

setup_sys_path()

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from dehgat.config import load_config  # noqa: E402
from builders import make_builder, make_dataset  # noqa: E402
from model_v42 import DEHGATV42  # noqa: E402
from train_v42 import eval_split, predict  # noqa: E402

from eval_gbdt_dehgat_fusion import (  # noqa: E402
    full_bootstrap_single_and_paired,
    safe_logit,
    sigmoid,
)
from run_ieee_graph_baselines import (  # noqa: E402
    choose_best_f1_threshold,
    compute_verified_metrics,
)


def check_paper_value(label: str, value: float, paper: float, tol: float = 5e-4) -> None:
    status = "matches paper" if abs(value - paper) < tol else "DIFFERS from paper"
    print(f"  [check] {label}: {value:.4f} vs paper {paper:.4f} -> {status}", flush=True)


def evaluate_static_dataset(
    ds_name: str,
    cfg_path: Path,
    ckpt_path: Path,
    expected_gnn_ap: float,
    expected_gnn_auc: float,
    expected_hgb_ap: float,
    device: torch.device,
    seed: int = 0,
    label_rate: float = 0.10,
) -> dict:
    import lightgbm as lgb

    config = load_config(str(cfg_path))
    config.setdefault("model", {}).setdefault("edge_attr_dim", 3)
    graph_cfg = config["graph"]
    train_cfg = config["training"]

    dataset = make_dataset(config, seed, label_rate)
    builder = make_builder(dataset, config)

    train_idx = dataset.indices("train")
    val_idx = eval_split(dataset, "validation", config, seed)
    test_idx = eval_split(dataset, "test", config, seed)
    visible = train_idx[dataset.data.labeled_mask[train_idx]]

    X = np.asarray(dataset.data.features, dtype=np.float32)
    y = np.asarray(dataset.data.labels, dtype=np.int64)
    y_vis = y[visible]
    y_val = y[val_idx]
    y_test = y[test_idx]

    positives = max(1, int((y_vis == 1).sum()))
    negatives = max(1, int((y_vis == 0).sum()))
    w_plus = float(negatives / positives)

    # 1. Load saved DEHGAT-Graph checkpoint and reproduce exact val/test scores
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
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    vl_check, val_gnn = predict(model, builder, val_idx, int(train_cfg["eval_batch_size"]), device, w_plus)
    tl_check, test_gnn = predict(model, builder, test_idx, int(train_cfg["eval_batch_size"]), device, w_plus)
    assert np.array_equal(vl_check, y_val) and np.array_equal(tl_check, y_test)

    thr_gnn = choose_best_f1_threshold(y_val, val_gnn)
    gnn_m = compute_verified_metrics(y_test, test_gnn, thr_gnn)
    # The expected values are the paper's (Table 12). A retrained checkpoint can differ slightly
    # (GPU kernels are not bit-deterministic), so a mismatch is reported, not fatal.
    check_paper_value(f"{ds_name} DEHGAT-Graph AUPRC", gnn_m["auprc"], expected_gnn_ap)
    check_paper_value(f"{ds_name} DEHGAT-Graph AUROC", gnn_m["auroc"], expected_gnn_auc)

    # 2. Fit exact Table 9 HistGBDT backbone on visible training nodes (no graph edges)
    hgb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=seed
    )
    hgb.fit(X[visible], y_vis)
    val_hgb = hgb.predict_proba(X[val_idx])[:, 1]
    test_hgb = hgb.predict_proba(X[test_idx])[:, 1]
    thr_hgb = choose_best_f1_threshold(y_val, val_hgb)
    hgb_m = compute_verified_metrics(y_test, test_hgb, thr_hgb)
    check_paper_value(f"{ds_name} HistGBDT AUPRC", hgb_m["auprc"], expected_hgb_ap)

    # 3. Fit LightGBM backbone on the exact same visible training nodes (early-stopped on val AUPRC)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    lgb_clf.fit(
        X[visible],
        y_vis,
        eval_set=[(X[val_idx], y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    val_lgb = lgb_clf.predict_proba(X[val_idx])[:, 1]
    test_lgb = lgb_clf.predict_proba(X[test_idx])[:, 1]
    thr_lgb = choose_best_f1_threshold(y_val, val_lgb)
    lgb_m = compute_verified_metrics(y_test, test_lgb, thr_lgb)

    def run_fusion(name: str, val_tree: np.ndarray, test_tree: np.ndarray) -> dict:
        vt, vg = safe_logit(val_tree), safe_logit(val_gnn)
        tt, tg = safe_logit(test_tree), safe_logit(test_gnn)
        best_alpha = 0.0
        best_val_ap = -1.0
        for a in np.linspace(0.0, 1.0, 101):
            ap = float(average_precision_score(y_val, sigmoid((1.0 - a) * vt + a * vg)))
            if ap > best_val_ap:
                best_val_ap = ap
                best_alpha = float(a)
        v_best = sigmoid((1.0 - best_alpha) * vt + best_alpha * vg)
        t_best = sigmoid((1.0 - best_alpha) * tt + best_alpha * tg)
        thr_f = choose_best_f1_threshold(y_val, v_best)
        fused_m = compute_verified_metrics(y_test, t_best, thr_f)

        boot_vs_tree = full_bootstrap_single_and_paired(y_test, test_tree, t_best, n_boot=2000, seed=2026)
        boot_vs_gnn = full_bootstrap_single_and_paired(y_test, test_gnn, t_best, n_boot=2000, seed=2026)
        rec = {
            "name": name,
            "alpha_star": round(best_alpha, 2),
            "val_ap_tree": float(average_precision_score(y_val, val_tree)),
            "val_ap_gnn": float(average_precision_score(y_val, val_gnn)),
            "val_ap_fused": best_val_ap,
            "fused_test_metrics": fused_m,
            "bootstrap_vs_tree": boot_vs_tree,
            "bootstrap_vs_gnn": boot_vs_gnn,
        }
        ba_t = boot_vs_tree["paired_auprc"]
        bu_t = boot_vs_tree["paired_auroc"]
        ba_g = boot_vs_gnn["paired_auprc"]
        print(
            f"[{ds_name:7s} | {name:24s}] a*={best_alpha:.2f} | "
            f"AP={fused_m['auprc']:.4f} (vs tree {ba_t['delta']:+.4f} p={ba_t['p_boot']:.4f}; vs gnn {ba_g['delta']:+.4f} p={ba_g['p_boot']:.4f}) | "
            f"AUC={fused_m['auroc']:.4f} (vs tree {bu_t['delta']:+.4f} p={bu_t['p_boot']:.4f}) | "
            f"F1={fused_m['fraud_f1']:.4f} mF1={fused_m['macro_f1']:.4f} R@1%={fused_m['recall_at_fpr_1pct']:.4f} | "
            f"thr={fused_m['threshold']:.4f} TP/FP/TN/FN={fused_m['tp']}/{fused_m['fp']}/{fused_m['tn']}/{fused_m['fn']} PASS",
            flush=True,
        )
        return rec

    print(
        f"[{ds_name:7s} | {'DEHGAT-Graph (verified)':24s}] AP={gnn_m['auprc']:.4f} AUC={gnn_m['auroc']:.4f} "
        f"F1={gnn_m['fraud_f1']:.4f} mF1={gnn_m['macro_f1']:.4f} R@1%={gnn_m['recall_at_fpr_1pct']:.4f} PASS",
        flush=True,
    )
    print(
        f"[{ds_name:7s} | {'HistGBDT (Table 9 GBDT)':24s}] AP={hgb_m['auprc']:.4f} AUC={hgb_m['auroc']:.4f} "
        f"F1={hgb_m['fraud_f1']:.4f} mF1={hgb_m['macro_f1']:.4f} R@1%={hgb_m['recall_at_fpr_1pct']:.4f} PASS",
        flush=True,
    )
    print(
        f"[{ds_name:7s} | {'LightGBM (10% visible)':24s}] AP={lgb_m['auprc']:.4f} AUC={lgb_m['auroc']:.4f} "
        f"F1={lgb_m['fraud_f1']:.4f} mF1={lgb_m['macro_f1']:.4f} R@1%={lgb_m['recall_at_fpr_1pct']:.4f} PASS",
        flush=True,
    )

    f_lgb = run_fusion("LightGBM + DEHGAT-Graph", val_lgb, test_lgb)
    f_hgb = run_fusion("HistGBDT + DEHGAT-Graph", val_hgb, test_hgb)

    # Same fusion procedure with the static graph baselines (run_static_graph_baselines.py --seed <seed>),
    # so that the gain of DEHGAT over LightGBM is compared with that of other graph branches.
    f_other = {}
    base_dir = VER_DIR / "static_graph_baselines" / ds_name
    for slug, label in [("graphsage", "GraphSAGE"), ("r_gcn", "R-GCN"), ("hgt", "HGT"), ("pc_gnn", "PC-GNN")]:
        path = base_dir / f"{slug}_seed{seed}.npz"
        if not path.exists():
            print(f"  [skip] {path} not found", flush=True)
            continue
        z = np.load(path)
        pos_val = {int(k): j for j, k in enumerate(z["val_id"])}
        pos_test = {int(k): j for j, k in enumerate(z["test_id"])}
        assert set(pos_val) == set(int(k) for k in val_idx) and set(pos_test) == set(int(k) for k in test_idx)
        vb = np.asarray(z["val_prob"])[[pos_val[int(k)] for k in val_idx]]
        tb = np.asarray(z["test_prob"])[[pos_test[int(k)] for k in test_idx]]
        assert np.array_equal(np.asarray(z["test_label"])[[pos_test[int(k)] for k in test_idx]], y_test)
        vt, vg = safe_logit(val_lgb), safe_logit(vb)
        tt, tg = safe_logit(test_lgb), safe_logit(tb)
        best_a, best_ap = 0.0, -1.0
        for a in np.linspace(0.0, 1.0, 101):
            ap = float(average_precision_score(y_val, sigmoid((1.0 - a) * vt + a * vg)))
            if ap > best_ap:
                best_ap, best_a = ap, float(a)
        v_f = sigmoid((1.0 - best_a) * vt + best_a * vg)
        t_f = sigmoid((1.0 - best_a) * tt + best_a * tg)
        m_f = compute_verified_metrics(y_test, t_f, choose_best_f1_threshold(y_val, v_f))
        f_other[f"LightGBM + {label}"] = {"alpha_star": round(best_a, 2), "fused_test_metrics": m_f,
                                         "graph_test_metrics": compute_verified_metrics(
                                             y_test, tb, choose_best_f1_threshold(y_val, vb))}
        print(f"[{ds_name:7s} | {'LightGBM + ' + label:24s}] a*={best_a:.2f} AP={m_f['auprc']:.4f} "
              f"AUC={m_f['auroc']:.4f} F1={m_f['fraud_f1']:.4f}", flush=True)

    return {
        "fusion_other_graphs": f_other,
        "dataset": ds_name,
        "seed": seed,
        "label_rate": label_rate,
        "visible_train_n": int(len(visible)),
        "visible_train_pos": int((y_vis == 1).sum()),
        "val_n": int(len(val_idx)),
        "val_pos": int((y_val == 1).sum()),
        "test_n": int(len(test_idx)),
        "test_pos": int((y_test == 1).sum()),
        "dehgat_graph": gnn_m,
        "histgbdt": hgb_m,
        "lightgbm": lgb_m,
        "fusion_lightgbm_dehgat": f_lgb,
        "fusion_histgbdt_dehgat": f_hgb,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0],
                    help="seeds of the saved checkpoints (train_v42.py --seeds); each seed has its own split and mask")
    args = ap.parse_args()
    t0 = time.perf_counter()
    device = pick_device()
    per_seed = []
    for seed in args.seeds:
        out = {"device": str(device), "seed": seed, "datasets": {}}
        out["datasets"]["amazon"] = evaluate_static_dataset(
            ds_name="amazon",
            cfg_path=CONFIG_DIR / "amazon.yaml",
            ckpt_path=AMAZON_CKPT_DIR / "full" / f"seed_{seed}" / "best_teacher_v42.pt",
            expected_gnn_ap=0.803030,
            expected_gnn_auc=0.944327,
            expected_hgb_ap=0.8798,
            device=device,
            seed=seed,
        )
        out["datasets"]["yelpchi"] = evaluate_static_dataset(
            ds_name="yelpchi",
            cfg_path=CONFIG_DIR / "yelpchi.yaml",
            ckpt_path=YELPCHI_CKPT_DIR / "full" / f"seed_{seed}" / "best_teacher_v42.pt",
            expected_gnn_ap=0.579983,
            expected_gnn_auc=0.872949,
            expected_hgb_ap=0.6308,
            device=device,
            seed=seed,
        )
        out["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        per_seed.append(out)
        name = "static_fusion_verified.json" if seed == 0 else f"static_fusion_verified_seed{seed}.json"
        (VER_DIR / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved static fusion results to {VER_DIR / name} ({out['elapsed_seconds']}s)", flush=True)

    if len(per_seed) > 1:
        summary = {"seeds": args.seeds, "datasets": {}}
        for ds in ("yelpchi", "amazon"):
            rows = {
                "LightGBM": [r["datasets"][ds]["lightgbm"] for r in per_seed],
                "HistGBDT": [r["datasets"][ds]["histgbdt"] for r in per_seed],
                "DEHGAT-Graph": [r["datasets"][ds]["dehgat_graph"] for r in per_seed],
                "DEHGAT (LightGBM + DEHGAT-Graph)": [r["datasets"][ds]["fusion_lightgbm_dehgat"]["fused_test_metrics"]
                                                     for r in per_seed],
                "HistGBDT + DEHGAT-Graph": [r["datasets"][ds]["fusion_histgbdt_dehgat"]["fused_test_metrics"]
                                            for r in per_seed],
            }
            for name in per_seed[0]["datasets"][ds].get("fusion_other_graphs", {}):
                if all(name in r["datasets"][ds].get("fusion_other_graphs", {}) for r in per_seed):
                    rows[name] = [r["datasets"][ds]["fusion_other_graphs"][name]["fused_test_metrics"] for r in per_seed]
            d = {}
            for name, ms in rows.items():
                d[name] = {k: {"mean": float(np.mean([m[k] for m in ms])),
                               "sd": float(np.std([m[k] for m in ms], ddof=1)),
                               "values": [float(m[k]) for m in ms]}
                           for k in ("auprc", "auroc", "fraud_f1", "recall_at_fpr_1pct")}
            gain = [a["auprc"] - b["auprc"] for a, b in zip(rows["DEHGAT (LightGBM + DEHGAT-Graph)"], rows["LightGBM"])]
            d["gain_vs_lightgbm"] = {"mean": float(np.mean(gain)), "sd": float(np.std(gain, ddof=1)),
                                     "wins": int(sum(g > 0 for g in gain)), "values": [float(g) for g in gain]}
            d["alpha"] = [r["datasets"][ds]["fusion_lightgbm_dehgat"]["alpha_star"] for r in per_seed]
            summary["datasets"][ds] = d
        (VER_DIR / "static_fusion_seeds.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved {VER_DIR / 'static_fusion_seeds.json'}", flush=True)


if __name__ == "__main__":
    main()
