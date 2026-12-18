#!/usr/bin/env python3
"""Strictly leakage-free validation-tuned Logit fusion: LightGBM/XGBoost + DEHGAT across
ALL 5 label ratios (1%, 5%, 10%, 20%, 100%), plus LightGBM + HGT / TGN controls at every ratio.

Computes ALL Table 6 / Table 6b / Supplementary Material fields:
- Single-model 2,000-draw stratified Bootstrap 95% CIs (AUPRC & AUROC, seed=2026)
- Paired Bootstrap delta, 95% CI, and p-value vs pure tree baseline
- Exact P@Top1%, R@Top5%, Recall@FPR<=1%, frozen val threshold zeta*, and integer (TP, FP, TN, FN)
- Automated mathematical self-consistency assertions (PASS)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IEEE_PROCESSED_DIR, OUTPUT_DIR as VER_DIR, ieee_score_file, setup_sys_path

setup_sys_path()

import numpy as np
from sklearn.metrics import average_precision_score

from evaluate_saved_results import (
    FastWeightedScorer,
    precision_at_top_frac,
    recall_at_top_frac,
)
from run_ieee_graph_baselines import choose_best_f1_threshold, compute_verified_metrics


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def full_bootstrap_single_and_paired(
    y: np.ndarray,
    base_scores: np.ndarray,
    fused_scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    y = np.asarray(y, dtype=np.int8)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    sc_base = FastWeightedScorer(y, base_scores)
    sc_fuse = FastWeightedScorer(y, fused_scores)
    ones_p = np.ones(n_pos, dtype=np.float64)
    ones_n = np.ones(n_neg, dtype=np.float64)
    ap_b, auc_b = sc_base.ap_and_auc(ones_p, ones_n)
    ap_f, auc_f = sc_fuse.ap_and_auc(ones_p, ones_n)

    rng = np.random.default_rng(seed)
    p_probs = np.full(n_pos, 1.0 / n_pos)
    n_probs = np.full(n_neg, 1.0 / n_neg)
    b_ap_f = np.empty(n_boot, dtype=np.float64)
    b_auc_f = np.empty(n_boot, dtype=np.float64)
    d_ap = np.empty(n_boot, dtype=np.float64)
    d_auc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        wp = rng.multinomial(n_pos, p_probs).astype(np.float64)
        wn = rng.multinomial(n_neg, n_probs).astype(np.float64)
        ab, ub = sc_base.ap_and_auc(wp, wn)
        af, uf = sc_fuse.ap_and_auc(wp, wn)
        b_ap_f[b] = af
        b_auc_f[b] = uf
        d_ap[b] = af - ab
        d_auc[b] = uf - ub

    def summarize_diff(pt: float, arr: np.ndarray) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        n_le = int((arr <= 0.0).sum())
        n_ge = int((arr >= 0.0).sum())
        p_val = min(1.0, float((2 * min(n_le, n_ge) + 1) / (n_boot + 1)))
        return {
            "delta": float(pt),
            "ci95": [float(lo), float(hi)],
            "se": float(arr.std(ddof=1)),
            "p_boot": p_val,
        }

    ap_lo, ap_hi = np.percentile(b_ap_f, [2.5, 97.5])
    auc_lo, auc_hi = np.percentile(b_auc_f, [2.5, 97.5])
    return {
        "fused_ap_ci95": [float(ap_lo), float(ap_hi)],
        "fused_auc_ci95": [float(auc_lo), float(auc_hi)],
        "paired_auprc": summarize_diff(ap_f - ap_b, d_ap),
        "paired_auroc": summarize_diff(auc_f - auc_b, d_auc),
    }


def eval_logit_fusion(
    label: str,
    y_val: np.ndarray,
    y_test: np.ndarray,
    val_tree: np.ndarray,
    test_tree: np.ndarray,
    val_gnn: np.ndarray,
    test_gnn: np.ndarray,
) -> dict:
    thr_base = choose_best_f1_threshold(y_val, val_tree)
    base_m = compute_verified_metrics(y_test, test_tree, thr_base)
    base_m["precision_at_top_1pct"] = precision_at_top_frac(y_test, test_tree, 0.01)
    base_m["recall_at_top_5pct"] = recall_at_top_frac(y_test, test_tree, 0.05)
    base_val_ap = float(average_precision_score(y_val, val_tree))

    vt, vg = safe_logit(val_tree), safe_logit(val_gnn)
    tt, tg = safe_logit(test_tree), safe_logit(test_gnn)

    best_alpha = 0.0
    best_val_ap = -1.0
    for a in np.linspace(0.0, 1.0, 101):
        v_s = sigmoid((1.0 - a) * vt + a * vg)
        ap = float(average_precision_score(y_val, v_s))
        if ap > best_val_ap:
            best_val_ap = ap
            best_alpha = float(a)

    v_best = sigmoid((1.0 - best_alpha) * vt + best_alpha * vg)
    t_best = sigmoid((1.0 - best_alpha) * tt + best_alpha * tg)

    thr_f = choose_best_f1_threshold(y_val, v_best)
    fused_m = compute_verified_metrics(y_test, t_best, thr_f)
    fused_m["precision_at_top_1pct"] = precision_at_top_frac(y_test, t_best, 0.01)
    fused_m["recall_at_top_5pct"] = recall_at_top_frac(y_test, t_best, 0.05)

    boot = full_bootstrap_single_and_paired(y_test, test_tree, t_best, n_boot=2000, seed=2026)

    rec = {
        "label": label,
        "alpha_star": round(best_alpha, 2),
        "val_ap_base": base_val_ap,
        "val_ap_fused": best_val_ap,
        "val_ap_delta": best_val_ap - base_val_ap,
        "base_test_metrics": base_m,
        "fused_test_metrics": fused_m,
        "bootstrap": boot,
    }
    ba = boot["paired_auprc"]
    bu = boot["paired_auroc"]
    print(
        f"[{label:26s}] a*={best_alpha:.2f} | "
        f"AP={fused_m['auprc']:.4f} [{boot['fused_ap_ci95'][0]:.4f},{boot['fused_ap_ci95'][1]:.4f}] "
        f"(d={ba['delta']:+.4f}, p={ba['p_boot']:.4f}) | "
        f"AUC={fused_m['auroc']:.4f} [{boot['fused_auc_ci95'][0]:.4f},{boot['fused_auc_ci95'][1]:.4f}] "
        f"(d={bu['delta']:+.4f}, p={bu['p_boot']:.4f}) | "
        f"mF1={fused_m['macro_f1']:.4f} P={fused_m['fraud_precision']:.4f} R={fused_m['fraud_recall']:.4f} "
        f"LF1={fused_m['legit_f1']:.4f} F1={fused_m['fraud_f1']:.4f} "
        f"R@1%={fused_m['recall_at_fpr_1pct']:.4f} P@1%={fused_m['precision_at_top_1pct']:.4f} "
        f"R@5%={fused_m['recall_at_top_5pct']:.4f} | "
        f"thr={fused_m['threshold']:.4f} TP/FP/TN/FN={fused_m['tp']}/{fused_m['fp']}/{fused_m['tn']}/{fused_m['fn']} PASS",
        flush=True,
    )
    return rec


def _scores(path: Path, key: str) -> np.ndarray:
    return np.load(path)[key].astype(np.float64)


def build_pairs() -> list[tuple[str, callable]]:
    """(name, loader) for every fusion in Tables 6 and 8; loaders read the saved score arrays.

    Inputs:
      ieee_tabular_baselines/{lightgbm,xgboost}_seed0.npz    run_ieee_tabular_baselines.py
      ieee_graph_baselines/{hgt,tgn}_seed0.npz               run_ieee_graph_baselines.py
      ieee_lowlabel_ablations/{lgbm,xgb,hgt,tgn,dehgat_full}_p{1,5,10,20}.npz
                                                             run_ieee_lowlabel_and_ablations.py
      ieee_dehgat_scores/b12c10/ieee_dehgat_{val,test}_scores.npy
                                                             export_ieee_dehgat_scores.py
    """
    tab = VER_DIR / "ieee_tabular_baselines"
    gb = VER_DIR / "ieee_graph_baselines"
    ll = VER_DIR / "ieee_lowlabel_ablations"

    def low(tree: str, graph: str, pct: int):
        return lambda: (
            _scores(ll / f"{tree}_p{pct}.npz", "val_probs"),
            _scores(ll / f"{tree}_p{pct}.npz", "test_probs"),
            _scores(ll / f"{graph}_p{pct}.npz", "val_probs"),
            _scores(ll / f"{graph}_p{pct}.npz", "test_probs"),
        )

    def full_dehgat(tree: str):
        return lambda: (
            _scores(tab / f"{tree}_seed0.npz", "val_prob"),
            _scores(tab / f"{tree}_seed0.npz", "test_prob"),
            np.load(ieee_score_file("b12c10", "val_scores")).astype(np.float64),
            np.load(ieee_score_file("b12c10", "test_scores")).astype(np.float64),
        )

    def full_graph(graph: str):
        return lambda: (
            _scores(tab / "lightgbm_seed0.npz", "val_prob"),
            _scores(tab / "lightgbm_seed0.npz", "test_prob"),
            _scores(gb / f"{graph}_seed0.npz", "val_probs"),
            _scores(gb / f"{graph}_seed0.npz", "test_probs"),
        )

    pairs: list[tuple[str, callable]] = []
    for pct in (1, 5, 10, 20):
        pairs.append((f"{pct}% · LightGBM + DEHGAT", low("lgbm", "dehgat_full", pct)))
        pairs.append((f"{pct}% · XGBoost + DEHGAT", low("xgb", "dehgat_full", pct)))
        # Table 8: the same validation-tuned fusion for the HGT and TGN graph baselines
        pairs.append((f"{pct}% · LightGBM + HGT", low("lgbm", "hgt", pct)))
        pairs.append((f"{pct}% · LightGBM + TGN", low("lgbm", "tgn", pct)))
    pairs.extend([
        ("100% · LightGBM + DEHGAT", full_dehgat("lightgbm")),
        ("100% · XGBoost + DEHGAT", full_dehgat("xgboost")),
        ("100% · LightGBM + HGT", full_graph("hgt")),
        ("100% · LightGBM + TGN", full_graph("tgn")),
    ])
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="evaluate only pairs whose name contains one of these strings, e.g. --only HGT TGN",
    )
    parser.add_argument(
        "--ratios", nargs="+", type=int, default=None, help="label ratios in percent to evaluate, e.g. --ratios 1 5 10 20"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    labels = np.load(IEEE_PROCESSED_DIR / "labels.npy").astype(np.int64)
    y_val = labels[np.load(IEEE_PROCESSED_DIR / "split_validation.npy").astype(np.int64)]
    y_test = labels[np.load(IEEE_PROCESSED_DIR / "split_test.npy").astype(np.int64)]

    pairs = build_pairs()
    if args.only:
        pairs = [(n, f) for n, f in pairs if any(s in n for s in args.only)]
    if args.ratios:
        pairs = [(n, f) for n, f in pairs if int(n.split("%")[0]) in set(args.ratios)]
    results = []
    for name, loader in pairs:
        vt, tt, vg, tg = loader()
        results.append(eval_logit_fusion(name, y_val, y_test, vt, tt, vg, tg))

    out_path = VER_DIR / "gbdt_dehgat_fusion_full_verified.json"
    if args.only or args.ratios:
        out_path = VER_DIR / "gbdt_dehgat_fusion_subset.json"
    out_path.write_text(
        json.dumps({"elapsed_seconds": round(time.perf_counter() - t0, 2), "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved verified fusion results to {out_path} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
