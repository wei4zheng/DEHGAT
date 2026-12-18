#!/usr/bin/env python3
"""Zero-training evaluation of LightGBM + DEHGAT across:
- Table 7: 10% label-visibility component ablations (fixed alpha*=0.19 & val-retuned alpha*, + LightGBM Only)
- Table 7a: Burst card counterfactual (Card proxy 5450, 1,422 tx in test set) under fixed alpha*=0.14
- Table 7b: EMA Teacher vs Student isolation under LightGBM + DEHGAT (1%, 5%, 10%, 20% IEEE-CIS)
- Table 11(a): 4 consecutive out-of-time test windows (W1-W4) for LightGBM + DEHGAT & controls

All thresholds are frozen on validation set, all confusion matrices pass math consistency assertions,
and 2,000 stratified paired Bootstrap + Holm tests (seed=2026) are computed for Table 7.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IEEE_PROCESSED_DIR as PROC_DIR, OUTPUT_DIR as VER_DIR, REPO_ROOT as ROOT, ieee_score_file, setup_sys_path

setup_sys_path()

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_saved_results import (
    precision_at_top_frac,
    recall_at_top_frac,
    run_stratified_bootstrap,
)
from run_ieee_graph_baselines import choose_best_f1_threshold, compute_verified_metrics


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def logit_blend(p_tree: np.ndarray, p_gnn: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return np.asarray(p_tree, dtype=np.float64)
    if alpha >= 1.0:
        return np.asarray(p_gnn, dtype=np.float64)
    return sigmoid((1.0 - alpha) * safe_logit(p_tree) + alpha * safe_logit(p_gnn))


def main() -> None:
    t0 = time.perf_counter()
    dg_stats = json.loads((VER_DIR / "data_graph_stats.json").read_text(encoding="utf-8"))
    cuts = dg_stats["four_test_windows"]["cuts"]

    labels_all = np.load(PROC_DIR / "labels.npy").astype(np.int64)
    proxy_ids = np.load(PROC_DIR / "proxy_ids.npy").astype(np.int64)
    s_va = np.load(PROC_DIR / "split_validation.npy").astype(np.int64)
    s_te = np.load(PROC_DIR / "split_test.npy").astype(np.int64)
    y_val = labels_all[s_va]
    y_test = labels_all[s_te]

    # Load 10% LightGBM & all 10% DEHGAT ablations
    ll_dir = VER_DIR / "ieee_lowlabel_ablations"
    ll_summary = json.loads((ll_dir / "summary_seed0.json").read_text(encoding="utf-8"))
    lgb_10 = np.load(ll_dir / "lgbm_p10.npz")
    val_lgb_10 = lgb_10["val_probs"].astype(np.float64)
    test_lgb_10 = lgb_10["test_probs"].astype(np.float64)

    # ---- 1. Table 7: 10% Ablations under LightGBM + DEHGAT ----
    alpha_fixed_10 = 0.19  # Exact val-optimal alpha* of Full LightGBM + DEHGAT @ 10%
    print("\n================ TABLE 7: 10% ABLATIONS (LightGBM + DEHGAT, fixed alpha=0.19) ================")
    t7_fixed_rows = []
    t7_fixed_scores = {}
    t7_retuned_rows = []

    for rec in ll_summary["ablations_10pct"]:
        name = rec["ablation_name"]
        key = rec["key"]
        blob = np.load(ll_dir / f"{key}.npz")
        v_gnn = blob["val_probs"].astype(np.float64)
        t_gnn = blob["test_probs"].astype(np.float64)
        t_stu = blob["student_test_probs"].astype(np.float64)

        # (a) Fixed alpha=0.19 (controls fusion weight across all ablations)
        v_f = logit_blend(val_lgb_10, v_gnn, alpha_fixed_10)
        t_f = logit_blend(test_lgb_10, t_gnn, alpha_fixed_10)
        t_f_stu = logit_blend(test_lgb_10, t_stu, alpha_fixed_10)
        thr = choose_best_f1_threshold(y_val, v_f)
        m = compute_verified_metrics(y_test, t_f, thr)
        m["precision_at_top_1pct"] = precision_at_top_frac(y_test, t_f, 0.01)
        m["recall_at_top_5pct"] = recall_at_top_frac(y_test, t_f, 0.05)
        m["student_fused_auprc"] = float(average_precision_score(y_test, t_f_stu))
        m["student_fused_auroc"] = float(roc_auc_score(y_test, t_f_stu))
        m["variant"] = f"LightGBM + DEHGAT ({name})" if name != "Full DEHGAT" else "Full LightGBM + DEHGAT"
        m["ablation_name"] = name
        m["alpha"] = alpha_fixed_10
        t7_fixed_rows.append(m)
        t7_fixed_scores[m["variant"]] = t_f

        # (b) Also check val-retuned alpha* for transparency
        best_a, best_vap = 0.0, -1.0
        for a in np.linspace(0.0, 1.0, 101):
            ap = float(average_precision_score(y_val, logit_blend(val_lgb_10, v_gnn, float(a))))
            if ap > best_vap:
                best_vap, best_a = ap, float(a)
        v_r = logit_blend(val_lgb_10, v_gnn, best_a)
        t_r = logit_blend(test_lgb_10, t_gnn, best_a)
        thr_r = choose_best_f1_threshold(y_val, v_r)
        mr = compute_verified_metrics(y_test, t_r, thr_r)
        mr["variant"] = m["variant"]
        mr["alpha_star"] = round(best_a, 2)
        t7_retuned_rows.append(mr)

    # Add LightGBM Only (w/o DEHGAT, alpha=0) as final ablation row!
    thr_lgb10 = choose_best_f1_threshold(y_val, val_lgb_10)
    m_lgb10 = compute_verified_metrics(y_test, test_lgb_10, thr_lgb10)
    m_lgb10["precision_at_top_1pct"] = precision_at_top_frac(y_test, test_lgb_10, 0.01)
    m_lgb10["recall_at_top_5pct"] = recall_at_top_frac(y_test, test_lgb_10, 0.05)
    m_lgb10["student_fused_auprc"] = None
    m_lgb10["student_fused_auroc"] = None
    m_lgb10["variant"] = "w/o DEHGAT (LightGBM Only)"
    m_lgb10["ablation_name"] = "w/o DEHGAT (LightGBM Only)"
    m_lgb10["alpha"] = 0.0
    t7_fixed_rows.append(m_lgb10)
    t7_fixed_scores[m_lgb10["variant"]] = test_lgb_10

    boot_t7 = run_stratified_bootstrap(
        y_test, t7_fixed_scores, primary_model="Full LightGBM + DEHGAT", n_boot=2000, seed=2026
    )
    boot_t7_paired_ap = {r["comparator"]: r for r in boot_t7["paired_auprc"]}
    full_ap_10 = t7_fixed_rows[0]["auprc"]

    for m in t7_fixed_rows:
        v = m["variant"]
        ci = boot_t7["single_model_cis"][v]
        m["ap_ci95"] = ci["ap_ci95"]
        m["auc_ci95"] = ci["auc_ci95"]
        if v in boot_t7_paired_ap:
            pr = boot_t7_paired_ap[v]
            m["delta_vs_full"] = -pr["delta"]  # variant - full
            m["holm_p_vs_full"] = pr["holm_p_boot"]
            m["raw_p_vs_full"] = pr["raw_p_boot"]
        else:
            m["delta_vs_full"] = 0.0
            m["holm_p_vs_full"] = None
            m["raw_p_vs_full"] = None
        stu_s = "—" if m["student_fused_auprc"] is None else f"{m['student_fused_auprc']:.4f}"
        hp_s = "—" if m["holm_p_vs_full"] is None else f"{m['holm_p_vs_full']:.4f}"
        print(
            f"  {v:44s} | AP={m['auprc']:.4f} [{ci['ap_ci95'][0]:.4f},{ci['ap_ci95'][1]:.4f}] "
            f"(d={m['auprc']-full_ap_10:+.4f}, Holm_p={hp_s}) | AUC={m['auroc']:.4f} | "
            f"mF1={m['macro_f1']:.4f} F1={m['fraud_f1']:.4f} R@1%={m['recall_at_fpr_1pct']:.4f} | stu={stu_s} PASS",
            flush=True,
        )

    print("\n  [Check val-retuned alpha* for Table 7]:")
    for mr in t7_retuned_rows:
        print(
            f"    {mr['variant']:44s} | a*={mr['alpha_star']:.2f} | AP={mr['auprc']:.4f} "
            f"(d={mr['auprc']-t7_retuned_rows[0]['auprc']:+.4f}) | AUC={mr['auroc']:.4f} | F1={mr['fraud_f1']:.4f}"
        )

    # ---- 2. Table 7a: Burst Card Counterfactual under LightGBM + DEHGAT (alpha=0.14) ----
    print("\n================ TABLE 7a: BURST CARD COUNTERFACTUAL (100%, alpha=0.14) ================")
    lgb_100 = np.load(VER_DIR / "ieee_tabular_baselines" / "lightgbm_seed0.npz")
    test_lgb_100 = lgb_100["test_prob"].astype(np.float64)
    val_lgb_100 = lgb_100["val_prob"].astype(np.float64)

    # Exact burst card proxy_id = 5450 (1,422 tx = 1.2% of test set, identified in Table 7a)
    test_cards = proxy_ids[s_te, 0]
    burst_card_id = 5450
    burst_mask = test_cards == burst_card_id
    print(f"  Burst card proxy_id={burst_card_id}, count={int(burst_mask.sum())} ({burst_mask.mean()*100:.2f}%), frauds={int(y_test[burst_mask].sum())}")

    alpha_100 = 0.14
    t7a_rows = []
    for label, path in [
        ("LightGBM + DEHGAT (b=50, w/o clip10)", ieee_score_file("b50_noclip", "test_scores")),
        ("LightGBM + DEHGAT (b=12, w/o clip10)", ieee_score_file("b12_noclip", "test_scores")),
        ("LightGBM + DEHGAT (b=12, clip10)", ieee_score_file("b12c10", "test_scores")),
        ("LightGBM Only (w/o DEHGAT)", None),
    ]:
        if path is None:
            sc_fused = test_lgb_100
            sc_gnn = None
        else:
            sc_gnn = np.load(path).astype(np.float64)
            sc_fused = logit_blend(test_lgb_100, sc_gnn, alpha_100)
        ap_all = float(average_precision_score(y_test, sc_fused))
        ap_no_burst = float(average_precision_score(y_test[~burst_mask], sc_fused[~burst_mask]))
        sat_fused = float((sc_fused[burst_mask] > 0.9).mean())
        sat_gnn = float((sc_gnn[burst_mask] > 0.9).mean()) if sc_gnn is not None else 0.0
        row = {
            "variant": label,
            "full_test_auprc": ap_all,
            "excl_burst_card_auprc": ap_no_burst,
            "burst_card_sat_gt09_fused": sat_fused,
            "burst_card_sat_gt09_dehgat": sat_gnn,
        }
        t7a_rows.append(row)
        print(
            f"  {label:40s} | all_AP={ap_all:.4f} | no_card_AP={ap_no_burst:.4f} "
            f"| fused_sat>0.9={sat_fused*100:.2f}% | dehgat_sat>0.9={sat_gnn*100:.1f}%"
        )

    # ---- 3. Table 7b: EMA Teacher vs Student under LightGBM + DEHGAT (1%, 5%, 10%, 20%) ----
    print("\n================ TABLE 7b: EMA TEACHER VS STUDENT (LightGBM + DEHGAT) ================")
    alpha_by_pct = {1: 0.22, 5: 0.19, 10: 0.19, 20: 0.20}
    t7b_rows = []
    for pct, alpha_p in alpha_by_pct.items():
        lgb_p = np.load(ll_dir / f"lgbm_p{pct}.npz")["test_probs"].astype(np.float64)
        for tag, disp in [
            (f"dehgat_full_p{pct}", f"IEEE-CIS ({pct}%, LightGBM + DEHGAT full)"),
        ] + ([(f"dehgat_sup_p{pct}", f"IEEE-CIS ({pct}%, LightGBM + DEHGAT Sup. Only)")] if pct == 1 else []):
            blob = np.load(ll_dir / f"{tag}.npz")
            sc_ema = logit_blend(lgb_p, blob["test_probs"], alpha_p)
            sc_stu = logit_blend(lgb_p, blob["student_test_probs"], alpha_p)
            ap_e, auc_e = float(average_precision_score(y_test, sc_ema)), float(roc_auc_score(y_test, sc_ema))
            ap_s, auc_s = float(average_precision_score(y_test, sc_stu)), float(roc_auc_score(y_test, sc_stu))
            row = {
                "setting": disp,
                "alpha": alpha_p,
                "ema_auprc": ap_e,
                "student_auprc": ap_s,
                "delta_auprc": ap_e - ap_s,
                "ema_auroc": auc_e,
                "student_auroc": auc_s,
                "delta_auroc": auc_e - auc_s,
            }
            t7b_rows.append(row)
            print(
                f"  {disp:48s} | EMA AP={ap_e:.4f} vs Stu AP={ap_s:.4f} (d={ap_e-ap_s:+.4f}) "
                f"| EMA AUC={auc_e:.4f} vs Stu AUC={auc_s:.4f} (d={auc_e-auc_s:+.4f})"
            )

    # ---- 4. Table 11(a): 4 Consecutive Test Windows (W1-W4) for LightGBM + DEHGAT ----
    print("\n================ TABLE 11(a): 4 CONSECUTIVE TEST WINDOWS (100%) ================")
    static100_test = np.load(ll_dir / "dehgat_static_p100.npz")["test_probs"].astype(np.float64)
    b50_test = np.load(ieee_score_file("b50_noclip", "test_scores")).astype(np.float64)
    b12_noclip_test = np.load(ieee_score_file("b12_noclip", "test_scores")).astype(np.float64)
    dehgat100_test = np.load(ieee_score_file("b12c10", "test_scores")).astype(np.float64)

    win_candidates = [
        ("LightGBM (纯树基线)", test_lgb_100),
        ("LightGBM + DEHGAT (Static Graph, α=0.14)", logit_blend(test_lgb_100, static100_test, 0.14)),
        ("LightGBM + DEHGAT (b=50, w/o clip10, α=0.14)", logit_blend(test_lgb_100, b50_test, 0.14)),
        ("LightGBM + DEHGAT (b=12, w/o clip10, α=0.14)", logit_blend(test_lgb_100, b12_noclip_test, 0.14)),
        ("LightGBM + DEHGAT (主配置, α*=0.14)", logit_blend(test_lgb_100, dehgat100_test, 0.14)),
    ]
    t11a_rows = []
    for name, sc in win_candidates:
        ws = []
        for i in range(4):
            lo, hi = cuts[i], cuts[i + 1]
            yw, sw = y_test[lo:hi], sc[lo:hi]
            ws.append({"auprc": float(average_precision_score(yw, sw)), "auroc": float(roc_auc_score(yw, sw))})
        aps = [w["auprc"] for w in ws]
        aucs = [w["auroc"] for w in ws]
        row = {
            "model": name,
            "windows": ws,
            "avg_auprc": float(np.mean(aps)),
            "worst_auprc": float(np.min(aps)),
            "avg_auroc": float(np.mean(aucs)),
        }
        t11a_rows.append(row)
        print(
            f"  {name:46s} | W1={aps[0]:.4f} W2={aps[1]:.4f} W3={aps[2]:.4f} W4={aps[3]:.4f} "
            f"| Avg={row['avg_auprc']:.4f} Worst={row['worst_auprc']:.4f} AvgAUC={row['avg_auroc']:.4f}"
        )

    out_path = VER_DIR / "fusion_ablations_7_11a_verified.json"
    out_path.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "table7_fixed_alpha": t7_fixed_rows,
                "table7_retuned_alpha": t7_retuned_rows,
                "table7_bootstrap": boot_t7,
                "table7a_burst_card": t7a_rows,
                "table7b_ema_isolation": t7b_rows,
                "table11a_four_windows": t11a_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved all verified fusion ablation & window results to {out_path} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
