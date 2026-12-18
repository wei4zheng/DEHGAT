#!/usr/bin/env python3
"""Run 2,000-draw stratified paired Bootstrap + 9-way Holm-Bonferroni correction
for DEHGAT (Ours) [= LightGBM + DEHGAT, alpha*=0.14] vs. all 9 Table 6 baselines
(LR, RF, LightGBM, XGBoost, GraphSAGE, GAT, R-GCN, HGT, TGN), save verified JSON,
and render a quick-look dual-panel forest plot (the paper's figures are drawn in Visio)
(fig7_bootstrap_paired_verified.png) replacing Table 10(a) & Table 10(b).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import OUTPUT_DIR as OUT_DIR, REPO_ROOT as ROOT, ieee_score_file, setup_sys_path

setup_sys_path()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_saved_results import run_stratified_bootstrap


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def plot_forest(boot_res: dict[str, Any]) -> Path:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 12.0,
            "axes.titlesize": 14.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 10.8,
            "axes.linewidth": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    ap_rows = sorted(boot_res["paired_auprc"], key=lambda r: r["delta"])
    auc_rows = sorted(boot_res["paired_auroc"], key=lambda r: r["delta"])

    tabular_set = {"LightGBM", "XGBoost", "RF", "LR"}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)

    panels = [
        (
            axes[0],
            ap_rows,
            r"(a) Paired $\Delta$AUPRC (DEHGAT (Ours) vs. baselines)",
            r"$\Delta$AUPRC (95% stratified paired Bootstrap CI)",
            (-0.015, 0.258),
            0.204,
        ),
        (
            axes[1],
            auc_rows,
            r"(b) Paired $\Delta$AUROC (DEHGAT (Ours) vs. baselines)",
            r"$\Delta$AUROC (95% stratified paired Bootstrap CI)",
            (-0.008, 0.108),
            0.084,
        ),
    ]

    for ax, rows, title, xlabel, xlim, text_x in panels:
        y_pos = np.arange(len(rows))
        ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.1, zorder=1)
        ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.30, zorder=0)

        for i, r in enumerate(rows):
            comp = r["comparator"]
            d = float(r["delta"])
            lo, hi = float(r["ci95"][0]), float(r["ci95"][1])
            p_holm = float(r["holm_p_boot"])
            is_tab = comp in tabular_set
            color = "#E07A5F" if is_tab else "#2B4C7E"
            marker = "s" if is_tab else "o"

            # Horizontal 95% CI whisker + point estimate
            ax.errorbar(
                d,
                i,
                xerr=[[d - lo], [hi - d]],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=2.1,
                capsize=4.0,
                capthick=1.6,
                markersize=7.0,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=4,
            )

            stars = "***" if p_holm < 0.001 else ("**" if p_holm < 0.01 else ("*" if p_holm < 0.05 else ""))
            ax.text(
                hi + (xlim[1] - xlim[0]) * 0.022,
                i,
                f"+{d:.4f}{stars}",
                va="center",
                ha="left",
                fontsize=10.8,
                fontweight="bold" if p_holm < 0.01 else "normal",
                color="#1e293b",
                zorder=5,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"vs. {r['comparator']}" for r in rows])
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_xlim(xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(title)

    # Clean shared legend at bottom
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color="#E07A5F", marker="s", markersize=7, lw=2.1, label="vs. Tabular baselines"),
        Line2D([0], [0], color="#2B4C7E", marker="o", markersize=7, lw=2.1, label="vs. Graph baselines"),
        Line2D([0], [0], color="#64748b", linestyle="--", lw=1.1, label=r"Zero difference ($\Delta = 0$)"),
        Line2D([0], [0], color="none", label=r"$^{**}$Holm $p < 0.01$  ($B = 2{,}000$, 9-way Holm)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.tight_layout(rect=(0.0, 0.105, 1.0, 1.0))
    out_path = OUT_DIR / "fig7_bootstrap_paired_verified.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    t0 = time.perf_counter()
    y_ref = np.load(ieee_score_file("b12c10", "test_labels")).astype(np.int64)

    tab_dir = OUT_DIR / "ieee_tabular_baselines"
    gb_dir = OUT_DIR / "ieee_graph_baselines"
    fusion_full = json.loads((OUT_DIR / "gbdt_dehgat_fusion_full_verified.json").read_text(encoding="utf-8"))
    rec_100 = [r for r in fusion_full["results"] if r["label"] == "100% · LightGBM + DEHGAT"][0]
    alpha_star = float(rec_100["alpha_star"])

    lgb_probs = np.load(tab_dir / "lightgbm_seed0.npz")["test_prob"].astype(np.float64)
    dehgat_branch = np.load(ieee_score_file("b12c10", "test_scores")).astype(np.float64)
    ours_probs = sigmoid((1.0 - alpha_star) * safe_logit(lgb_probs) + alpha_star * safe_logit(dehgat_branch))

    assert abs(average_precision_score(y_ref, ours_probs) - rec_100["fused_test_metrics"]["auprc"]) < 1e-6
    assert abs(roc_auc_score(y_ref, ours_probs) - rec_100["fused_test_metrics"]["auroc"]) < 1e-6

    scores_map = {
        "DEHGAT (Ours)": ours_probs,
        "LR": np.load(tab_dir / "lr_seed0.npz")["test_prob"].astype(np.float64),
        "RF": np.load(tab_dir / "rf_seed0.npz")["test_prob"].astype(np.float64),
        "LightGBM": lgb_probs,
        "XGBoost": np.load(tab_dir / "xgboost_seed0.npz")["test_prob"].astype(np.float64),
        "GraphSAGE": np.load(gb_dir / "graphsage_seed0.npz")["test_probs"].astype(np.float64),
        "GAT": np.load(gb_dir / "gat_seed0.npz")["test_probs"].astype(np.float64),
        "R-GCN": np.load(gb_dir / "rgcn_seed0.npz")["test_probs"].astype(np.float64),
        "HGT": np.load(gb_dir / "hgt_seed0.npz")["test_probs"].astype(np.float64),
        "TGN": np.load(gb_dir / "tgn_seed0.npz")["test_probs"].astype(np.float64),
    }

    print("Running 2,000 stratified paired Bootstrap draws (DEHGAT (Ours) vs 9 baselines)...", flush=True)
    boot_res = run_stratified_bootstrap(y_ref, scores_map, primary_model="DEHGAT (Ours)", n_boot=2000, seed=2026)

    out_json = OUT_DIR / "bootstrap_100pct_ours_verified.json"
    out_json.write_text(json.dumps(boot_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {out_json}", flush=True)

    print("\n=== Paired AUPRC (DEHGAT (Ours) vs 9 baselines, 9-way Holm) ===")
    for r in boot_res["paired_auprc"]:
        print(
            f"  vs {r['comparator']:10s}: d={r['delta']:+.4f} "
            f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] SE={r['boot_se']:.4f} "
            f"raw_p={r['raw_p_boot']:.6f} holm_p={r['holm_p_boot']:.6f}"
        )

    print("\n=== Paired AUROC (DEHGAT (Ours) vs 9 baselines, 9-way Holm) ===")
    for r in boot_res["paired_auroc"]:
        print(
            f"  vs {r['comparator']:10s}: d={r['delta']:+.4f} "
            f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] SE={r['boot_se']:.4f} "
            f"raw_p={r['raw_p_boot']:.6f} holm_p={r['holm_p_boot']:.6f}"
        )

    fig_path = plot_forest(boot_res)
    print(f"\n[OK] Saved {fig_path} in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
