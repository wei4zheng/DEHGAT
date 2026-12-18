#!/usr/bin/env python3
"""Quick-look plots (the paper's figures are redrawn in Visio) for Figure 4, Figure 5,
and Figure 6 with a single primary DEHGAT (Ours) system alongside baselines.

- Font: Times New Roman (+ STIX math matching Times)
- Single DEHGAT series labeled "DEHGAT (Ours)" (using the verified full
  LightGBM + DEHGAT system scores)
- No arrows, callout boxes, or text annotations inside plots
- Figure 4 rendered as a clean grouped bar chart (not a line chart)
- Strict < 1e-6 metric verification assertions against verified JSON reports
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import OUTPUT_DIR as OUT_DIR, REPO_ROOT as ROOT, ieee_score_file, setup_sys_path

setup_sys_path()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 12.5,
            "axes.titlesize": 14.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 13.0,
            "xtick.labelsize": 12.0,
            "ytick.labelsize": 12.0,
            "legend.fontsize": 11.2,
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def build_fig4(
    low_label_curves: dict[str, Any],
    fusion_results: list[dict[str, Any]],
) -> Path:
    """Figure 4: Grouped bar chart of AUPRC and Recall@FPR<=1% across label ratios."""
    rates = [1, 5, 10, 20, 100]
    x_pos = np.arange(len(rates), dtype=np.float64)

    # Extract verified DEHGAT (Ours) = full LightGBM + DEHGAT system across 1%..100%
    ours_pts: dict[str, dict[str, float]] = {}
    for rec in fusion_results:
        lbl = rec["label"]
        if "LightGBM + DEHGAT" in lbl:
            pct = lbl.split("%")[0].strip()
            fm = rec["fused_test_metrics"]
            ours_pts[pct] = {
                "auprc": float(fm["auprc"]),
                "recall_at_fpr_1pct": float(fm["recall_at_fpr_1pct"]),
            }
    for r in rates:
        assert str(r) in ours_pts, f"Missing DEHGAT (Ours) point at {r}%"

    model_specs = [
        ("DEHGAT (Ours)", ours_pts, "#2B4C7E"),
        ("LightGBM", low_label_curves["LightGBM"], "#E07A5F"),
        ("XGBoost", low_label_curves["XGBoost"], "#3D9991"),
        ("HGT", low_label_curves["HGT"], "#F2CC8F"),
        ("TGN", low_label_curves["TGN"], "#8E7DBE"),
    ]

    n_models = len(model_specs)
    bar_w = 0.155
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_w

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.3), dpi=300)

    for idx, (m_name, pts, color) in enumerate(model_specs):
        aps = [pts[str(r)]["auprc"] for r in rates]
        r1s = [pts[str(r)]["recall_at_fpr_1pct"] for r in rates]
        lw_edge = 0.75 if idx == 0 else 0.55
        axes[0].bar(
            x_pos + offsets[idx],
            aps,
            width=bar_w,
            color=color,
            edgecolor="#334155",
            linewidth=lw_edge,
            label=m_name,
            zorder=3,
        )
        axes[1].bar(
            x_pos + offsets[idx],
            r1s,
            width=bar_w,
            color=color,
            edgecolor="#334155",
            linewidth=lw_edge,
            label=m_name,
            zorder=3,
        )

    axes[0].set_ylim(0.0, 0.55)
    axes[1].set_ylim(0.0, 0.45)

    for ax, ylabel, title in (
        (axes[0], "Test AUPRC (Average Precision)", "(a) AUPRC vs. training label visibility"),
        (axes[1], r"Test Recall@FPR$\leq$1%", r"(b) Recall@FPR$\leq$1% vs. training label visibility"),
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{r}%" for r in rates])
        ax.set_xlim(-0.55, len(rates) - 0.45)
        ax.set_xlabel(r"Training label visibility $\eta$ (strict chronological 60/20/20)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.tight_layout(rect=(0.0, 0.125, 1.0, 1.0))
    out_path = OUT_DIR / "fig4_label_ratios_verified.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig5(
    window_eval: dict[str, Any],
    fusion_windows: list[dict[str, Any]],
) -> Path:
    """Figure 5: Out-of-Time AUPRC across 4 consecutive test windows (W1-W4)."""
    win_by_name = {row["model"]: row for row in window_eval["models"]}

    ours_row = [r for r in fusion_windows if "主配置" in r["model"]][0]
    win_by_name["DEHGAT (Ours)"] = ours_row

    # Single DEHGAT series + 7 clean baselines (4x2 balanced legend)
    plot_spec = [
        ("DEHGAT (Ours)", "#1b365d", "-", "o", 2.5, 6.5, 10),
        ("LightGBM", "#c0392b", "--", "s", 1.9, 5.5, 8),
        ("XGBoost", "#e67e22", "-.", "^", 1.7, 5.5, 7),
        ("RF", "#8c564b", ":", "D", 1.6, 5.0, 6),
        ("HGT", "#2e8b57", "-.", "v", 1.6, 5.2, 6),
        ("GAT", "#16a085", ":", "p", 1.6, 5.4, 5),
        ("TGN", "#7d5ba6", "--", "P", 1.6, 5.4, 5),
        ("LR", "#6c757d", "--", "x", 1.5, 5.2, 4),
    ]

    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=300)
    x = np.arange(1, 5)

    for name, col, ls, mk, lw, ms, zo in plot_spec:
        row = win_by_name[name]
        vals = [row["windows"][i]["auprc"] for i in range(4)]
        mec = "white" if name == "DEHGAT (Ours)" else col
        mew = 0.8 if name == "DEHGAT (Ours)" else 0.5
        ax.plot(
            x,
            vals,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=ms,
            markerfacecolor=col,
            markeredgecolor=mec,
            markeredgewidth=mew,
            zorder=zo,
            label=f"{name} (avg={row['avg_auprc']:.4f})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"W{i+1}\n(n={w['transactions']:,}, {w['fraud_rate_pct']:.2f}%)"
            for i, w in enumerate(window_eval["window_meta"])
        ]
    )
    ax.set_xlim(0.82, 4.18)
    ax.set_ylim(0.26, 0.58)
    ax.set_ylabel("AUPRC (Average Precision)")
    ax.set_title("Out-of-Time AUPRC across 4 Consecutive Test Windows (IEEE-CIS, 100% labels)")
    ax.grid(linestyle="--", linewidth=0.6, alpha=0.30)
    ax.legend(
        fontsize=10.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.175),
        ncol=4,
        columnspacing=1.1,
        handlelength=2.0,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    out_path = OUT_DIR / "fig5_rolling_windows_verified.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig6(fusion_results: list[dict[str, Any]]) -> Path:
    """Figure 6: PR & ROC curves on 100% strict-time IEEE-CIS test set."""
    y_ref = np.load(ieee_score_file("b12c10", "test_labels")).astype(np.int64)

    tab_dir = OUT_DIR / "ieee_tabular_baselines"
    gb_dir = OUT_DIR / "ieee_graph_baselines"

    lgb_probs = np.load(tab_dir / "lightgbm_seed0.npz")["test_prob"].astype(np.float64)
    xgb_probs = np.load(tab_dir / "xgboost_seed0.npz")["test_prob"].astype(np.float64)
    rf_probs = np.load(tab_dir / "rf_seed0.npz")["test_prob"].astype(np.float64)
    lr_probs = np.load(tab_dir / "lr_seed0.npz")["test_prob"].astype(np.float64)
    gat_probs = np.load(gb_dir / "gat_seed0.npz")["test_probs"].astype(np.float64)
    hgt_probs = np.load(gb_dir / "hgt_seed0.npz")["test_probs"].astype(np.float64)
    tgn_probs = np.load(gb_dir / "tgn_seed0.npz")["test_probs"].astype(np.float64)
    dehgat_branch = np.load(ieee_score_file("b12c10", "test_scores")).astype(np.float64)

    # Exact verified 100% DEHGAT (Ours) full system (alpha* = 0.14 from validation)
    rec_100 = [r for r in fusion_results if r["label"] == "100% · LightGBM + DEHGAT"][0]
    alpha_star = float(rec_100["alpha_star"])
    ours_probs = sigmoid((1.0 - alpha_star) * safe_logit(lgb_probs) + alpha_star * safe_logit(dehgat_branch))

    ap_check = float(average_precision_score(y_ref, ours_probs))
    auc_check = float(roc_auc_score(y_ref, ours_probs))
    assert abs(ap_check - rec_100["fused_test_metrics"]["auprc"]) < 1e-6
    assert abs(auc_check - rec_100["fused_test_metrics"]["auroc"]) < 1e-6

    scores_map = {
        "DEHGAT (Ours)": ours_probs,
        "LightGBM": lgb_probs,
        "XGBoost": xgb_probs,
        "RF": rf_probs,
        "GAT": gat_probs,
        "HGT": hgt_probs,
        "TGN": tgn_probs,
        "LR": lr_probs,
    }

    styles = {
        "DEHGAT (Ours)": ("#1b365d", "-", 2.4, 10),
        "LightGBM": ("#c0392b", "--", 1.85, 8),
        "XGBoost": ("#e67e22", "-.", 1.65, 7),
        "RF": ("#8c564b", ":", 1.6, 6),
        "GAT": ("#16a085", ":", 1.6, 5),
        "HGT": ("#2e8b57", "-.", 1.6, 5),
        "TGN": ("#7d5ba6", "--", 1.55, 5),
        "LR": ("#6c757d", "--", 1.45, 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=300)

    for name, scores in scores_map.items():
        col, ls, lw, zo = styles[name]
        prec, rec, _ = precision_recall_curve(y_ref, scores)
        ap = average_precision_score(y_ref, scores)
        axes[0].plot(rec, prec, label=f"{name} (AP={ap:.4f})", color=col, linestyle=ls, linewidth=lw, zorder=zo)

        fpr, tpr, _ = roc_curve(y_ref, scores)
        auc = roc_auc_score(y_ref, scores)
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", color=col, linestyle=ls, linewidth=lw, zorder=zo)

    axes[0].set_title("(a) Precision–Recall curve")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(linestyle="--", linewidth=0.6, alpha=0.30)
    axes[0].legend(fontsize=10.3, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    axes[1].plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=0.9, zorder=1)
    axes[1].axvline(0.01, color="#555555", linestyle=":", linewidth=1.05, label="FPR = 1%", zorder=2)
    axes[1].set_title("(b) ROC curve")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(linestyle="--", linewidth=0.6, alpha=0.30)
    axes[1].legend(fontsize=10.3, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    fig.tight_layout()
    out_path = OUT_DIR / "fig6_pr_roc_verified.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    configure_style()
    eval_tables = json.loads((OUT_DIR / "verified_eval_tables.json").read_text(encoding="utf-8"))
    fusion_full = json.loads((OUT_DIR / "gbdt_dehgat_fusion_full_verified.json").read_text(encoding="utf-8"))
    fusion_abl = json.loads((OUT_DIR / "fusion_ablations_7_11a_verified.json").read_text(encoding="utf-8"))

    p4 = build_fig4(eval_tables["low_label_curves"], fusion_full["results"])
    print(f"[OK] Saved {p4}")
    p5 = build_fig5(eval_tables["four_window_eval"], fusion_abl["table11a_four_windows"])
    print(f"[OK] Saved {p5}")
    p6 = build_fig6(fusion_full["results"])
    print(f"[OK] Saved {p6}")


if __name__ == "__main__":
    main()
