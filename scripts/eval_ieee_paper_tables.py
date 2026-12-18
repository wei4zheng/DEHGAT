#!/usr/bin/env python3
"""Threshold metrics, confusion matrices and out-of-time windows for the multi-seed IEEE-CIS runs.

Reads the per-seed predictions written by run_ieee_multiseed.py and reports, for every system:
  * test AUPRC, AUROC, Recall@FPR<=1% and the threshold metrics (Fraud precision / recall / F1,
    legitimate F1, macro-F1) at the threshold that maximises validation Fraud F1;
  * fused systems use the validation-selected graph weight (same rule as eval_ieee_multiseed.py)
    and then select their own threshold on the fused validation scores;
  * AUPRC in the four consecutive out-of-time windows of the test period (W1-W4, 29,527 test
    transactions each, in chronological order).
Values are averaged over seeds; the confusion matrices of one seed are also written.

Outputs: <OUTPUT_DIR>/ieee_multiseed/paper_tables.json and paper_tables.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import OUTPUT_DIR, setup_sys_path

setup_sys_path()

import numpy as np
from sklearn.metrics import average_precision_score

from eval_ieee_multiseed import ROOT, fuse, load, pick_alpha, stats
from run_ieee_graph_baselines import choose_best_f1_threshold, compute_verified_metrics

SINGLES = {"lr": "LR", "rf": "RF", "lgbm": "LightGBM", "xgb": "XGBoost", "lgbmagg": "LightGBM-agg",
           "sage": "GraphSAGE", "gat": "GAT", "rgcn": "R-GCN", "hgt": "HGT", "tgn": "TGN",
           "dehgat_sup": "DEHGAT-Graph (sup only)", "abl_static": "DEHGAT-Graph (static graph)",
           "dehgat_full": "DEHGAT-Graph"}
FUSED = {"LightGBM + HGT": ("lgbm", "hgt"), "LightGBM + TGN": ("lgbm", "tgn"),
         "XGBoost + DEHGAT-Graph": ("xgb", "dehgat_full"),
         "LightGBM-agg + DEHGAT-Graph": ("lgbmagg", "dehgat_full"),
         "DEHGAT": ("lgbm", "dehgat_full")}
METRICS = ["auprc", "auroc", "macro_f1", "fraud_precision", "fraud_recall", "legit_f1", "fraud_f1",
           "recall_at_fpr_1pct"]
N_WINDOWS = 4


def evaluate(yv, vs, yt, ts):
    thr = choose_best_f1_threshold(yv, vs)
    m = compute_verified_metrics(yt, ts, thr)
    m["threshold"] = float(thr)
    w = np.array_split(np.arange(len(yt)), N_WINDOWS)
    m["windows"] = [float(average_precision_score(yt[i], ts[i])) for i in w]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rates", nargs="+", type=int, default=[1, 5, 10, 20, 100])
    ap.add_argument("--confusion-seed", type=int, default=0)
    args = ap.parse_args()

    out = {"seeds": args.seeds, "by_rate": {}}
    for pct in args.rates:
        res = {}
        for seed in args.seeds:
            raw = {}
            for tag in SINGLES:
                t = "dehgat_full" if (tag == "dehgat_sup" and pct == 100) else tag
                if (ROOT / f"seed_{seed}" / f"{t}_p{pct}.npz").exists():
                    raw[tag] = load(seed, t, pct)
            for tag, (pv, pt, yv, yt) in raw.items():
                res.setdefault(SINGLES[tag], []).append(evaluate(yv, pv, yt, pt))
            for name, (a, b) in FUSED.items():
                if a in raw and b in raw:
                    yv, yt = raw[a][2], raw[a][3]
                    alpha = pick_alpha(yv, raw[a][0], raw[b][0])
                    m = evaluate(yv, fuse(raw[a][0], raw[b][0], alpha), yt, fuse(raw[a][1], raw[b][1], alpha))
                    m["alpha"] = alpha
                    res.setdefault(name, []).append(m)
        if not res:
            continue
        block = {}
        for name, runs in res.items():
            d = {k: stats([r[k] for r in runs]) for k in METRICS}
            d["windows"] = [stats([r["windows"][j] for r in runs]) for j in range(N_WINDOWS)]
            d["window_mean"] = stats([np.mean(r["windows"]) for r in runs])
            if "alpha" in runs[0]:
                d["alpha"] = stats([r["alpha"] for r in runs])
            if len(runs) == len(args.seeds):
                c = runs[args.seeds.index(args.confusion_seed)]
                d["confusion_seed"] = {k: c[k] for k in ("threshold", "tp", "fp", "tn", "fn") if k in c}
            block[name] = d
        out["by_rate"][str(pct)] = block
        print(f"{pct}% done", flush=True)

    # window statistics of the test labels (same for every seed)
    yt = load(args.seeds[0], "lgbm", 100)[3]
    out["window_frauds"] = [int(yt[i].sum()) for i in np.array_split(np.arange(len(yt)), N_WINDOWS)]
    out["window_sizes"] = [int(len(i)) for i in np.array_split(np.arange(len(yt)), N_WINDOWS)]
    (ROOT / "paper_tables.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = ["# IEEE-CIS paper tables (mean over seeds; ± sample SD for AUPRC)", "",
             f"Seeds {args.seeds}; window sizes {out['window_sizes']}, frauds {out['window_frauds']}", ""]
    for pct, block in out["by_rate"].items():
        lines += [f"## {pct}% training labels", "",
                  "| System | AUPRC | AUROC | macro-F1 | Fraud P | Fraud R | Legit F1 | Fraud F1 | R@FPR≤1% | W1 | W2 | W3 | W4 | W mean | confusion (seed) |",
                  "|---" * 15 + "|"]
        for name, d in block.items():
            cs = d.get("confusion_seed", {})
            conf = (f"thr {cs['threshold']:.4f} TP {cs['tp']} FP {cs['fp']} TN {cs['tn']} FN {cs['fn']}"
                    if "tp" in cs else "—")
            lines.append(f"| {name} | {d['auprc']['mean']:.4f} ± {d['auprc']['sd']:.4f} | "
                         + " | ".join(f"{d[k]['mean']:.4f}" for k in METRICS[1:]) + " | "
                         + " | ".join(f"{w['mean']:.4f}" for w in d["windows"])
                         + f" | {d['window_mean']['mean']:.4f} | {conf} |")
        lines.append("")
    (ROOT / "paper_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {ROOT / 'paper_tables.md'}")


if __name__ == "__main__":
    main()
