#!/usr/bin/env python3
"""Evaluate the multi-seed IEEE-CIS runs written by run_ieee_multiseed.py.

For every seed and label ratio:
  * single models: AUPRC, AUROC, Recall@FPR<=1%;
  * tree-graph logit fusion p = sigmoid((1-a) logit p_T + a logit p_G) with a chosen on the full
    validation set (grid 0, 0.01, ..., 1; ties go to a single branch, then to the smaller a),
    with a fixed in advance at 0.2, and with a chosen on 1,000 stratified validation labels;
  * the test AUPRC at every a (sensitivity curve).
Across seeds: mean, sample standard deviation, per-seed paired differences, the number of seeds
in which a system wins, and a two-sided p-value from a bootstrap that resamples the test set
(stratified by class) and averages the paired AUPRC difference over the seeds in each replicate.

Outputs: <OUTPUT_DIR>/ieee_multiseed/summary.json and summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import OUTPUT_DIR

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = OUTPUT_DIR / "ieee_multiseed"
ALPHAS = np.round(np.arange(0, 101) / 100.0, 2)
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def fuse(pt, pg, a):
    return 1.0 / (1.0 + np.exp(-((1 - a) * logit(pt) + a * logit(pg))))


def recall_at_fpr(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def pick_alpha(y, pt, pg, idx=None):
    if idx is not None:
        y, pt, pg = y[idx], pt[idx], pg[idx]
    aps = np.array([average_precision_score(y, fuse(pt, pg, a)) for a in ALPHAS])
    best = aps.max()
    tied = ALPHAS[np.isclose(aps, best, rtol=0, atol=1e-12)]
    for a in (0.0, 1.0):
        if a in tied:
            return float(a)
    return float(tied.min())


class FastAP:
    """AUPRC with sample weights in O(n) for a fixed score vector (ties handled like sklearn)."""

    def __init__(self, scores, y):
        self.order = np.argsort(-scores, kind="mergesort")
        s = scores[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
        self.y = y[self.order].astype(np.float64)

    def __call__(self, w):
        w = w[self.order]
        tp = np.cumsum(w * self.y)[self.ends]
        fp = np.cumsum(w * (1 - self.y))[self.ends]
        prec = tp / np.maximum(tp + fp, 1e-300)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def load(seed, tag, pct):
    z = np.load(ROOT / f"seed_{seed}" / f"{tag}_p{pct}.npz")
    return z["val_probs"].astype(np.float64), z["test_probs"].astype(np.float64), z["val_labels"], z["test_labels"]


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": [float(x) for x in v]}


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap_.add_argument("--rates", nargs="+", type=int, default=[1, 5, 10, 20, 100])
    ap_.add_argument("--bootstrap", type=int, default=1000)
    ap_.add_argument("--fixed-alpha", type=float, default=0.2)
    ap_.add_argument("--small-val", type=int, default=1000)
    args = ap_.parse_args()
    t0 = time.perf_counter()

    singles = ["lgbm", "lgbmagg", "xgb", "lr", "rf", "sage", "gat", "rgcn", "hgt", "tgn", "dehgat_sup", "dehgat_full"]
    fused_pairs = {
        "LightGBM + HGT": ("lgbm", "hgt"),
        "LightGBM + TGN": ("lgbm", "tgn"),
        "LightGBM + DEHGAT-Graph (sup only)": ("lgbm", "dehgat_sup"),
        "DEHGAT (LightGBM + DEHGAT-Graph)": ("lgbm", "dehgat_full"),
        "LightGBM-agg + HGT": ("lgbmagg", "hgt"),
        "LightGBM-agg + TGN": ("lgbmagg", "tgn"),
        "LightGBM-agg + DEHGAT-Graph": ("lgbmagg", "dehgat_full"),
        "XGBoost + DEHGAT-Graph": ("xgb", "dehgat_full"),
    }
    comparisons = [
        ("DEHGAT (LightGBM + DEHGAT-Graph)", "LightGBM"),
        ("DEHGAT (LightGBM + DEHGAT-Graph)", "LightGBM + HGT"),
        ("DEHGAT (LightGBM + DEHGAT-Graph)", "LightGBM + TGN"),
        ("DEHGAT (LightGBM + DEHGAT-Graph)", "LightGBM-agg"),
        ("LightGBM-agg + DEHGAT-Graph", "LightGBM-agg"),
        ("LightGBM-agg + DEHGAT-Graph", "LightGBM-agg + TGN"),
        ("LightGBM-agg + DEHGAT-Graph", "LightGBM-agg + HGT"),
        ("DEHGAT-Graph", "DEHGAT-Graph (sup only)"),
        ("DEHGAT (LightGBM + DEHGAT-Graph)", "LightGBM + DEHGAT-Graph (sup only)"),
        ("XGBoost + DEHGAT-Graph", "XGBoost"),
        ("DEHGAT-Graph", "HGT"),
        ("DEHGAT-Graph", "TGN"),
    ]
    names = {"lgbm": "LightGBM", "lgbmagg": "LightGBM-agg", "xgb": "XGBoost", "lr": "LR", "rf": "RF",
             "sage": "GraphSAGE", "gat": "GAT", "rgcn": "R-GCN", "hgt": "HGT", "tgn": "TGN",
             "dehgat_sup": "DEHGAT-Graph (sup only)", "dehgat_full": "DEHGAT-Graph"}

    out = {"seeds": args.seeds, "rates": args.rates, "fixed_alpha": args.fixed_alpha,
           "small_val": args.small_val, "bootstrap": args.bootstrap, "by_rate": {}}
    for pct in args.rates:
        per_seed_scores = {}   # system -> list of test score arrays (one per seed)
        rows = {}
        y_test = None
        for seed in args.seeds:
            raw = {}
            for tag in singles:
                t = "dehgat_full" if (tag == "dehgat_sup" and pct == 100) else tag
                if (ROOT / f"seed_{seed}" / f"{t}_p{pct}.npz").exists():
                    raw[tag] = load(seed, t, pct)
            if not raw:
                continue
            yv, yt = next(iter(raw.values()))[2], next(iter(raw.values()))[3]
            y_test = yt if y_test is None else y_test
            assert np.array_equal(y_test, yt)
            rng = np.random.default_rng(1000 + seed)
            pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
            n_pos = int(round(args.small_val * len(pos) / len(yv)))
            small_idx = np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, args.small_val - n_pos, replace=False)]

            for tag, (pv, pt, _, _) in raw.items():
                r = rows.setdefault(names[tag], {"auprc": [], "auroc": [], "recall_at_fpr_1pct": []})
                r["auprc"].append(average_precision_score(yt, pt))
                r["auroc"].append(roc_auc_score(yt, pt))
                r["recall_at_fpr_1pct"].append(recall_at_fpr(yt, pt))
                per_seed_scores.setdefault(names[tag], []).append(pt)
            for name, (tt, gg) in fused_pairs.items():
                if tt not in raw or gg not in raw:
                    continue
                pv_t, pt_t = raw[tt][0], raw[tt][1]
                pv_g, pt_g = raw[gg][0], raw[gg][1]
                a = pick_alpha(yv, pv_t, pv_g)
                a_small = pick_alpha(yv, pv_t, pv_g, small_idx)
                test = fuse(pt_t, pt_g, a)
                r = rows.setdefault(name, {"auprc": [], "auroc": [], "recall_at_fpr_1pct": [], "alpha": [],
                                           "auprc_fixed_alpha": [], "auprc_small_val": [], "alpha_small_val": [],
                                           "curve": []})
                r["auprc"].append(average_precision_score(yt, test))
                r["auroc"].append(roc_auc_score(yt, test))
                r["recall_at_fpr_1pct"].append(recall_at_fpr(yt, test))
                r["alpha"].append(a)
                r["auprc_fixed_alpha"].append(average_precision_score(yt, fuse(pt_t, pt_g, args.fixed_alpha)))
                r["auprc_small_val"].append(average_precision_score(yt, fuse(pt_t, pt_g, a_small)))
                r["alpha_small_val"].append(a_small)
                if name.startswith("DEHGAT (") or name == "LightGBM-agg + DEHGAT-Graph":
                    r["curve"].append([average_precision_score(yt, fuse(pt_t, pt_g, x)) for x in ALPHAS])
                per_seed_scores.setdefault(name, []).append(test)

        if not rows:
            continue
        summary_rows = {}
        for name, r in rows.items():
            d = {k: stats(v) for k, v in r.items() if k != "curve" and v}
            if r.get("curve"):
                d["curve_mean"] = [float(x) for x in np.mean(np.array(r["curve"]), axis=0)]
            summary_rows[name] = d

        # paired comparisons with seed + test-set bootstrap
        comp_out = []
        pos_idx, neg_idx = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)

        def weights():
            # the same stratified test resamples for every comparison at this ratio
            rng_b = np.random.default_rng(2026 + pct)
            for _ in range(args.bootstrap):
                yield (np.bincount(rng_b.choice(pos_idx, len(pos_idx)), minlength=len(y_test))
                       + np.bincount(rng_b.choice(neg_idx, len(neg_idx)), minlength=len(y_test))).astype(np.float64)

        for a_name, b_name in comparisons:
            if a_name not in per_seed_scores or b_name not in per_seed_scores:
                continue
            sa, sb = per_seed_scores[a_name], per_seed_scores[b_name]
            if len(sa) != len(sb):
                continue
            diffs = [average_precision_score(y_test, x) - average_precision_score(y_test, z) for x, z in zip(sa, sb)]
            fa = [FastAP(x, y_test) for x in sa]
            fb = [FastAP(z, y_test) for z in sb]
            boot = np.array([np.mean([f1(w) - f2(w) for f1, f2 in zip(fa, fb)]) for w in weights()])
            p = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
            p = max(p, 1.0 / args.bootstrap)
            comp_out.append({"a": a_name, "b": b_name, "mean_diff": float(np.mean(diffs)),
                             "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                             "diffs": [float(x) for x in diffs], "wins": int(sum(x > 0 for x in diffs)),
                             "n": len(diffs), "p_bootstrap": p,
                             "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]})
        out["by_rate"][str(pct)] = {"systems": summary_rows, "comparisons": comp_out}
        print(f"{pct}% done ({time.perf_counter() - t0:.0f}s)", flush=True)

    # ablations, if present
    abl = {}
    for pct in args.rates:
        keys = sorted({p.stem.rsplit("_p", 1)[0] for s in args.seeds
                       for p in (ROOT / f"seed_{s}").glob(f"abl_*_p{pct}.npz")})
        if not keys:
            continue
        res = {}
        for key in ["dehgat_full"] + keys:
            g, f = [], []
            for seed in args.seeds:
                try:
                    pv, pt, yv, yt = load(seed, key, pct)
                    lv, lt, _, _ = load(seed, "lgbm", pct)
                except FileNotFoundError:
                    continue
                g.append(average_precision_score(yt, pt))
                a = pick_alpha(yv, lv, pv)
                f.append(average_precision_score(yt, fuse(lt, pt, a)))
            if g:
                res[key] = {"graph_auprc": stats(g), "fused_auprc": stats(f)}
        abl[str(pct)] = res
    out["ablations"] = abl

    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = ["# Multi-seed IEEE-CIS results", "",
             f"Seeds {args.seeds}; values are mean ± SD of test AUPRC across seeds.", ""]
    for pct, block in out["by_rate"].items():
        lines += [f"## {pct}% training labels", "", "| System | AUPRC | AUROC | R@FPR≤1% | α (val) | AUPRC, α = "
                  f"{args.fixed_alpha} | AUPRC, α from {args.small_val} val labels |", "|---|---|---|---|---|---|---|"]
        for name, d in block["systems"].items():
            f = lambda k: f"{d[k]['mean']:.4f} ± {d[k]['sd']:.4f}" if k in d else "—"
            al = f"{d['alpha']['mean']:.2f}" if "alpha" in d else "—"
            lines.append(f"| {name} | {f('auprc')} | {f('auroc')} | {f('recall_at_fpr_1pct')} | {al} | "
                         f"{f('auprc_fixed_alpha')} | {f('auprc_small_val')} |")
        lines += ["", "| Comparison | mean ΔAUPRC ± SD | wins | bootstrap p | 95% CI |", "|---|---|---|---|---|"]
        for c in block["comparisons"]:
            lines.append(f"| {c['a']} vs {c['b']} | {c['mean_diff']:+.4f} ± {c['sd_diff']:.4f} | {c['wins']}/{c['n']} | "
                         f"{c['p_bootstrap']:.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] |")
        lines.append("")
    for pct, res in abl.items():
        lines += [f"## Ablations, {pct}% training labels", "", "| Variant | graph AUPRC | fused AUPRC |", "|---|---|---|"]
        for k, d in res.items():
            lines.append(f"| {k} | {d['graph_auprc']['mean']:.4f} ± {d['graph_auprc']['sd']:.4f} | "
                         f"{d['fused_auprc']['mean']:.4f} ± {d['fused_auprc']['sd']:.4f} |")
        lines.append("")
    (ROOT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {ROOT / 'summary.md'} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
