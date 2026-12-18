#!/usr/bin/env python3
"""Run 4 standard tabular baselines (LR, RF, LightGBM, XGBoost) on IEEE-CIS under
the EXACT same strict chronological 60/20/20 split, 431-dim training-only
preprocessed features, validation-AP early stopping, and frozen validation-F1
threshold protocol as DEHGAT (seed=0, 100% training labels).

Saves full validation & test probability archives (.npz) and mathematically
verified JSON summaries under:
  <DEHGAT_OUTPUT_DIR>/ieee_tabular_baselines/
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IEEE_PROCESSED_DIR as PROC_DIR, OUTPUT_DIR, REPO_ROOT as PROJECT_ROOT, setup_sys_path

setup_sys_path()

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

OUT_DIR = OUTPUT_DIR / "ieee_tabular_baselines"


def preload_libomp() -> None:
    """Ensure bundled libomp.dylib is loaded for LightGBM/XGBoost on macOS."""
    candidates: list[Path] = []
    for pkg, rel in (("sklearn", ".dylibs/libomp.dylib"), ("torch", "lib/libomp.dylib")):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.origin:
            candidates.append(Path(spec.origin).resolve().parent / rel)
    for path in candidates:
        if path.exists():
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                pass


def choose_val_f1_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Maximize Fraud-F1 on validation scores (+ all-negative option; tie -> higher threshold)."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    if thresholds.size == 0:
        return 1.0
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best_f1 = float(np.max(f1))
    if best_f1 <= 0.0:
        return float(np.max(probs) + 1e-6)
    best_idx = np.flatnonzero(np.isclose(f1, best_f1, rtol=0.0, atol=1e-12))
    return float(thresholds[best_idx[-1]])


def recall_at_fpr_le(labels: np.ndarray, probs: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(labels, probs)
    elig = np.flatnonzero(fpr <= target_fpr)
    return 0.0 if elig.size == 0 else float(tpr[elig[-1]])


def precision_at_top_frac(labels: np.ndarray, probs: np.ndarray, frac: float) -> float:
    k = max(1, int(round(len(labels) * frac)))
    top_idx = np.argpartition(-probs, k - 1)[:k]
    return float(labels[top_idx].mean())


def recall_at_top_frac(labels: np.ndarray, probs: np.ndarray, frac: float) -> float:
    k = max(1, int(round(len(labels) * frac)))
    top_idx = np.argpartition(-probs, k - 1)[:k]
    return float(labels[top_idx].sum() / max(1, labels.sum()))


def evaluate_and_verify(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    ap = float(average_precision_score(labels, probs))
    auc = float(roc_auc_score(labels, probs))
    r_fpr1 = recall_at_fpr_le(labels, probs, 0.01)
    p_top1 = precision_at_top_frac(labels, probs, 0.01)
    r_top5 = recall_at_top_frac(labels, probs, 0.05)

    pred = (probs >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, pred, labels=[0, 1]).ravel())
    assert tn + fp + fn + tp == len(labels)
    assert tp + fn == int(labels.sum())

    f_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f_f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    l_f1 = 2.0 * tn / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    m_f1 = 0.5 * (f_f1 + l_f1)
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    # Strict mathematical self-consistency assertions (#1-#6)
    if f_p + f_r > 0:
        assert abs(f_f1 - 2.0 * f_p * f_r / (f_p + f_r)) < 1e-12
    assert abs(m_f1 - float(f1_score(labels, pred, average="macro", zero_division=0))) < 1e-12
    if fpr <= 0.01:
        assert r_fpr1 >= f_r - 1e-12, f"FPR={fpr:.5f}<=0.01 but R@1%={r_fpr1:.5f} < R={f_r:.5f}"

    return {
        "auprc": ap,
        "auroc": auc,
        "macro_f1": m_f1,
        "fraud_precision": f_p,
        "fraud_recall": f_r,
        "legit_f1": l_f1,
        "fraud_f1": f_f1,
        "recall_at_fpr_1pct": r_fpr1,
        "precision_at_top_1pct": p_top1,
        "recall_at_top_5pct": r_top5,
        "threshold": float(threshold),
        "test_fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    preload_libomp()
    import lightgbm as lgb
    import xgboost as xgb

    seed = 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading IEEE-CIS processed arrays...")
    x_all = np.load(PROC_DIR / "transaction_features.npy", mmap_mode="r")
    y_all = np.load(PROC_DIR / "labels.npy").astype(np.int64)
    s_tr = np.load(PROC_DIR / "split_train.npy")
    s_va = np.load(PROC_DIR / "split_validation.npy")
    s_te = np.load(PROC_DIR / "split_test.npy")

    x_tr = np.asarray(x_all[s_tr], dtype=np.float32)
    y_tr = y_all[s_tr]
    x_va = np.asarray(x_all[s_va], dtype=np.float32)
    y_va = y_all[s_va]
    x_te = np.asarray(x_all[s_te], dtype=np.float32)
    y_te = y_all[s_te]

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    w_plus = float(n_neg / max(1, n_pos))
    print(f"Train={len(y_tr)} (pos={n_pos}) | Val={len(y_va)} (pos={int(y_va.sum())}) | Test={len(y_te)} (pos={int(y_te.sum())}) | w+={w_plus:.3f}")

    # Clipped copy for linear model (matching DEHGAT's ±10σ winsorisation)
    x_tr_clip = np.clip(x_tr, -10.0, 10.0)
    x_va_clip = np.clip(x_va, -10.0, 10.0)
    x_te_clip = np.clip(x_te, -10.0, 10.0)

    summary = []

    def record(name: str, slug: str, val_probs: np.ndarray, test_probs: np.ndarray, elapsed: float, extra: dict[str, Any]) -> None:
        val_ap = float(average_precision_score(y_va, val_probs))
        thr = choose_val_f1_threshold(y_va, val_probs)
        metrics = evaluate_and_verify(y_te, test_probs, thr)
        np.savez_compressed(
            OUT_DIR / f"{slug}_seed{seed}.npz",
            val_id=s_va,
            val_label=y_va,
            val_prob=val_probs.astype(np.float64),
            test_id=s_te,
            test_label=y_te,
            test_prob=test_probs.astype(np.float64),
        )
        rec = {
            "model": name,
            "slug": slug,
            "seed": seed,
            "label_rate": 1.0,
            "val_auprc": val_ap,
            "elapsed_sec": elapsed,
            **extra,
            "metrics": metrics,
        }
        summary.append(rec)
        print(
            f"  [{name:<10}] valAP={val_ap:.4f} | testAP={metrics['auprc']:.4f} | AUC={metrics['auroc']:.4f} | "
            f"mF1={metrics['macro_f1']:.4f} | F1={metrics['fraud_f1']:.4f} | R@1%={metrics['recall_at_fpr_1pct']:.4f} | "
            f"FPR={metrics['test_fpr']*100:.2f}% | {elapsed:.1f}s"
        )

    # 1. Logistic Regression (with ±10σ clip matching DEHGAT input scale)
    t0 = time.perf_counter()
    lr = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", class_weight="balanced", random_state=seed)
    lr.fit(x_tr_clip, y_tr)
    record(
        "LR",
        "lr",
        lr.predict_proba(x_va_clip)[:, 1],
        lr.predict_proba(x_te_clip)[:, 1],
        time.perf_counter() - t0,
        {"params": int(lr.coef_.size + lr.intercept_.size)},
    )

    # 2. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(x_tr, y_tr)
    rf_nodes = int(sum(est.tree_.node_count for est in rf.estimators_))
    record(
        "RF",
        "rf",
        rf.predict_proba(x_va)[:, 1],
        rf.predict_proba(x_te)[:, 1],
        time.perf_counter() - t0,
        {"tree_nodes": rf_nodes, "n_estimators": 200},
    )

    # 3. LightGBM (standard binary log-loss with validation-AP early stopping;
    # avoids LightGBM's boost_from_average + large scale_pos_weight iteration-1 divergence)
    t0 = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    lgbm.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgb_dump = lgbm.booster_.dump_model()
    def _count_lgb_nodes(node: dict) -> int:
        if "left_child" in node:
            return 1 + _count_lgb_nodes(node["left_child"]) + _count_lgb_nodes(node["right_child"])
        return 1
    lgb_nodes = int(sum(_count_lgb_nodes(t["tree_structure"]) for t in lgb_dump["tree_info"]))
    record(
        "LightGBM",
        "lightgbm",
        lgbm.predict_proba(x_va)[:, 1],
        lgbm.predict_proba(x_te)[:, 1],
        time.perf_counter() - t0,
        {"best_iteration": int(lgbm.best_iteration_), "tree_nodes": lgb_nodes},
    )

    # 4. XGBoost (hist, early stopping strictly on validation aucpr)
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=w_plus,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
    )
    xgb_clf.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    xgb_df = xgb_clf.get_booster().trees_to_dataframe()
    xgb_nodes = int(len(xgb_df))
    record(
        "XGBoost",
        "xgboost",
        xgb_clf.predict_proba(x_va)[:, 1],
        xgb_clf.predict_proba(x_te)[:, 1],
        time.perf_counter() - t0,
        {"best_iteration": int(xgb_clf.best_iteration), "tree_nodes": xgb_nodes},
    )

    out_json = OUT_DIR / f"summary_seed{seed}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json}")


if __name__ == "__main__":
    main()
