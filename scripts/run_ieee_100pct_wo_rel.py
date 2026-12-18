#!/usr/bin/env python3
"""Supplemental Benchmark C: IEEE-CIS 100% label visibility `w/o Relation Types` ablation (seed=0).

Trains `VectorizedDEHGAT(..., share_relations=True)` under the EXACT 100% schedule of
`v42_ieee_b12c10.yaml` (epochs=12, steps_per_epoch=300, warmup_epochs=5, ramp_epochs=5,
sup_batch=256, ema_decay=0.999, b=12, +-10sigma clip, seed=0), and evaluates:
1. Standalone `DEHGAT-Graph (w/o Relation Types, 100%)` vs official `DEHGAT-Graph (Full, 100%)`
   (`0.4056`, 258,209 params) with 2,000-draw stratified paired Bootstrap (seed=2026).
2. Fused `LightGBM + DEHGAT-Graph (w/o Relation Types, 100%)` under BOTH fixed `alpha*=0.14`
   (matching Table 6 DEHGAT (Ours)) AND validation-retuned `alpha*`, compared with
   `DEHGAT (Ours)` (`0.5009`) and pure `LightGBM` (`0.4974`) via 2,000-draw paired Bootstrap.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IEEE_CKPT_DIR, OUTPUT_DIR as VER_DIR, REPO_ROOT as ROOT, ieee_score_file, setup_sys_path, pick_device

setup_sys_path()

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_gbdt_dehgat_fusion import (
    full_bootstrap_single_and_paired,
    safe_logit,
    sigmoid,
)
from evaluate_saved_results import precision_at_top_frac, recall_at_top_frac
from run_ieee_graph_baselines import choose_best_f1_threshold, compute_verified_metrics
from run_ieee_lowlabel_and_ablations import supervised_loss, update_ema
from vectorized_dehgat import (
    VectorizedDEHGAT,
    fast_predict_dehgat,
    fetch_batch_tensors,
    load_ieee_cached_data,
)

LL_DIR = VER_DIR / "ieee_lowlabel_ablations"


def train_100pct_variant(
    run_key: str,
    share_relations: bool,
    data,
    device: torch.device,
    seed: int = 0,
    epochs: int = 12,
    steps_per_epoch: int = 300,
    warmup_epochs: int = 5,
    ema_decay: float = 0.999,
) -> dict:
    LL_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = LL_DIR / f"{run_key}.npz"
    meta_path = LL_DIR / f"{run_key}.json"

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    visible = data.split_train
    y_vis = data.labels[visible]
    y_val = data.labels[data.split_val]
    y_test = data.labels[data.split_test]
    w_plus = float((y_vis == 0).sum() / max(1, (y_vis == 1).sum()))

    model = VectorizedDEHGAT(
        tx_dim=data.feature_dim,
        proxy_dim=5,
        num_fields=data.num_fields,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        edge_attr_dim=3,
        time_frequencies=16,
        relation_dim=32,
        subgraph_dim=32,
        subgraph_hidden=128,
        window=1.0,
        share_relations=share_relations,
        replicate_v42_reverse_mask=True,
    ).to(device)
    teacher = copy.deepcopy(model).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())

    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-3,
    )

    sup_batch = 256
    warmup_steps = warmup_epochs * steps_per_epoch
    global_step = 0
    synced = False
    best_val_ap = -1.0
    best_epoch = 0
    best_teacher_sd = None
    best_student_sd = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        teacher.eval()
        ep_t0 = time.perf_counter()
        epoch_pool = rng.permutation(visible)[: steps_per_epoch * sup_batch]
        tot_sup = 0.0
        n_steps = 0
        for s in range(0, len(epoch_pool), sup_batch):
            chunk = epoch_pool[s : s + sup_batch]
            global_step += 1
            if (not synced) and global_step == warmup_steps + 1:
                teacher.load_state_dict(copy.deepcopy(model.state_dict()))
                synced = True

            s_batch = fetch_batch_tensors(data, chunk, device=device, edge_drop=0.15, feature_mask=0.20)
            s_out = model.forward_tensors(
                s_batch["x_c"], s_batch["x_p"], s_batch["x_h"],
                s_batch["z_c"], s_batch["z_h"], s_batch["dt_h"],
                s_batch["proxy_present"], s_batch["hist_valid"],
                pre_encoded=False,
            )
            loss = supervised_loss(s_out["logits"], s_batch["labels"], w_plus)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            update_ema(teacher, model, decay=ema_decay)
            tot_sup += float(loss.detach())
            n_steps += 1

        val_probs = fast_predict_dehgat(teacher, data, data.split_val, w_plus=w_plus, device=device)
        val_ap = float(average_precision_score(y_val, val_probs))
        val_auc = float(roc_auc_score(y_val, val_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_teacher_sd = copy.deepcopy(teacher.state_dict())
            best_student_sd = copy.deepcopy(model.state_dict())
        print(
            f"  [{run_key}] ep={epoch:02d}/{epochs} sup={tot_sup/n_steps:.4f} "
            f"val_AP={val_ap:.4f} val_AUC={val_auc:.4f} best={best_val_ap:.4f}@{best_epoch} "
            f"({time.perf_counter()-ep_t0:.1f}s)",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()

    train_secs = time.perf_counter() - t0
    assert best_teacher_sd is not None and best_student_sd is not None
    teacher.load_state_dict(best_teacher_sd)
    model.load_state_dict(best_student_sd)
    teacher.eval()
    model.eval()

    val_probs = fast_predict_dehgat(teacher, data, data.split_val, w_plus=w_plus, device=device)
    thr = choose_best_f1_threshold(y_val, val_probs)
    val_m = compute_verified_metrics(y_val, val_probs, thr)

    test_probs = fast_predict_dehgat(teacher, data, data.split_test, w_plus=w_plus, device=device)
    test_m = compute_verified_metrics(y_test, test_probs, thr)
    test_m["precision_at_top_1pct"] = precision_at_top_frac(y_test, test_probs, 0.01)
    test_m["recall_at_top_5pct"] = recall_at_top_frac(y_test, test_probs, 0.05)

    stu_val_probs = fast_predict_dehgat(model, data, data.split_val, w_plus=w_plus, device=device)
    stu_thr = choose_best_f1_threshold(y_val, stu_val_probs)
    stu_test_probs = fast_predict_dehgat(model, data, data.split_test, w_plus=w_plus, device=device)
    stu_m = compute_verified_metrics(y_test, stu_test_probs, stu_thr)

    np.savez_compressed(
        npz_path,
        val_probs=val_probs.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        student_test_probs=stu_test_probs.astype(np.float32),
        val_labels=y_val.astype(np.int64),
        test_labels=y_test.astype(np.int64),
        threshold=np.array([thr], dtype=np.float64),
        w_plus=np.array([w_plus], dtype=np.float64),
    )

    rec = {
        "key": run_key,
        "share_relations": bool(share_relations),
        "seed": seed,
        "label_rate": 1.0,
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_auprc": float(best_val_ap),
        "train_seconds": round(train_secs, 2),
        "val_metrics": val_m,
        "test_metrics": test_m,
        "student_test_metrics": stu_m,
    }
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    del model, teacher, optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec, val_probs.astype(np.float64), test_probs.astype(np.float64)


def main() -> None:
    device = pick_device()
    print(f"Running Supplemental C: 100% w/o Relation Types on device={device}", flush=True)
    data = load_ieee_cached_data(feature_clip=10.0, static_graph=False, in_memory=True)
    y_val = data.labels[data.split_val]
    y_test = data.labels[data.split_test]
    y_tr = data.labels[data.split_train]
    w_plus_100 = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # 1. Train w/o Relation Types at 100% labels (exact 12 ep x 300 steps = 3,600 steps)
    wo_rel_rec, val_wo_rel, test_wo_rel = train_100pct_variant(
        run_key="dehgat_wo_rel_p100",
        share_relations=True,
        data=data,
        device=device,
        seed=0,
        epochs=12,
        steps_per_epoch=300,
        warmup_epochs=5,
        ema_decay=0.999,
    )

    # 2. Load official 100% Full DEHGAT-Graph and LightGBM predictions for apples-to-apples comparison
    ckpt = IEEE_CKPT_DIR / "full" / "seed_0" / "best_teacher_v42.pt"
    full_model = VectorizedDEHGAT(
        tx_dim=data.feature_dim, proxy_dim=5, num_fields=5,
        hidden_dim=64, num_layers=2, num_heads=4, edge_attr_dim=3,
        time_frequencies=16, relation_dim=32, subgraph_dim=32, subgraph_hidden=128,
        window=1.0, replicate_v42_reverse_mask=True,
    ).to(device)
    full_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    val_full_g = fast_predict_dehgat(full_model, data, data.split_val, w_plus=w_plus_100, device=device)
    test_full_g = np.load(ieee_score_file("b12c10", "test_scores")).astype(np.float64)

    lgb_100 = np.load(VER_DIR / "ieee_tabular_baselines" / "lightgbm_seed0.npz")
    val_lgb = lgb_100["val_prob"].astype(np.float64)
    test_lgb = lgb_100["test_prob"].astype(np.float64)

    # Standalone paired bootstrap: Full DEHGAT-Graph vs w/o Relation Types (positive delta => Full higher)
    boot_graph_full_vs_worel = full_bootstrap_single_and_paired(
        y_test, base_scores=test_wo_rel, fused_scores=test_full_g, n_boot=2000, seed=2026
    )

    # Fused evaluations: fixed alpha=0.14 AND val-retuned alpha*
    vt, vg_full, vg_worel = safe_logit(val_lgb), safe_logit(val_full_g), safe_logit(val_wo_rel)
    tt, tg_full, tg_worel = safe_logit(test_lgb), safe_logit(test_full_g), safe_logit(test_wo_rel)

    test_ours_full = sigmoid((1.0 - 0.14) * tt + 0.14 * tg_full)

    def eval_fused_at(alpha: float, tag: str) -> dict:
        v_s = sigmoid((1.0 - alpha) * vt + alpha * vg_worel)
        t_s = sigmoid((1.0 - alpha) * tt + alpha * tg_worel)
        thr = choose_best_f1_threshold(y_val, v_s)
        m = compute_verified_metrics(y_test, t_s, thr)
        m["precision_at_top_1pct"] = precision_at_top_frac(y_test, t_s, 0.01)
        m["recall_at_top_5pct"] = recall_at_top_frac(y_test, t_s, 0.05)
        b_vs_full = full_bootstrap_single_and_paired(y_test, base_scores=t_s, fused_scores=test_ours_full, n_boot=2000, seed=2026)
        b_vs_lgb = full_bootstrap_single_and_paired(y_test, base_scores=test_lgb, fused_scores=t_s, n_boot=2000, seed=2026)
        return {
            "tag": tag,
            "alpha": round(float(alpha), 2),
            "val_auprc": float(average_precision_score(y_val, v_s)),
            "test_metrics": m,
            "paired_full_minus_worel": b_vs_full,
            "paired_worel_minus_lgb": b_vs_lgb,
        }

    # Find val-optimal alpha for w/o Relation Types
    best_a, best_vap = 0.0, -1.0
    for a in np.linspace(0.0, 1.0, 101):
        vap = float(average_precision_score(y_val, sigmoid((1.0 - a) * vt + a * vg_worel)))
        if vap > best_vap:
            best_vap = vap
            best_a = float(a)

    fused_fixed = eval_fused_at(0.14, "fixed_alpha_0.14")
    fused_retuned = eval_fused_at(best_a, f"retuned_alpha_{best_a:.2f}")

    summary = {
        "standalone_wo_rel_100pct": wo_rel_rec,
        "standalone_paired_full_minus_worel": boot_graph_full_vs_worel,
        "fused_fixed_alpha_0.14": fused_fixed,
        "fused_retuned_alpha": fused_retuned,
    }
    out_path = VER_DIR / "ieee_100pct_wo_rel_verified.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clear summary
    gm = wo_rel_rec["test_metrics"]
    bg_ap = boot_graph_full_vs_worel["paired_auprc"]
    bg_auc = boot_graph_full_vs_worel["paired_auroc"]
    print("\n=== SUPPLEMENTAL C SUMMARY (IEEE-CIS 100% w/o Relation Types) ===", flush=True)
    print(
        f"[Standalone Graph] w/o Rel AP={gm['auprc']:.4f} AUC={gm['auroc']:.4f} F1={gm['fraud_f1']:.4f} "
        f"R@1%={gm['recall_at_fpr_1pct']:.4f} | Full(0.4056) - w/oRel: dAP={bg_ap['delta']:+.4f} "
        f"CI=[{bg_ap['ci95'][0]:+.4f},{bg_ap['ci95'][1]:+.4f}] p={bg_ap['p_boot']:.4f} | "
        f"dAUC={bg_auc['delta']:+.4f} p={bg_auc['p_boot']:.4f}",
        flush=True,
    )
    for rec in (fused_fixed, fused_retuned):
        fm = rec["test_metrics"]
        bf = rec["paired_full_minus_worel"]["paired_auprc"]
        bl = rec["paired_worel_minus_lgb"]["paired_auprc"]
        print(
            f"[Fused {rec['tag']:18s}] AP={fm['auprc']:.4f} AUC={fm['auroc']:.4f} F1={fm['fraud_f1']:.4f} "
            f"R@1%={fm['recall_at_fpr_1pct']:.4f} | Full(0.5009) - w/oRel: dAP={bf['delta']:+.4f} p={bf['p_boot']:.4f} | "
            f"w/oRel - LGB(0.4974): dAP={bl['delta']:+.4f} p={bl['p_boot']:.4f}",
            flush=True,
        )
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
