#!/usr/bin/env python3
"""Run IEEE-CIS low-label visibility sweep (1%/5%/10%/20%), 10% component ablations, and
100% Static-Graph DEHGAT control under strict chronological 60/20/20 split (seed=0).

All results are strictly verified via mathematical self-consistency assertions and saved as
compressed .npz predictions + summary_seed0.json for direct ingestion by evaluate_saved_results.py.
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
from paths import OUTPUT_DIR, REPO_ROOT as ROOT, setup_sys_path, pick_device

setup_sys_path()

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from run_ieee_graph_baselines import (
    TemporalHGT,
    TemporalTGN,
    choose_best_f1_threshold,
    compute_verified_metrics,
    predict_baseline,
)
from vectorized_dehgat import (
    IEEECachedData,
    VectorizedDEHGAT,
    fast_predict_dehgat,
    fetch_batch_tensors,
    load_ieee_cached_data,
    make_nested_stratified_mask,
)

OUT_DIR = OUTPUT_DIR / "ieee_lowlabel_ablations"


# --------------------------- Exact v4.2 Loss Functions ---------------------------

def supervised_loss(logits: torch.Tensor, labels: torch.Tensor, w_plus: float) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_tensor(0.0)
    return (w_plus * labels * F.softplus(-logits) + (1.0 - labels) * F.softplus(logits)).mean()


def node_consistency(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    shift: float,
    tau: float = 0.95,
    n_min: float = 8.0,
    lambda_pos: float = 1.0,
    lambda_neg: float = 0.25,
) -> tuple[torch.Tensor, dict[str, int]]:
    n = student_logits.numel()
    if n == 0:
        return student_logits.new_tensor(0.0), {"n": 0, "accept_pos": 0, "accept_neg": 0}
    with torch.no_grad():
        q_teacher = torch.sigmoid(teacher_logits - shift)
        hard = (q_teacher >= 0.5).to(student_logits.dtype)
        pos_mask = (q_teacher >= tau).to(student_logits.dtype)
        neg_mask = (q_teacher <= 1.0 - tau).to(student_logits.dtype)
        accept_pos = int(pos_mask.sum().item())
        accept_neg = int(neg_mask.sum().item())
    per_sample = F.binary_cross_entropy_with_logits(student_logits - shift, hard, reduction="none")
    loss_pos = (per_sample * pos_mask).sum() / max(float(accept_pos), float(n_min))
    loss_neg = (per_sample * neg_mask).sum() / max(float(accept_neg), float(n_min))
    return lambda_pos * loss_pos + lambda_neg * loss_neg, {
        "n": n,
        "accept_pos": accept_pos,
        "accept_neg": accept_neg,
    }


def direction_alignment(student_unit: torch.Tensor, teacher_unit: torch.Tensor) -> torch.Tensor:
    if student_unit.numel() == 0:
        return student_unit.new_tensor(0.0)
    return (1.0 - (teacher_unit.detach() * student_unit).sum(dim=-1)).mean()


def projection_regularizers(
    raw: torch.Tensor, v0: float = 1.0, eps_v: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor]:
    n, d_s = raw.shape
    if n < 2:
        zero = raw.new_tensor(0.0)
        return zero, zero
    raw32 = raw.to(torch.float32)
    centered = raw32 - raw32.mean(dim=0)
    cov = centered.t() @ centered / float(n)
    diag = torch.diagonal(cov)
    var_loss = torch.clamp(v0 - torch.sqrt(diag + eps_v), min=0.0).mean()
    off = cov - torch.diag_embed(diag)
    cov_loss = (off ** 2).sum() / float(d_s)
    return var_loss, cov_loss


@torch.no_grad()
def update_ema(teacher: torch.nn.Module, student: torch.nn.Module, decay: float = 0.999) -> None:
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)


@torch.no_grad()
def pseudo_label_audit(
    teacher_model: VectorizedDEHGAT,
    data: IEEECachedData,
    indices: np.ndarray,
    w_plus: float,
    device: torch.device,
    tau: float = 0.95,
) -> dict:
    """Post-hoc pseudo-label acceptance & true precision audit on hidden U_eta or validation."""
    probs = fast_predict_dehgat(teacher_model, data, indices, w_plus=w_plus, device=device)
    y = data.labels[indices]
    pos = probs >= tau
    neg = probs <= (1.0 - tau)
    return {
        "n": int(len(y)),
        "positives_total": int((y == 1).sum()),
        "accept_pos": int(pos.sum()),
        "accept_neg": int(neg.sum()),
        "coverage_pos": float(pos.mean()),
        "coverage_neg": float(neg.mean()),
        "precision_pos": float(y[pos].mean()) if pos.any() else None,
        "precision_neg": float(1.0 - y[neg].mean()) if neg.any() else None,
        "recall_pos": float((y[pos] == 1).sum() / max(1, int((y == 1).sum()))),
    }


# --------------------------- DEHGAT Trainer (SSL & Ablations) ---------------------------

def train_dehgat_variant(
    run_key: str,
    display_name: str,
    data: IEEECachedData,
    label_rate: float,
    device: torch.device,
    seed: int = 0,
    share_relations: bool = False,
    ablate_edge_attr: bool = False,
    ablate_time: bool = False,
    ablate_proxy_summary: bool = False,
    lambda_node: float = 1.0,
    lambda_sub: float = 1.0,
    lambda_var: float = 1.0,
    lambda_cov: float = 1.0,
    epochs: int = 18,
    steps_per_epoch: int = 200,
    warmup_epochs: int = 4,
    ramp_epochs: int = 4,
    patience: int = 5,
    ema_decay: float = 0.999,
) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / f"{run_key}.npz"
    meta_path = OUT_DIR / f"{run_key}.json"
    if npz_path.exists() and meta_path.exists():
        print(f"  [skip-cached] {run_key}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    labeled_mask = make_nested_stratified_mask(data.split_train, data.labels, label_rate, seed=seed)
    visible = data.split_train[labeled_mask[data.split_train]]
    hidden = data.split_train[~labeled_mask[data.split_train]]

    y_vis = data.labels[visible]
    y_val = data.labels[data.split_val]
    y_test = data.labels[data.split_test]
    w_plus = float((y_vis == 0).sum() / max(1, (y_vis == 1).sum()))
    shift = math.log(w_plus)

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
        ablate_edge_attr=ablate_edge_attr,
        ablate_time=ablate_time,
        ablate_proxy_summary=ablate_proxy_summary,
        replicate_v42_reverse_mask=False,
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

    aux_any = (lambda_node > 0 or lambda_sub > 0 or lambda_var > 0 or lambda_cov > 0) and (len(hidden) > 0)
    full_sup = len(hidden) == 0

    n_lab = 64
    n_unlab = min(192, max(1, len(hidden))) if not full_sup else 0
    sup_batch = 256
    warmup_steps = warmup_epochs * steps_per_epoch
    ramp_steps = max(1, ramp_epochs * steps_per_epoch)

    global_step = 0
    synced = False
    best_val_ap = -1.0
    best_epoch = 0
    best_teacher_sd = None
    best_student_sd = None
    wait = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        teacher.eval()
        ep_t0 = time.perf_counter()
        if full_sup:
            epoch_pool = rng.permutation(visible)[: steps_per_epoch * sup_batch]
            step_iter = [epoch_pool[s : s + sup_batch] for s in range(0, len(epoch_pool), sup_batch)]
        else:
            need = steps_per_epoch * n_unlab
            hidden_pool = rng.choice(hidden, size=need, replace=need > len(hidden))
            step_iter = [hidden_pool[s : s + n_unlab] for s in range(0, need, n_unlab)]

        tot_sup = tot_node = tot_sub = tot_var = tot_cov = 0.0
        n_steps = 0

        for chunk in step_iter:
            global_step += 1
            if (not synced) and global_step == warmup_steps + 1:
                teacher.load_state_dict(copy.deepcopy(model.state_dict()))
                synced = True

            omega = 0.0
            if global_step > warmup_steps:
                omega = min(1.0, (global_step - warmup_steps) / ramp_steps)

            if full_sup:
                labeled_batch = chunk
                use_unlab = False
            else:
                labeled_batch = rng.choice(visible, size=min(n_lab, len(visible)), replace=True)
                use_unlab = (omega > 0.0) and aux_any

            if use_unlab:
                targets = np.concatenate([labeled_batch, chunk])
            else:
                targets = labeled_batch
            n_l = len(labeled_batch)

            # Strong view for student (edge_drop=0.15, feature_mask=0.20)
            s_batch = fetch_batch_tensors(data, targets, device=device, edge_drop=0.15, feature_mask=0.20)
            s_out = model.forward_tensors(
                s_batch["x_c"], s_batch["x_p"], s_batch["x_h"],
                s_batch["z_c"], s_batch["z_h"], s_batch["dt_h"],
                s_batch["proxy_present"], s_batch["hist_valid"],
                pre_encoded=False,
            )
            sup = supervised_loss(s_out["logits"][:n_l], s_batch["labels"][:n_l], w_plus)

            l_node = sup.new_tensor(0.0)
            l_sub = sup.new_tensor(0.0)
            l_var = sup.new_tensor(0.0)
            l_cov = sup.new_tensor(0.0)

            if use_unlab:
                # Weak view for EMA teacher (edge_drop=0.05, feature_mask=0.05)
                w_batch = fetch_batch_tensors(data, chunk, device=device, edge_drop=0.05, feature_mask=0.05)
                with torch.no_grad():
                    t_out = teacher.forward_tensors(
                        w_batch["x_c"], w_batch["x_p"], w_batch["x_h"],
                        w_batch["z_c"], w_batch["z_h"], w_batch["dt_h"],
                        w_batch["proxy_present"], w_batch["hist_valid"],
                        pre_encoded=False,
                    )
                if lambda_node > 0.0:
                    l_node, _ = node_consistency(
                        s_out["logits"][n_l:], t_out["logits"], shift=shift,
                        tau=0.95, n_min=8.0, lambda_pos=1.0, lambda_neg=0.25,
                    )
                if lambda_sub > 0.0:
                    l_sub = direction_alignment(s_out["unit_projection"][n_l:], t_out["unit_projection"])
                if lambda_var > 0.0 or lambda_cov > 0.0:
                    l_var, l_cov = projection_regularizers(s_out["raw_projection"][n_l:], v0=1.0, eps_v=1e-4)

            loss = sup + omega * (
                lambda_node * l_node + lambda_sub * l_sub + lambda_var * l_var + lambda_cov * l_cov
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            update_ema(teacher, model, decay=ema_decay)

            tot_sup += float(sup.detach())
            tot_node += float(l_node.detach())
            tot_sub += float(l_sub.detach())
            tot_var += float(l_var.detach())
            tot_cov += float(l_cov.detach())
            n_steps += 1

        val_probs = fast_predict_dehgat(teacher, data, data.split_val, w_plus=w_plus, device=device)
        val_ap = float(average_precision_score(y_val, val_probs))
        val_auc = float(roc_auc_score(y_val, val_probs))

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_teacher_sd = copy.deepcopy(teacher.state_dict())
            best_student_sd = copy.deepcopy(model.state_dict())
            wait = 0
        elif epoch > warmup_epochs + ramp_epochs:
            wait += 1

        if epoch in (1, 5, 10, 15, 20, epochs) or wait == 0 or wait >= patience:
            print(
                f"  [{run_key}] ep={epoch:02d}/{epochs} sup={tot_sup/n_steps:.3f} "
                f"node={tot_node/n_steps:.3f} sub={tot_sub/n_steps:.3f} "
                f"val_AP={val_ap:.4f} val_AUC={val_auc:.4f} best={best_val_ap:.4f}@{best_epoch} "
                f"({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
        if epoch > warmup_epochs + ramp_epochs and wait >= patience:
            break
        if device.type == "mps":
            torch.mps.empty_cache()

    train_secs = time.perf_counter() - t_start
    assert best_teacher_sd is not None and best_student_sd is not None
    teacher.load_state_dict(best_teacher_sd)
    model.load_state_dict(best_student_sd)
    teacher.eval()
    model.eval()

    val_probs = fast_predict_dehgat(teacher, data, data.split_val, w_plus=w_plus, device=device)
    thr = choose_best_f1_threshold(y_val, val_probs)
    val_metrics = compute_verified_metrics(y_val, val_probs, thr)

    test_probs = fast_predict_dehgat(teacher, data, data.split_test, w_plus=w_plus, device=device)
    test_metrics = compute_verified_metrics(y_test, test_probs, thr)

    # Also evaluate student branch at the same checkpoint (Table 7b EMA isolation)
    stu_val_probs = fast_predict_dehgat(model, data, data.split_val, w_plus=w_plus, device=device)
    stu_thr = choose_best_f1_threshold(y_val, stu_val_probs)
    stu_test_probs = fast_predict_dehgat(model, data, data.split_test, w_plus=w_plus, device=device)
    stu_metrics = compute_verified_metrics(y_test, stu_test_probs, stu_thr)
    stu_same_thr_metrics = compute_verified_metrics(y_test, stu_test_probs, thr)

    pl_val = pseudo_label_audit(teacher, data, data.split_val, w_plus=w_plus, device=device)
    pl_hidden = (
        pseudo_label_audit(teacher, data, hidden, w_plus=w_plus, device=device)
        if len(hidden) > 0
        else None
    )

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
        "name": display_name,
        "seed": seed,
        "label_rate": float(label_rate),
        "visible_train_n": int(len(visible)),
        "visible_train_fraud": int((y_vis == 1).sum()),
        "hidden_train_n": int(len(hidden)),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_auprc": float(best_val_ap),
        "train_seconds": round(train_secs, 2),
        "w_plus": float(w_plus),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "student_test_metrics_own_thr": stu_metrics,
        "student_test_metrics_teacher_thr": stu_same_thr_metrics,
        "pseudo_label_val": pl_val,
        "pseudo_label_hidden_U": pl_hidden,
    }
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"==> [{run_key}] TEST AP={test_metrics['auprc']:.4f} AUC={test_metrics['auroc']:.4f} "
        f"mF1={test_metrics['macro_f1']:.4f} F1={test_metrics['fraud_f1']:.4f} "
        f"R@1%={test_metrics['recall_at_fpr_1pct']:.4f} (stu_AP={stu_metrics['auprc']:.4f}) "
        f"time={train_secs:.1f}s PASS",
        flush=True,
    )
    del model, teacher, optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# --------------------------- Low-Label Tabular & Graph Baselines ---------------------------

def run_lowlabel_tabular(data: IEEECachedData, label_rate: float, seed: int = 0) -> list[dict]:
    import lightgbm as lgb
    import xgboost as xgb

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pct = int(round(label_rate * 100))
    labeled_mask = make_nested_stratified_mask(data.split_train, data.labels, label_rate, seed=seed)
    visible = data.split_train[labeled_mask[data.split_train]]
    x_tr = data.x_tx[visible]
    y_tr = data.labels[visible]
    x_va = data.x_tx[data.split_val]
    y_va = data.labels[data.split_val]
    x_te = data.x_tx[data.split_test]
    y_te = data.labels[data.split_test]
    w_plus = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    out = []
    for name, tag in [("LightGBM", f"lgbm_p{pct}"), ("XGBoost", f"xgb_p{pct}")]:
        npz_path = OUT_DIR / f"{tag}.npz"
        meta_path = OUT_DIR / f"{tag}.json"
        if npz_path.exists() and meta_path.exists():
            print(f"  [skip-cached] {tag}", flush=True)
            out.append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue
        t0 = time.perf_counter()
        if name == "LightGBM":
            min_child = max(10, min(50, len(visible) // 200))
            mdl = lgb.LGBMClassifier(
                n_estimators=2000,
                learning_rate=0.05,
                num_leaves=63 if len(visible) >= 15000 else 31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=min_child,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            mdl.fit(
                x_tr, y_tr,
                eval_set=[(x_va, y_va)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            val_probs = mdl.predict_proba(x_va)[:, 1]
            test_probs = mdl.predict_proba(x_te)[:, 1]
        else:
            mdl = xgb.XGBClassifier(
                n_estimators=2000,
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
            mdl.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
            val_probs = mdl.predict_proba(x_va)[:, 1]
            test_probs = mdl.predict_proba(x_te)[:, 1]

        elapsed = time.perf_counter() - t0
        thr = choose_best_f1_threshold(y_va, val_probs)
        val_m = compute_verified_metrics(y_va, val_probs, thr)
        test_m = compute_verified_metrics(y_te, test_probs, thr)
        np.savez_compressed(
            npz_path,
            val_probs=val_probs.astype(np.float32),
            test_probs=test_probs.astype(np.float32),
            val_labels=y_va.astype(np.int64),
            test_labels=y_te.astype(np.int64),
            threshold=np.array([thr], dtype=np.float64),
        )
        rec = {
            "key": tag,
            "name": f"{name} ({pct}%)",
            "model": name,
            "seed": seed,
            "label_rate": float(label_rate),
            "visible_train_n": int(len(visible)),
            "visible_train_fraud": int((y_tr == 1).sum()),
            "train_seconds": round(elapsed, 2),
            "val_metrics": val_m,
            "test_metrics": test_m,
        }
        meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"==> [{tag}] TEST AP={test_m['auprc']:.4f} AUC={test_m['auroc']:.4f} "
            f"F1={test_m['fraud_f1']:.4f} R@1%={test_m['recall_at_fpr_1pct']:.4f} ({elapsed:.1f}s) PASS",
            flush=True,
        )
        out.append(rec)
    return out


def run_lowlabel_graph_baseline(
    model_name: str,
    tag_prefix: str,
    model_factory,
    data: IEEECachedData,
    label_rate: float,
    device: torch.device,
    seed: int = 0,
    ema_decay: float | None = None,
) -> dict:
    """Train an HGT / TGN baseline on the visible labels.

    With ``ema_decay`` set, an exponential moving average of the parameters (decay
    min(ema_decay, (1 + n) / (10 + n)) after n optimizer steps) is used for early stopping and
    inference, the same weight averaging that DEHGAT's teacher receives.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pct = int(round(label_rate * 100))
    run_key = f"{tag_prefix}_p{pct}"
    npz_path = OUT_DIR / f"{run_key}.npz"
    meta_path = OUT_DIR / f"{run_key}.json"
    if npz_path.exists() and meta_path.exists():
        print(f"  [skip-cached] {run_key}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    labeled_mask = make_nested_stratified_mask(data.split_train, data.labels, label_rate, seed=seed)
    visible = data.split_train[labeled_mask[data.split_train]]
    y_vis = data.labels[visible]
    y_va = data.labels[data.split_val]
    y_te = data.labels[data.split_test]
    w_plus = float((y_vis == 0).sum() / max(1, (y_vis == 1).sum()))

    model = model_factory().to(device)
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-3,
    )
    ema = None
    if ema_decay:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
    n_updates = 0

    batch_size = min(128, max(32, len(visible) // 16))
    steps_per_epoch = min(200, max(40, int(math.ceil(len(visible) / batch_size))))
    epochs = 22
    patience = 6
    best_val_ap = -1.0
    best_epoch = 0
    best_sd = None
    wait = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            chunk = rng.choice(visible, size=batch_size, replace=len(visible) < batch_size)
            b = fetch_batch_tensors(data, chunk, device=device)
            logits = model.forward_tensors(
                b["x_c"], b["x_p"], b["x_h"], b["z_c"], b["z_h"], b["dt_h"],
                b["proxy_present"], b["hist_valid"], pre_encoded=False,
            )
            y_b = b["labels"]
            loss = (w_plus * y_b * F.softplus(-logits) + (1.0 - y_b) * F.softplus(logits)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if ema is not None:
                n_updates += 1
                d = min(float(ema_decay), (1.0 + n_updates) / (10.0 + n_updates))
                with torch.no_grad():
                    for ep_, mp_ in zip(ema.parameters(), model.parameters()):
                        ep_.mul_(d).add_(mp_.detach(), alpha=1.0 - d)
                    for eb_, mb_ in zip(ema.buffers(), model.buffers()):
                        eb_.copy_(mb_)

        eval_model = ema if ema is not None else model
        val_probs = predict_baseline(eval_model, data, data.split_val, w_plus=w_plus, device=device)
        val_ap = float(average_precision_score(y_va, val_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_sd = copy.deepcopy(eval_model.state_dict())
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    elapsed = time.perf_counter() - t0
    assert best_sd is not None
    model.load_state_dict(best_sd)
    val_probs = predict_baseline(model, data, data.split_val, w_plus=w_plus, device=device)
    thr = choose_best_f1_threshold(y_va, val_probs)
    val_m = compute_verified_metrics(y_va, val_probs, thr)
    test_probs = predict_baseline(model, data, data.split_test, w_plus=w_plus, device=device)
    test_m = compute_verified_metrics(y_te, test_probs, thr)

    np.savez_compressed(
        npz_path,
        val_probs=val_probs.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        val_labels=y_va.astype(np.int64),
        test_labels=y_te.astype(np.int64),
        threshold=np.array([thr], dtype=np.float64),
    )
    rec = {
        "key": run_key,
        "name": f"{model_name} ({pct}%)",
        "model": model_name,
        "seed": seed,
        "label_rate": float(label_rate),
        "ema_decay": ema_decay,
        "visible_train_n": int(len(visible)),
        "visible_train_fraud": int((y_vis == 1).sum()),
        "best_epoch": best_epoch,
        "train_seconds": round(elapsed, 2),
        "val_metrics": val_m,
        "test_metrics": test_m,
    }
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"==> [{run_key}] TEST AP={test_m['auprc']:.4f} AUC={test_m['auroc']:.4f} "
        f"F1={test_m['fraud_f1']:.4f} R@1%={test_m['recall_at_fpr_1pct']:.4f} ({elapsed:.1f}s) PASS",
        flush=True,
    )
    return rec


ALL_PARTS = ("tabular", "graph", "dehgat", "ablations", "static")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=list(ALL_PARTS),
        choices=ALL_PARTS,
        help="tabular = LightGBM/XGBoost, graph = HGT/TGN, dehgat = DEHGAT full & supervised-only "
        "(all four at 1/5/10/20%%); ablations = 10%% component ablations; static = 100%% static-graph control",
    )
    parser.add_argument("--rates", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    parts = set(args.parts)

    device = pick_device(args.device)
    print(f"Running IEEE-CIS low-label sweep + 10% ablations on device={device}, parts={sorted(parts)}", flush=True)

    dyn_data = load_ieee_cached_data(feature_clip=10.0, static_graph=False, in_memory=True)
    stat_data = None

    def get_stat_data() -> IEEECachedData:
        nonlocal stat_data
        if stat_data is None:
            stat_data = load_ieee_cached_data(
                feature_clip=10.0, static_graph=True, in_memory=True, shared_x_tx=dyn_data.x_tx
            )
        return stat_data

    summary_path = OUT_DIR / "summary_seed0.json"
    summary = {"device": str(device), "seed": 0, "low_label_sweep": {}, "ablations_10pct": [], "static_100pct": None}
    if summary_path.exists() and parts != set(ALL_PARTS):
        # partial run: keep the results of the parts that are not re-run
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["device"] = str(device)

    def save_summary() -> None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -------- Part A: Low-Label Visibility Sweep (1%, 5%, 10%, 20%) --------
    for rate in args.rates if parts & {"tabular", "graph", "dehgat"} else ():
        pct = int(round(rate * 100))
        print(f"\n================ LABEL RATE {pct}% ================", flush=True)
        bucket = summary["low_label_sweep"].get(f"{pct}pct", {})

        # Tabular baselines (LightGBM, XGBoost)
        if "tabular" in parts:
            for rec in run_lowlabel_tabular(dyn_data, rate, seed=0):
                bucket[rec["model"]] = rec

        # Graph baselines (HGT, TGN)
        if "graph" in parts:
            bucket["HGT"] = run_lowlabel_graph_baseline(
                "HGT", "hgt", lambda: TemporalHGT(dyn_data.feature_dim, 5, 5, 64, num_heads=4),
                dyn_data, rate, device=device, seed=0,
            )
            bucket["TGN"] = run_lowlabel_graph_baseline(
                "TGN", "tgn", lambda: TemporalTGN(dyn_data.feature_dim, 5, 5, 64, num_heads=4, time_dim=16),
                dyn_data, rate, device=device, seed=0,
            )

        if "dehgat" not in parts:
            summary["low_label_sweep"][f"{pct}pct"] = bucket
            save_summary()
            continue

        # At 1% (3,543 visible, 120 frauds), use 60 steps/ep (~1 pass over visible) & 2-ep warmup
        # so warmup does not repeat the 120 frauds 14x before SSL turns on.
        sched = (
            dict(epochs=16, steps_per_epoch=60, warmup_epochs=2, ramp_epochs=2, patience=5)
            if pct == 1
            else dict(epochs=18, steps_per_epoch=200, warmup_epochs=4, ramp_epochs=4, patience=5)
        )

        # DEHGAT (Supervised Only, same EMA)
        bucket["DEHGAT_sup_only"] = train_dehgat_variant(
            run_key=f"dehgat_sup_p{pct}",
            display_name=f"DEHGAT Supervised Only ({pct}%, same EMA)",
            data=dyn_data,
            label_rate=rate,
            device=device,
            seed=0,
            lambda_node=0.0, lambda_sub=0.0, lambda_var=0.0, lambda_cov=0.0,
            **sched,
        )

        # DEHGAT (Full SSL, EMA)
        bucket["DEHGAT_full"] = train_dehgat_variant(
            run_key=f"dehgat_full_p{pct}",
            display_name=f"DEHGAT Full SSL ({pct}%)",
            data=dyn_data,
            label_rate=rate,
            device=device,
            seed=0,
            lambda_node=1.0, lambda_sub=1.0, lambda_var=1.0, lambda_cov=1.0,
            **sched,
        )

        summary["low_label_sweep"][f"{pct}pct"] = bucket
        save_summary()

    if "ablations" not in parts and "static" not in parts:
        print("\nSelected low-label parts completed.", flush=True)
        return

    # -------- Part B: 10% Label-Visibility Component Ablations (Table 7) --------
    if "ablations" in parts:
        summary["ablations_10pct"] = []
        print("\n================ 10% COMPONENT ABLATIONS ================", flush=True)
    ablation_specs = [
        ("abl10_full", "Full DEHGAT", "dehgat_full_p10", False, None),
        ("abl10_wo_rel", "w/o Relation Types", None, False, dict(share_relations=True)),
        ("abl10_wo_edge", "w/o Edge Attributes z_jf", None, False, dict(ablate_edge_attr=True)),
        ("abl10_wo_time", "w/o Temporal Encoding ψ(Δt)", None, False, dict(ablate_time=True)),
        ("abl10_wo_summary", "w/o Full-Window Summary", None, False, dict(ablate_proxy_summary=True)),
        ("abl10_static", "Static Graph", None, True, dict(ablate_time=True)),
        ("abl10_wo_node", "w/o L_node", None, False, dict(lambda_node=0.0)),
        ("abl10_wo_sub", "w/o L_sub", None, False, dict(lambda_sub=0.0)),
        ("abl10_wo_varcov", "w/o L_var & L_cov", None, False, dict(lambda_var=0.0, lambda_cov=0.0)),
        ("abl10_sup_only", "Supervised Only (same EMA)", "dehgat_sup_p10", False, None),
    ]
    for abl_key, abl_name, reuse_key, use_static, kwargs in (ablation_specs if "ablations" in parts else []):
        if reuse_key is not None:
            rec = copy.deepcopy(json.loads((OUT_DIR / f"{reuse_key}.json").read_text(encoding="utf-8")))
            rec["ablation_key"] = abl_key
            rec["ablation_name"] = abl_name
        else:
            rec = train_dehgat_variant(
                run_key=abl_key,
                display_name=abl_name,
                data=get_stat_data() if use_static else dyn_data,
                label_rate=0.10,
                device=device,
                seed=0,
                **kwargs,
            )
            rec["ablation_key"] = abl_key
            rec["ablation_name"] = abl_name
        summary["ablations_10pct"].append(rec)
        save_summary()

    # -------- Part C: 100% Static Graph DEHGAT Control (for Table 11(a) 4 Rolling Windows) --------
    if "static" in parts:
        print("\n================ 100% STATIC GRAPH CONTROL ================", flush=True)
        summary["static_100pct"] = train_dehgat_variant(
            run_key="dehgat_static_p100",
            display_name="DEHGAT Static Graph (100%)",
            data=get_stat_data(),
            label_rate=1.0,
            device=device,
            seed=0,
            ablate_time=True,
            lambda_node=0.0, lambda_sub=0.0, lambda_var=0.0, lambda_cov=0.0,
        )
        save_summary()
    print(f"\nSelected parts {sorted(parts)} completed & verified!", flush=True)


if __name__ == "__main__":
    main()
