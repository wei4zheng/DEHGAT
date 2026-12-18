#!/usr/bin/env python3
"""Unified-protocol static graph baselines (GCN, GraphSAGE, GAT, R-GCN, HGT, PC-GNN)
for Amazon and YelpChi under the EXACT same split, visible-label mask, training-only
feature standardization, class weighting, validation-AP checkpoint selection, and
validation-F1 frozen threshold protocol as DEHGAT.

Saves per-model val/test prediction archives (.npz) and verified JSON metrics under:
  <DEHGAT_OUTPUT_DIR>/static_graph_baselines/
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import CONFIG_DIR, OUTPUT_DIR, REPO_ROOT as PROJECT_ROOT, setup_sys_path, pick_device

setup_sys_path()

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from dehgat.config import load_config  # noqa: E402
from dehgat.data.review_graph import ReviewFraudDataset  # noqa: E402

OUT_ROOT = OUTPUT_DIR / "static_graph_baselines"


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_val_f1_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Maximize Fraud-F1 over observed validation scores + all-negative option;
    ties broken in favor of higher threshold (Method §3.5.3)."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    if thresholds.size == 0:
        return 1.0
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best_f1 = float(np.max(f1))
    if best_f1 <= 0.0:
        return float(np.max(probs) + 1e-6)
    # Tie-break toward highest threshold
    best_indices = np.flatnonzero(np.isclose(f1, best_f1, rtol=0.0, atol=1e-12))
    return float(thresholds[best_indices[-1]])


def recall_at_fpr_le(labels: np.ndarray, probs: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(labels, probs)
    elig = np.flatnonzero(fpr <= target_fpr)
    return 0.0 if elig.size == 0 else float(tpr[elig[-1]])


def evaluate_and_verify(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    ap = float(average_precision_score(labels, probs))
    auc = float(roc_auc_score(labels, probs))
    r_fpr1 = recall_at_fpr_le(labels, probs, 0.01)

    pred = (probs >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, pred, labels=[0, 1]).ravel())
    assert tn + fp + fn + tp == len(labels)
    f_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f_f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    l_f1 = 2.0 * tn / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    m_f1 = 0.5 * (f_f1 + l_f1)
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    # Strict mathematical consistency assertions (#1-#6)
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
        "threshold": float(threshold),
        "test_fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def standardize_train_only(raw_features: np.ndarray, train_indices: np.ndarray) -> np.ndarray:
    """Exact same training-only standardization as V42GraphBuilder."""
    raw = np.asarray(raw_features, dtype=np.float64)
    finite = np.isfinite(raw)
    observed = finite.copy()
    mask = np.zeros(len(raw), dtype=bool)
    mask[train_indices] = True
    observed[~mask] = False
    counts = observed.sum(axis=0)
    sums = np.where(observed, raw, 0.0).sum(axis=0)
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    centred = np.where(observed, raw - mean, 0.0)
    var = np.divide((centred**2).sum(axis=0), counts, out=np.ones_like(sums), where=counts > 0)
    std = np.sqrt(var)
    scale = np.where(std >= 1e-6, std, 1.0)
    values = np.where(finite, (raw - mean) / scale, 0.0)
    return values.astype(np.float32)


def scipy_to_torch_sparse(mat: sp.csr_matrix) -> torch.Tensor:
    coo = mat.tocoo()
    indices = np.vstack((coo.row, coo.col)).astype(np.int64)
    values = coo.data.astype(np.float32)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=coo.shape,
        dtype=torch.float32,
    ).coalesce()


def build_union_adj(relations: list[sp.csr_matrix]) -> sp.csr_matrix:
    acc = relations[0].copy()
    for rel in relations[1:]:
        acc = acc + rel
    acc = acc.tocsr()
    acc.data[:] = 1.0
    acc.setdiag(0.0)
    acc.eliminate_zeros()
    return acc


def normalize_sym(adj: sp.csr_matrix) -> sp.csr_matrix:
    n = adj.shape[0]
    a_hat = (adj + sp.eye(n, format="csr", dtype=np.float32)).tocsr()
    deg = np.asarray(a_hat.sum(axis=1)).reshape(-1)
    d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    d_mat = sp.diags(d_inv_sqrt)
    return (d_mat @ a_hat @ d_mat).tocsr()


def normalize_row(adj: sp.csr_matrix) -> sp.csr_matrix:
    a = adj.tocsr().copy()
    a.setdiag(0.0)
    a.eliminate_zeros()
    deg = np.asarray(a.sum(axis=1)).reshape(-1)
    d_inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
    return (sp.diags(d_inv) @ a).tocsr()


def build_capped_neighbor_table(
    adj: sp.csr_matrix, max_neighbors: int, seed: int, include_self: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic capped neighbor table (N, K) and boolean mask (N, K)
    using the same candidate cap b=50 as DEHGAT."""
    n = adj.shape[0]
    a = adj.tocsr().copy()
    a.setdiag(0.0)
    a.eliminate_zeros()
    width = max_neighbors + (1 if include_self else 0)
    nbr_idx = np.zeros((n, width), dtype=np.int64)
    nbr_mask = np.zeros((n, width), dtype=bool)
    rng = np.random.default_rng(seed)

    indptr = a.indptr
    indices = a.indices
    for i in range(n):
        col = 0
        if include_self:
            nbr_idx[i, 0] = i
            nbr_mask[i, 0] = True
            col = 1
        start, stop = int(indptr[i]), int(indptr[i + 1])
        neigh = indices[start:stop]
        if neigh.size == 0:
            continue
        if neigh.size > max_neighbors:
            chosen = rng.choice(neigh, size=max_neighbors, replace=False)
        else:
            chosen = neigh
        k = chosen.size
        nbr_idx[i, col : col + k] = chosen
        nbr_mask[i, col : col + k] = True

    return torch.from_numpy(nbr_idx), torch.from_numpy(nbr_mask)


# ---------------------------------------------------------------------------
# 1. GCN (Kipf & Welling, 2017) — Full-graph exact SpMM
# ---------------------------------------------------------------------------
class GCNModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(adj_norm, self.lin1(x))
        h = self.drop(F.gelu(self.norm1(h)))
        h = torch.sparse.mm(adj_norm, self.lin2(h))
        h = self.drop(F.gelu(self.norm2(h)))
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 2. GraphSAGE (Hamilton et al., 2017) — Full-graph mean aggregation
# ---------------------------------------------------------------------------
class GraphSAGEModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.self1 = nn.Linear(in_dim, hidden_dim)
        self.neigh1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.neigh2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_row: torch.Tensor) -> torch.Tensor:
        h = self.self1(x) + torch.sparse.mm(adj_row, self.neigh1(x))
        h = self.drop(F.gelu(self.norm1(h)))
        h = self.self2(h) + torch.sparse.mm(adj_row, self.neigh2(h))
        h = self.drop(F.gelu(self.norm2(h)))
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. R-GCN (Schlichtkrull et al., 2018) — Full-graph multi-relational SpMM
# ---------------------------------------------------------------------------
class RGCNModel(nn.Module):
    def __init__(self, in_dim: int, num_rels: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.self1 = nn.Linear(in_dim, hidden_dim)
        self.rel1 = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(num_rels)])
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.rel2 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_rels)])
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rel_adjs: list[torch.Tensor]) -> torch.Tensor:
        h = self.self1(x)
        for adj_r, lin_r in zip(rel_adjs, self.rel1):
            h = h + torch.sparse.mm(adj_r, lin_r(x))
        h = self.drop(F.gelu(self.norm1(h)))

        h2 = self.self2(h)
        for adj_r, lin_r in zip(rel_adjs, self.rel2):
            h2 = h2 + torch.sparse.mm(adj_r, lin_r(h))
        h2 = self.drop(F.gelu(self.norm2(h2)))
        return self.head(h2).squeeze(-1)


# ---------------------------------------------------------------------------
# 4. GAT (Veličković et al., 2018) — 4-head attention on capped union graph
# ---------------------------------------------------------------------------
class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.d_h = out_dim // heads
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.d_h))
        self.att_dst = nn.Parameter(torch.empty(heads, self.d_h))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(
        self, h: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        # Project all required nodes once: wh has shape (N, H, d_h)
        wh = self.lin(h).view(-1, self.heads, self.d_h)
        score_src = (wh * self.att_src).sum(dim=-1)  # (N, H)
        score_dst = (wh * self.att_dst).sum(dim=-1)  # (N, H)

        chunks = []
        chunk_size = 4096
        for start in range(0, len(target_ids), chunk_size):
            t_sub = target_ids[start : start + chunk_size]
            idx = nbr_idx[t_sub]  # (B, K)
            mask = nbr_mask[t_sub]  # (B, K)
            e = F.leaky_relu(
                score_dst[t_sub].unsqueeze(1) + score_src[idx], negative_slope=0.2
            )  # (B, K, H)
            e = e.masked_fill(~mask.unsqueeze(-1), -1e9)
            alpha = torch.softmax(e, dim=1)  # (B, K, H)
            alpha = self.drop(alpha)
            out = (alpha.unsqueeze(-1) * wh[idx]).sum(dim=1).reshape(len(t_sub), -1) + self.bias
            chunks.append(F.gelu(self.norm(out)))
        return torch.cat(chunks, dim=0)


class GATModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.layer1 = GATLayer(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.layer2 = GATLayer(hidden_dim, hidden_dim, heads=heads, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward_targets(
        self, x: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        # 2-hop exact subgraph evaluation for target_ids
        hop1_idx = nbr_idx[target_ids]
        hop1_mask = nbr_mask[target_ids]
        frontier = torch.unique(torch.cat([target_ids, hop1_idx[hop1_mask]]))

        # Compute layer1 only on needed frontier nodes
        h1_frontier = self.layer1(x, nbr_idx, nbr_mask, frontier)
        h1_full = x.new_zeros((x.shape[0], h1_frontier.shape[1]))
        h1_full[frontier] = h1_frontier

        # Compute layer2 on target_ids
        h2 = self.layer2(h1_full, nbr_idx, nbr_mask, target_ids)
        return self.head(h2).squeeze(-1)


# ---------------------------------------------------------------------------
# 5. HGT (Hu et al., WWW 2020) — Multi-relation Transformer attention
# ---------------------------------------------------------------------------
class HGTLayer(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, num_rels: int, heads: int = 4, dropout: float = 0.2
    ) -> None:
        super().__init__()
        assert out_dim % heads == 0
        self.num_rels = num_rels
        self.heads = heads
        self.d_h = out_dim // heads
        self.scale = 1.0 / math.sqrt(self.d_h)

        self.k_lin = nn.Linear(in_dim, out_dim, bias=False)
        self.q_lin = nn.Linear(in_dim, out_dim, bias=False)
        self.v_lin = nn.Linear(in_dim, out_dim, bias=False)
        self.a_lin = nn.Linear(out_dim, out_dim)
        self.skip_lin = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

        # Relation-specific attention & message matrices (Hu et al. 2020)
        self.rel_att = nn.Parameter(torch.empty(num_rels, heads, self.d_h, self.d_h))
        self.rel_msg = nn.Parameter(torch.empty(num_rels, heads, self.d_h, self.d_h))
        self.rel_pri = nn.Parameter(torch.ones(num_rels, heads))
        self.skip_alpha = nn.Parameter(torch.ones(1))
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

        for r in range(num_rels):
            nn.init.xavier_uniform_(self.rel_att[r])
            nn.init.xavier_uniform_(self.rel_msg[r])

    def forward(
        self,
        h: torch.Tensor,
        rel_nbr_idx: list[torch.Tensor],
        rel_nbr_mask: list[torch.Tensor],
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        k_all = self.k_lin(h).view(-1, self.heads, self.d_h)
        v_all = self.v_lin(h).view(-1, self.heads, self.d_h)
        gate = torch.sigmoid(self.skip_alpha)

        chunks = []
        chunk_size = 2048
        for start in range(0, len(target_ids), chunk_size):
            t_sub = target_ids[start : start + chunk_size]
            b = len(t_sub)
            q = self.q_lin(h[t_sub]).view(b, self.heads, self.d_h)
            scores_list, msgs_list, masks_list = [], [], []
            for r in range(self.num_rels):
                idx_r = rel_nbr_idx[r][t_sub]
                mask_r = rel_nbr_mask[r][t_sub]
                k_r = k_all[idx_r]
                v_r = v_all[idx_r]
                q_r = torch.einsum("bhd,hde->bhe", q, self.rel_att[r])
                att_r = (k_r * q_r.unsqueeze(1)).sum(dim=-1) * self.rel_pri[r].view(1, 1, self.heads) * self.scale
                msg_r = torch.einsum("bkhd,hde->bkhe", v_r, self.rel_msg[r])
                scores_list.append(att_r)
                msgs_list.append(msg_r)
                masks_list.append(mask_r)
            all_scores = torch.cat(scores_list, dim=1)
            all_msgs = torch.cat(msgs_list, dim=1)
            all_masks = torch.cat(masks_list, dim=1)
            has_any = all_masks.any(dim=1)
            all_scores = all_scores.masked_fill(~all_masks.unsqueeze(-1), -1e9)
            alpha = torch.softmax(all_scores, dim=1) * has_any.float().view(b, 1, 1)
            alpha = self.drop(alpha)
            agg = (alpha.unsqueeze(-1) * all_msgs).sum(dim=1).reshape(b, -1)
            trans = self.a_lin(F.gelu(agg))
            out = gate * trans + (1.0 - gate) * self.skip_lin(h[t_sub])
            chunks.append(self.norm(out))
        return torch.cat(chunks, dim=0)


class HGTModel(nn.Module):
    def __init__(
        self, in_dim: int, num_rels: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.layer1 = HGTLayer(hidden_dim, hidden_dim, num_rels=num_rels, heads=heads, dropout=dropout)
        self.layer2 = HGTLayer(hidden_dim, hidden_dim, num_rels=num_rels, heads=heads, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward_targets(
        self,
        x: torch.Tensor,
        rel_nbr_idx: list[torch.Tensor],
        rel_nbr_mask: list[torch.Tensor],
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        h0 = F.gelu(self.in_proj(x))
        frontier_parts = [target_ids]
        for idx_r, mask_r in zip(rel_nbr_idx, rel_nbr_mask):
            sub_idx = idx_r[target_ids]
            sub_mask = mask_r[target_ids]
            frontier_parts.append(sub_idx[sub_mask])
        frontier = torch.unique(torch.cat(frontier_parts))

        h1_f = self.layer1(h0, rel_nbr_idx, rel_nbr_mask, frontier)
        h1_full = h0.new_zeros((x.shape[0], h1_f.shape[1]))
        h1_full[frontier] = h1_f
        h2 = self.layer2(h1_full, rel_nbr_idx, rel_nbr_mask, target_ids)
        return self.head(h2).squeeze(-1)


# ---------------------------------------------------------------------------
# 6. PC-GNN (Liu et al., WWW 2021) — Pick (label-balanced) + Choose (distance filter)
# ---------------------------------------------------------------------------
class PCGNNModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_rels: int,
        hidden_dim: int = 64,
        keep_ratio: float = 0.5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_rels = num_rels
        self.keep_ratio = keep_ratio
        # Auxiliary label-aware distance scorer (Choose module)
        self.dist_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Per-relation intra-aggregation (2 layers)
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.rel_lin1 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_rels)])
        self.inter_w1 = nn.Linear(hidden_dim * (num_rels + 1), hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.rel_lin2 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_rels)])
        self.inter_w2 = nn.Linear(hidden_dim * (num_rels + 1), hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def _choose_aggregate(
        self,
        h: torch.Tensor,
        dist_scores: torch.Tensor,
        rel_nbr_idx: list[torch.Tensor],
        rel_nbr_mask: list[torch.Tensor],
        target_ids: torch.Tensor,
        rel_lins: nn.ModuleList,
        inter_w: nn.Linear,
        norm: nn.LayerNorm,
    ) -> torch.Tensor:
        chunks = []
        chunk_size = 4096
        for start in range(0, len(target_ids), chunk_size):
            t_sub = target_ids[start : start + chunk_size]
            p_t = dist_scores[t_sub].unsqueeze(1)
            parts = [h[t_sub]]
            for r in range(self.num_rels):
                idx_r = rel_nbr_idx[r][t_sub]
                mask_r = rel_nbr_mask[r][t_sub]
                k_max = idx_r.shape[1]
                d_r = torch.abs(p_t - dist_scores[idx_r]).masked_fill(~mask_r, 1e6)
                deg_r = mask_r.sum(dim=1)
                k_keep = torch.clamp((deg_r.float() * self.keep_ratio).ceil().long(), min=1)
                order = torch.argsort(d_r, dim=1)
                rank_grid = torch.arange(k_max, device=h.device).unsqueeze(0)
                keep_sorted = (rank_grid < k_keep.unsqueeze(1)) & (rank_grid < deg_r.unsqueeze(1))
                sorted_idx = torch.gather(idx_r, 1, order)
                sorted_dist = torch.gather(d_r, 1, order)
                sim_w = torch.clamp(1.0 - sorted_dist, min=1e-4) * keep_sorted.float()
                w_norm = sim_w / sim_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
                agg_r = (w_norm.unsqueeze(-1) * h[sorted_idx]).sum(dim=1)
                parts.append(rel_lins[r](agg_r))
            fused = inter_w(torch.cat(parts, dim=-1))
            chunks.append(self.drop(F.gelu(norm(fused))))
        return torch.cat(chunks, dim=0)

    def forward_targets(
        self,
        x: torch.Tensor,
        rel_nbr_idx: list[torch.Tensor],
        rel_nbr_mask: list[torch.Tensor],
        target_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist_logits_all = self.dist_mlp(x).squeeze(-1)
        dist_probs_all = torch.sigmoid(dist_logits_all).detach()
        h0 = F.gelu(self.in_proj(x))

        frontier_parts = [target_ids]
        for idx_r, mask_r in zip(rel_nbr_idx, rel_nbr_mask):
            sub_idx = idx_r[target_ids]
            sub_mask = mask_r[target_ids]
            frontier_parts.append(sub_idx[sub_mask])
        frontier = torch.unique(torch.cat(frontier_parts))

        h1_f = self._choose_aggregate(
            h0, dist_probs_all, rel_nbr_idx, rel_nbr_mask, frontier, self.rel_lin1, self.inter_w1, self.norm1
        )
        h1_full = h0.new_zeros((x.shape[0], h1_f.shape[1]))
        h1_full[frontier] = h1_f

        h2 = self._choose_aggregate(
            h1_full, dist_probs_all, rel_nbr_idx, rel_nbr_mask, target_ids, self.rel_lin2, self.inter_w2, self.norm2
        )
        return self.head(h2).squeeze(-1), dist_logits_all[target_ids]


# ---------------------------------------------------------------------------
# Unified training & deterministic evaluation loops
# ---------------------------------------------------------------------------
def train_fullbatch_spmm(
    name: str,
    model: nn.Module,
    x_cpu: torch.Tensor,
    graph_arg: Any,
    y_np: np.ndarray,
    vis_train: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    w_plus: float,
    max_epochs: int = 250,
    patience: int = 35,
    lr: float = 1e-3,
    wd: float = 1e-4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    y_t = torch.from_numpy(y_np.astype(np.float32))
    pos_w = torch.tensor([w_plus], dtype=torch.float32)
    log_w = math.log(w_plus)

    best_val_ap = -1.0
    best_state = None
    best_epoch = 0
    bad = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_cpu, graph_arg)
        loss = F.binary_cross_entropy_with_logits(logits[vis_train], y_t[vis_train], pos_weight=pos_w)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_cpu, graph_arg)[val_idx].numpy()
            val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits - log_w, -40.0, 40.0)))
            val_ap = float(average_precision_score(y_np[val_idx], val_probs))
        if val_ap > best_val_ap + 1e-6:
            best_val_ap = val_ap
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_logits = model(x_cpu, graph_arg).numpy()
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits[val_idx] - log_w, -40.0, 40.0)))
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits[test_idx] - log_w, -40.0, 40.0)))
    thr = choose_val_f1_threshold(y_np[val_idx], val_probs)
    metrics = evaluate_and_verify(y_np[test_idx], test_probs, thr)
    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "best_epoch": best_epoch,
        "best_val_auprc": best_val_ap,
        "params": int(sum(p.numel() for p in model.parameters())),
        "elapsed_sec": elapsed,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "metrics": metrics,
    }


def predict_batched_targets(
    model: nn.Module,
    x_dev: torch.Tensor,
    graph_args: tuple,
    indices: np.ndarray,
    device: torch.device,
    log_w: float,
    batch_size: int = 512,
    is_pcgnn: bool = False,
) -> np.ndarray:
    model.eval()
    out = np.empty(len(indices), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_ids = torch.from_numpy(indices[start : start + batch_size]).to(device)
            res = model.forward_targets(x_dev, *graph_args, batch_ids)
            logits = res[0] if is_pcgnn else res
            probs = torch.sigmoid(logits - log_w).cpu().numpy()
            out[start : start + len(probs)] = probs
    return out


def train_minibatch_attention(
    name: str,
    model: nn.Module,
    x_dev: torch.Tensor,
    graph_args: tuple,
    y_np: np.ndarray,
    vis_train: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    w_plus: float,
    device: torch.device,
    seed: int,
    max_epochs: int = 80,
    patience: int = 18,
    batch_size: int = 256,
    lr: float = 1e-3,
    wd: float = 1e-4,
    is_pcgnn: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    y_dev = torch.from_numpy(y_np.astype(np.float32)).to(device)
    pos_w = torch.tensor([w_plus], dtype=torch.float32, device=device)
    log_w = math.log(w_plus)

    pos_train = vis_train[y_np[vis_train] == 1]
    neg_train = vis_train[y_np[vis_train] == 0]
    rng = np.random.default_rng(seed + 100)

    best_val_ap = -1.0
    best_state = None
    best_epoch = 0
    bad = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        if is_pcgnn:
            # Label-balanced Pick sampler (Liu et al., WWW 2021)
            n_steps = max(4, math.ceil(len(vis_train) / batch_size))
            half = batch_size // 2
            for _ in range(n_steps):
                b_pos = rng.choice(pos_train, size=half, replace=True)
                b_neg = rng.choice(neg_train, size=half, replace=(len(neg_train) < half))
                b_ids = np.concatenate([b_pos, b_neg])
                rng.shuffle(b_ids)
                b_t = torch.from_numpy(b_ids).to(device)
                opt.zero_grad()
                logits, dist_logits = model.forward_targets(x_dev, *graph_args, b_t)
                # Under 1:1 balanced sampling, unweighted BCE matches calibrated balanced objective;
                # use log_w=0 for balanced PC-GNN, or standard weighted BCE on vis_train
                loss_cls = F.binary_cross_entropy_with_logits(logits, y_dev[b_t])
                loss_dist = F.binary_cross_entropy_with_logits(dist_logits, y_dev[b_t])
                loss = loss_cls + 0.5 * loss_dist
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        else:
            perm = rng.permutation(vis_train)
            for start in range(0, len(perm), batch_size):
                b_ids = perm[start : start + batch_size]
                b_t = torch.from_numpy(b_ids).to(device)
                opt.zero_grad()
                logits = model.forward_targets(x_dev, *graph_args, b_t)
                loss = F.binary_cross_entropy_with_logits(logits, y_dev[b_t], pos_weight=pos_w)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        eval_log_w = 0.0 if is_pcgnn else log_w
        val_probs = predict_batched_targets(
            model, x_dev, graph_args, val_idx, device, eval_log_w, batch_size=512, is_pcgnn=is_pcgnn
        )
        val_ap = float(average_precision_score(y_np[val_idx], val_probs))
        if val_ap > best_val_ap + 1e-6:
            best_val_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    eval_log_w = 0.0 if is_pcgnn else log_w
    val_probs = predict_batched_targets(
        model, x_dev, graph_args, val_idx, device, eval_log_w, batch_size=512, is_pcgnn=is_pcgnn
    )
    test_probs = predict_batched_targets(
        model, x_dev, graph_args, test_idx, device, eval_log_w, batch_size=512, is_pcgnn=is_pcgnn
    )
    thr = choose_val_f1_threshold(y_np[val_idx], val_probs)
    metrics = evaluate_and_verify(y_np[test_idx], test_probs, thr)
    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "best_epoch": best_epoch,
        "best_val_auprc": best_val_ap,
        "params": int(sum(p.numel() for p in model.parameters())),
        "elapsed_sec": elapsed,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "metrics": metrics,
    }


def run_dataset(dataset_name: str, config_path: Path, seed: int = 0, label_rate: float = 0.10) -> dict[str, Any]:
    print(f"\n==================== {dataset_name.upper()} (seed={seed}, label_rate={label_rate}) ====================")
    # load_config resolves data/... against DEHGAT_DATA_DIR (yaml.safe_load would use the cwd)
    config = load_config(config_path)
    # Ensure ReviewFraudDataset receives model.edge_attr_dim
    config.setdefault("model", {})["edge_attr_dim"] = 3
    dataset = ReviewFraudDataset(config, seed=seed, label_rate=label_rate)

    y_np = np.asarray(dataset.data.labels, dtype=np.int64)
    train_idx = dataset.indices("train")
    val_idx = dataset.indices("validation")
    test_idx = dataset.indices("test")
    vis_train = np.flatnonzero(dataset.data.labeled_mask)
    x_np = standardize_train_only(dataset.data.features, train_idx)

    n_pos = int((y_np[vis_train] == 1).sum())
    n_neg = int((y_np[vis_train] == 0).sum())
    w_plus = float(n_neg / max(1, n_pos))
    print(
        f"Nodes={len(y_np)} | Train={len(train_idx)} (Vis={len(vis_train)}, Pos={n_pos}) | "
        f"Val={len(val_idx)} | Test={len(test_idx)} (Pos={int(y_np[test_idx].sum())}) | w+={w_plus:.3f}"
    )

    relations = dataset.data.relations
    num_rels = len(relations)
    union_adj = build_union_adj(relations)

    # Sparse normalized matrices (CPU exact SpMM)
    adj_sym = scipy_to_torch_sparse(normalize_sym(union_adj))
    adj_row = scipy_to_torch_sparse(normalize_row(union_adj))
    rel_rows = [scipy_to_torch_sparse(normalize_row(r)) for r in relations]
    x_cpu = torch.from_numpy(x_np)

    # Device for dense/attention baselines
    device = pick_device()
    print(f"Attention baselines device: {device}")
    x_dev = x_cpu.to(device)

    # Deterministic b=50 capped neighbor tables (matching DEHGAT budget)
    union_idx, union_mask = build_capped_neighbor_table(union_adj, max_neighbors=50, seed=seed + 11, include_self=True)
    union_idx_dev, union_mask_dev = union_idx.to(device), union_mask.to(device)

    rel_idx_dev, rel_mask_dev = [], []
    for r_i, rel in enumerate(relations):
        r_idx, r_mask = build_capped_neighbor_table(rel, max_neighbors=50, seed=seed + 31 + r_i, include_self=False)
        rel_idx_dev.append(r_idx.to(device))
        rel_mask_dev.append(r_mask.to(device))

    in_dim = x_np.shape[1]
    ds_out = OUT_ROOT / dataset_name
    ds_out.mkdir(parents=True, exist_ok=True)
    results_summary: list[dict[str, Any]] = []

    jobs = [
        ("GCN", "spmm"),
        ("GraphSAGE", "spmm"),
        ("R-GCN", "spmm"),
        ("GAT", "attn"),
        ("HGT", "attn"),
        ("PC-GNN", "pcgnn"),
    ]

    for model_name, mode in jobs:
        set_all_seeds(seed)
        if model_name == "GCN":
            res = train_fullbatch_spmm(
                "GCN", GCNModel(in_dim, 64), x_cpu, adj_sym, y_np, vis_train, val_idx, test_idx, w_plus
            )
        elif model_name == "GraphSAGE":
            res = train_fullbatch_spmm(
                "GraphSAGE", GraphSAGEModel(in_dim, 64), x_cpu, adj_row, y_np, vis_train, val_idx, test_idx, w_plus
            )
        elif model_name == "R-GCN":
            res = train_fullbatch_spmm(
                "R-GCN", RGCNModel(in_dim, num_rels, 64), x_cpu, rel_rows, y_np, vis_train, val_idx, test_idx, w_plus
            )
        elif model_name == "GAT":
            res = train_minibatch_attention(
                "GAT",
                GATModel(in_dim, 64, heads=4),
                x_dev,
                (union_idx_dev, union_mask_dev),
                y_np,
                vis_train,
                val_idx,
                test_idx,
                w_plus,
                device,
                seed,
            )
        elif model_name == "HGT":
            res = train_minibatch_attention(
                "HGT",
                HGTModel(in_dim, num_rels, 64, heads=4),
                x_dev,
                (rel_idx_dev, rel_mask_dev),
                y_np,
                vis_train,
                val_idx,
                test_idx,
                w_plus,
                device,
                seed,
            )
        elif model_name == "PC-GNN":
            res = train_minibatch_attention(
                "PC-GNN",
                PCGNNModel(in_dim, num_rels, 64, keep_ratio=0.5),
                x_dev,
                (rel_idx_dev, rel_mask_dev),
                y_np,
                vis_train,
                val_idx,
                test_idx,
                w_plus,
                device,
                seed,
                is_pcgnn=True,
            )

        slug = model_name.lower().replace("-", "_")
        np.savez_compressed(
            ds_out / f"{slug}_seed{seed}.npz",
            val_id=val_idx,
            val_label=y_np[val_idx],
            val_prob=res["val_probs"],
            test_id=test_idx,
            test_label=y_np[test_idx],
            test_prob=res["test_probs"],
        )
        rec = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "label_rate": label_rate,
            "best_epoch": res["best_epoch"],
            "best_val_auprc": res["best_val_auprc"],
            "params": res["params"],
            "elapsed_sec": res["elapsed_sec"],
            "metrics": res["metrics"],
        }
        results_summary.append(rec)
        m = res["metrics"]
        print(
            f"  [{model_name:<9}] AP={m['auprc']:.4f} | AUC={m['auroc']:.4f} | "
            f"mF1={m['macro_f1']:.4f} | F1={m['fraud_f1']:.4f} | R@1%={m['recall_at_fpr_1pct']:.4f} | "
            f"ep={res['best_epoch']:>3} | params={res['params']:,} | {res['elapsed_sec']:.1f}s"
        )

    summary_path = ds_out / f"summary_seed{seed}.json"
    summary_path.write_text(json.dumps(results_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Saved {summary_path}")
    return {"dataset": dataset_name, "results": results_summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["amazon", "yelpchi"], choices=["amazon", "yelpchi"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-rate", type=float, default=0.10)
    args = parser.parse_args()

    cfg_map = {
        "amazon": CONFIG_DIR / "amazon.yaml",
        "yelpchi": CONFIG_DIR / "yelpchi.yaml",
    }
    all_out = {}
    for ds in args.datasets:
        all_out[ds] = run_dataset(ds, cfg_map[ds], seed=args.seed, label_rate=args.label_rate)

    combined = OUT_ROOT / f"all_static_graph_baselines_seed{args.seed}.json"
    combined.write_text(json.dumps(all_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Combined summary written to {combined}")


if __name__ == "__main__":
    main()
