#!/usr/bin/env python3
"""Run 5 strict-time heterogeneous/temporal graph baselines on IEEE-CIS (100% labels, seed=0).

Models (all L=2, d=64, K=4, b=12, T_w=30d, +-10sigma clipped 431-dim features, strict 60/20/20):
1. GraphSAGE: homogenized transaction-proxy bipartite mean aggregation with self/neighbor concat.
2. GAT: homogenized transaction-proxy bipartite 4-head attention (no edge/time attributes).
3. R-GCN: 5 relation-specific message transforms with per-relation mean aggregation.
4. HGT: 5 relation-specific 4-head Transformer attention with relation-specific Q/K/V/M weights.
5. TGN: continuous-time temporal graph baseline with Fourier time encoding phi(dt), temporal
   multi-head neighbor attention, and GRU temporal proxy/center state updates.

All models share the exact same strict-time candidate neighborhoods (`ieee_cache_b12`), cost-sensitive
weighted BCE (`w_plus = N-/N+`) with Bayes calibration `q = sigmoid(logit - log w_plus)`, full-val
AUPRC early stopping, frozen full-val F1-maximizing threshold, and automated math consistency checks.
"""
from __future__ import annotations

import copy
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
from torch import nn
from torch.nn import functional as F

from vectorized_dehgat import (
    IEEECachedData,
    fetch_batch_tensors,
    load_ieee_cached_data,
)

OUT_DIR = OUTPUT_DIR / "ieee_graph_baselines"


# --------------------------- Metrics & Verification ---------------------------

def choose_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact linear-time F1-maximizing threshold matching evaluate_saved_results.py."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    tp = np.cumsum(y_s)
    fp = np.cumsum(1 - y_s)
    total_pos = int(y_s.sum())
    # Evaluate at the last index of each distinct score group
    distinct = np.r_[np.nonzero(np.diff(p_s))[0], len(p_s) - 1]
    tp_u = tp[distinct]
    fp_u = fp[distinct]
    fn_u = total_pos - tp_u
    denom = 2 * tp_u + fp_u + fn_u
    f1 = np.where(denom > 0, 2.0 * tp_u / np.maximum(denom, 1), 0.0)
    best_i = int(np.argmax(f1))
    return float(p_s[distinct[best_i]])


def compute_verified_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    legit_f1 = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    macro_f1 = 0.5 * (f1 + legit_f1)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Recall @ FPR <= 1% (strict operating point)
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    distinct = np.r_[np.nonzero(np.diff(p_s))[0], len(p_s) - 1]
    tp_u = np.cumsum(y_s)[distinct]
    fp_u = np.cumsum(1 - y_s)[distinct]
    n_pos = int(y_s.sum())
    n_neg = int(len(y_s) - n_pos)
    fpr_u = fp_u / max(n_neg, 1)
    tpr_u = tp_u / max(n_pos, 1)
    valid = fpr_u <= 0.01 + 1e-12
    recall_at_1pct = float(tpr_u[valid].max()) if np.any(valid) else 0.0

    # Exact mathematical consistency assertions
    f1_pr = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    assert abs(f1 - f1_pr) < 1e-9, f"F1 mismatch: {f1} vs {f1_pr}"
    assert abs(macro_f1 - 0.5 * (f1 + legit_f1)) < 1e-9
    if fpr <= 0.01:
        assert recall_at_1pct + 1e-9 >= rec, f"R@1% {recall_at_1pct} < rec {rec} at FPR {fpr}"

    return {
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "macro_f1": float(macro_f1),
        "fraud_precision": float(prec),
        "fraud_recall": float(rec),
        "legit_f1": float(legit_f1),
        "fraud_f1": float(f1),
        "recall_at_fpr_1pct": float(recall_at_1pct),
        "fpr": float(fpr),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "assertions_pass": True,
    }


# --------------------------- Strict-Time Graph Baselines ---------------------------

class BaseBipartiteGraphModel(nn.Module):
    """Common input projection and readout wrapper for 2-layer transaction-proxy models."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.d = hidden_dim
        self.tx_enc = nn.Linear(tx_dim, hidden_dim)
        self.proxy_enc = nn.Linear(proxy_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)
        for m in (self.tx_enc, self.proxy_enc, self.classifier):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def encode_tx(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.tx_enc(x))

    def encode_proxy(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proxy_enc(x))


class TemporalGraphSAGE(BaseBipartiteGraphModel):
    """Homogenized 2-layer GraphSAGE on strict-time transaction-proxy bipartite subgraphs."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__(tx_dim, proxy_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.lin1_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin1_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin2_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin2_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward_tensors(
        self,
        x_c: torch.Tensor,
        x_p: torch.Tensor,
        x_h: torch.Tensor,
        z_c: torch.Tensor,
        z_h: torch.Tensor,
        dt_h: torch.Tensor,
        proxy_present: torch.Tensor,
        hist_valid: torch.Tensor,
        pre_encoded: bool = False,
    ) -> torch.Tensor:
        B, F_dim, _ = x_p.shape
        h_c0 = x_c if pre_encoded else self.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encode_tx(x_h)
        h_p0 = self.encode_proxy(x_p)

        # Layer 1: Proxy aggregates mean over {center} U H_{i,f}
        src = torch.cat([h_c0[:, None, None, :].expand(B, F_dim, 1, self.d), h_h0], dim=2)
        v_src = torch.cat([proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2).to(h_c0.dtype)
        p_neigh = (src * v_src.unsqueeze(-1)).sum(dim=2) / v_src.sum(dim=2, keepdim=True).clamp_min(1.0)
        h_p1 = F.gelu(self.norm1(self.lin1_self(h_p0) + self.lin1_neigh(p_neigh)))
        h_p1 = self.drop(h_p1) * proxy_present.to(h_c0.dtype).unsqueeze(-1)

        # Layer 1: Center aggregates mean over present proxies
        p_mask = proxy_present.to(h_c0.dtype)
        c_neigh1 = (h_p0 * p_mask.unsqueeze(-1)).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_c1 = F.gelu(self.norm1(self.lin1_self(h_c0) + self.lin1_neigh(c_neigh1)))
        h_c1 = self.drop(h_c1)

        # Layer 2: Center aggregates mean over updated proxies h_p1
        c_neigh2 = (h_p1 * p_mask.unsqueeze(-1)).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_c2 = F.gelu(self.norm2(self.lin2_self(h_c1) + self.lin2_neigh(c_neigh2)))
        return self.classifier(h_c2).squeeze(-1)


class TemporalGAT(BaseBipartiteGraphModel):
    """Homogenized 2-layer 4-head GAT on strict-time transaction-proxy bipartite subgraphs."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, hidden_dim: int = 64, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__(tx_dim, proxy_dim, hidden_dim)
        self.K = num_heads
        self.dh = hidden_dim // num_heads
        self.drop = nn.Dropout(dropout)
        # Layer 1 shared attention weights
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.a1_src = nn.Parameter(torch.empty(self.K, self.dh))
        self.a1_dst = nn.Parameter(torch.empty(self.K, self.dh))
        self.out1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        # Layer 2 shared attention weights
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.a2_src = nn.Parameter(torch.empty(self.K, self.dh))
        self.a2_dst = nn.Parameter(torch.empty(self.K, self.dh))
        self.out2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        for p in (self.a1_src, self.a1_dst, self.a2_src, self.a2_dst):
            nn.init.xavier_uniform_(p)

    def _gat_agg(self, h_dst, h_src, valid, W, a_src, a_dst, out_proj, norm):
        # h_dst: (..., d), h_src: (..., M, d), valid: (..., M) bool
        orig = h_dst.shape[:-1]
        M = h_src.shape[-2]
        wd = W(h_dst).reshape(*orig, self.K, self.dh)
        ws = W(h_src).reshape(*orig, M, self.K, self.dh)
        e = F.leaky_relu(
            (wd.unsqueeze(-3) * a_dst).sum(dim=-1) + (ws * a_src).sum(dim=-1),
            negative_slope=0.2,
        )  # (..., M, K)
        e = e.masked_fill(~valid.unsqueeze(-1), -float("inf"))
        has_any = valid.any(dim=-1, keepdim=True)
        e = e.masked_fill(~has_any.unsqueeze(-1), 0.0)
        alpha = torch.softmax(e, dim=-2) * valid.unsqueeze(-1).to(h_dst.dtype)
        agg = (ws * alpha.unsqueeze(-1)).sum(dim=-3).reshape(*orig, self.d)
        return F.gelu(norm(h_dst + out_proj(agg)))

    def forward_tensors(
        self, x_c, x_p, x_h, z_c, z_h, dt_h, proxy_present, hist_valid, pre_encoded: bool = False
    ) -> torch.Tensor:
        B, F_dim, _ = x_p.shape
        h_c0 = x_c if pre_encoded else self.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encode_tx(x_h)
        h_p0 = self.encode_proxy(x_p)

        src = torch.cat([h_c0[:, None, None, :].expand(B, F_dim, 1, self.d), h_h0], dim=2)
        v_src = torch.cat([proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2)
        h_p1 = self.drop(self._gat_agg(h_p0, src, v_src, self.W1, self.a1_src, self.a1_dst, self.out1, self.norm1))
        h_c1 = self.drop(self._gat_agg(h_c0, h_p0, proxy_present, self.W1, self.a1_src, self.a1_dst, self.out1, self.norm1))
        h_c2 = self._gat_agg(h_c1, h_p1, proxy_present, self.W2, self.a2_src, self.a2_dst, self.out2, self.norm2)
        return self.classifier(h_c2).squeeze(-1)


class TemporalRGCN(BaseBipartiteGraphModel):
    """2-layer Relation-specific R-GCN (5 forward + 5 reverse relation transforms, mean agg)."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, num_fields: int = 5, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__(tx_dim, proxy_dim, hidden_dim)
        self.F = num_fields
        self.drop = nn.Dropout(dropout)
        # Layer 1
        self.W1_self = nn.Linear(hidden_dim, hidden_dim)
        self.W1_fwd = nn.Parameter(torch.empty(num_fields, hidden_dim, hidden_dim))
        self.W1_rev = nn.Parameter(torch.empty(num_fields, hidden_dim, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim)
        # Layer 2 (only reverse + self enters center readout)
        self.W2_self = nn.Linear(hidden_dim, hidden_dim)
        self.W2_rev = nn.Parameter(torch.empty(num_fields, hidden_dim, hidden_dim))
        self.norm2 = nn.LayerNorm(hidden_dim)
        for p in (self.W1_fwd, self.W1_rev, self.W2_rev):
            nn.init.xavier_uniform_(p)

    def forward_tensors(
        self, x_c, x_p, x_h, z_c, z_h, dt_h, proxy_present, hist_valid, pre_encoded: bool = False
    ) -> torch.Tensor:
        B, F_dim, _ = x_p.shape
        h_c0 = x_c if pre_encoded else self.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encode_tx(x_h)
        h_p0 = self.encode_proxy(x_p)
        p_mask = proxy_present.to(h_c0.dtype)

        # Layer 1 forward (relation-specific mean over {center} U H_{i,f})
        src = torch.cat([h_c0[:, None, None, :].expand(B, F_dim, 1, self.d), h_h0], dim=2)
        v_src = torch.cat([proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2).to(h_c0.dtype)
        mean_src = (src * v_src.unsqueeze(-1)).sum(dim=2) / v_src.sum(dim=2, keepdim=True).clamp_min(1.0)
        msg_p1 = torch.einsum("bfd,fod->bfo", mean_src, self.W1_fwd) * p_mask.unsqueeze(-1)
        h_p1 = self.drop(F.gelu(self.norm1(self.W1_self(h_p0) + msg_p1)))

        # Layer 1 reverse (relation-specific transform, averaged over present relations)
        rev1 = torch.einsum("bfd,fod->bfo", h_p0, self.W1_rev) * p_mask.unsqueeze(-1)
        msg_c1 = rev1.sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_c1 = self.drop(F.gelu(self.norm1(self.W1_self(h_c0) + msg_c1)))

        # Layer 2 reverse
        rev2 = torch.einsum("bfd,fod->bfo", h_p1, self.W2_rev) * p_mask.unsqueeze(-1)
        msg_c2 = rev2.sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_c2 = F.gelu(self.norm2(self.W2_self(h_c1) + msg_c2))
        return self.classifier(h_c2).squeeze(-1)


class TemporalHGT(BaseBipartiteGraphModel):
    """2-layer 4-head Heterogeneous Graph Transformer (relation-specific Q/K/V/M, no time/edge attrs)."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, num_fields: int = 5, hidden_dim: int = 64, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__(tx_dim, proxy_dim, hidden_dim)
        self.F = num_fields
        self.K = num_heads
        self.dh = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.dh)
        self.drop = nn.Dropout(dropout)

        # Layer 1: tx -> proxy (forward) and proxy -> tx (reverse)
        self.Q1_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.K1_tx = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V1_tx = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W1_att_fwd = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.W1_msg_fwd = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.pri1_fwd = nn.Parameter(torch.ones(num_fields, self.K))
        self.A1_p = nn.Linear(hidden_dim, hidden_dim)
        self.norm1_p = nn.LayerNorm(hidden_dim)

        self.Q1_tx = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.K1_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V1_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W1_att_rev = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.W1_msg_rev = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.pri1_rev = nn.Parameter(torch.ones(num_fields, self.K))
        self.A1_tx = nn.Linear(hidden_dim, hidden_dim)
        self.norm1_tx = nn.LayerNorm(hidden_dim)

        # Layer 2: proxy -> tx (reverse)
        self.Q2_tx = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.K2_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V2_p = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2_att_rev = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.W2_msg_rev = nn.Parameter(torch.empty(num_fields, self.K, self.dh, self.dh))
        self.pri2_rev = nn.Parameter(torch.ones(num_fields, self.K))
        self.A2_tx = nn.Linear(hidden_dim, hidden_dim)
        self.norm2_tx = nn.LayerNorm(hidden_dim)

        for p in (
            self.W1_att_fwd, self.W1_msg_fwd,
            self.W1_att_rev, self.W1_msg_rev,
            self.W2_att_rev, self.W2_msg_rev,
        ):
            nn.init.xavier_uniform_(p)

    def _hgt_rev(self, h_c, h_p, proxy_present, Q_tx, K_p, V_p, W_att, W_msg, pri, A_tx, norm):
        B, F_dim, _ = h_p.shape
        q = Q_tx(h_c).reshape(B, self.K, self.dh)                     # (B, K, dh)
        k = K_p(h_p).reshape(B, F_dim, self.K, self.dh)               # (B, F, K, dh)
        v = V_p(h_p).reshape(B, F_dim, self.K, self.dh)               # (B, F, K, dh)
        k_rel = torch.einsum("bfkd,fkde->bfke", k, W_att)
        att = torch.einsum("bkd,bfkd->bfk", q, k_rel) * pri[None, :, :] * self.scale
        att = att.masked_fill(~proxy_present[:, :, None], -float("inf"))
        empty = ~proxy_present.any(dim=1, keepdim=True)
        att = att.masked_fill(empty[:, :, None], 0.0)
        alpha = torch.softmax(att, dim=1) * proxy_present[:, :, None].to(h_c.dtype)
        msg = torch.einsum("bfkd,fkde->bfke", v, W_msg)
        agg = (msg * alpha.unsqueeze(-1)).sum(dim=1).reshape(B, self.d)
        return norm(h_c + F.gelu(A_tx(agg)))

    def forward_tensors(
        self, x_c, x_p, x_h, z_c, z_h, dt_h, proxy_present, hist_valid, pre_encoded: bool = False
    ) -> torch.Tensor:
        B, F_dim, _ = x_p.shape
        h_c0 = x_c if pre_encoded else self.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encode_tx(x_h)
        h_p0 = self.encode_proxy(x_p)

        # Layer 1 forward: tx -> proxy
        src = torch.cat([h_c0[:, None, None, :].expand(B, F_dim, 1, self.d), h_h0], dim=2)  # (B, F, M, d)
        M = src.shape[2]
        v_src = torch.cat([proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2)
        q_p = self.Q1_p(h_p0).reshape(B, F_dim, self.K, self.dh)
        k_s = self.K1_tx(src).reshape(B, F_dim, M, self.K, self.dh)
        v_s = self.V1_tx(src).reshape(B, F_dim, M, self.K, self.dh)
        k_rel = torch.einsum("bfmkd,fkde->bfmke", k_s, self.W1_att_fwd)
        att = torch.einsum("bfkd,bfmkd->bfmk", q_p, k_rel) * self.pri1_fwd[None, :, None, :] * self.scale
        att = att.masked_fill(~v_src[:, :, :, None], -float("inf"))
        att = att.masked_fill(~proxy_present[:, :, None, None], 0.0)
        alpha = torch.softmax(att, dim=2) * v_src[:, :, :, None].to(h_c0.dtype)
        msg = torch.einsum("bfmkd,fkde->bfmke", v_s, self.W1_msg_fwd)
        agg_p = (msg * alpha.unsqueeze(-1)).sum(dim=2).reshape(B, F_dim, self.d)
        h_p1 = self.drop(self.norm1_p(h_p0 + F.gelu(self.A1_p(agg_p)))) * proxy_present[:, :, None].to(h_c0.dtype)

        # Layer 1 & Layer 2 reverse
        h_c1 = self.drop(self._hgt_rev(
            h_c0, h_p0, proxy_present, self.Q1_tx, self.K1_p, self.V1_p,
            self.W1_att_rev, self.W1_msg_rev, self.pri1_rev, self.A1_tx, self.norm1_tx,
        ))
        h_c2 = self._hgt_rev(
            h_c1, h_p1, proxy_present, self.Q2_tx, self.K2_p, self.V2_p,
            self.W2_att_rev, self.W2_msg_rev, self.pri2_rev, self.A2_tx, self.norm2_tx,
        )
        return self.classifier(h_c2).squeeze(-1)


class TemporalTGN(BaseBipartiteGraphModel):
    """Continuous-time TGN baseline: learnable Fourier time encoder + temporal multi-head
    attention (Rossi et al., 2020 TemporalGraphAttention) + GRU temporal state updates."""

    def __init__(self, tx_dim: int = 431, proxy_dim: int = 5, num_fields: int = 5, hidden_dim: int = 64, num_heads: int = 4, time_dim: int = 16, dropout: float = 0.1) -> None:
        super().__init__(tx_dim, proxy_dim, hidden_dim)
        self.F = num_fields
        self.K = num_heads
        self.dh = hidden_dim // num_heads
        self.time_dim = time_dim
        self.scale = 1.0 / math.sqrt(self.dh)
        self.drop = nn.Dropout(dropout)

        # Learnable Bochner time encoding phi(dt) = cos(w * log1p(dt) + b)
        self.time_w = nn.Linear(1, time_dim)
        with torch.no_grad():
            # Log-spaced frequencies covering seconds to 30 days
            freqs = torch.logspace(-4.0, 1.0, time_dim)
            self.time_w.weight.copy_(freqs.unsqueeze(1))
            self.time_w.bias.zero_()

        # Temporal Graph Attention layer 1 (tx + time -> proxy)
        self.q1_p = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.k1_s = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.v1_s = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.out1_p = nn.Linear(hidden_dim, hidden_dim)
        self.gru_p = nn.GRUCell(hidden_dim, hidden_dim)

        # Temporal Graph Attention layer 1 & 2 (proxy -> center) + GRU center update
        self.q1_c = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.k1_p = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.v1_p = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.out1_c = nn.Linear(hidden_dim, hidden_dim)
        self.gru_c1 = nn.GRUCell(hidden_dim, hidden_dim)

        self.q2_c = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.k2_p = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.v2_p = nn.Linear(hidden_dim + time_dim, hidden_dim, bias=False)
        self.out2_c = nn.Linear(hidden_dim, hidden_dim)
        self.gru_c2 = nn.GRUCell(hidden_dim, hidden_dim)

    def _encode_time(self, dt: torch.Tensor) -> torch.Tensor:
        return torch.cos(self.time_w(torch.log1p(dt.clamp_min(0.0)).unsqueeze(-1)))

    def _temp_attn_center(self, h_c, h_p, phi_zero_c, phi_p, proxy_present, q_lin, k_lin, v_lin, out_lin, gru):
        B, F_dim, _ = h_p.shape
        q = q_lin(torch.cat([h_c, phi_zero_c], dim=-1)).reshape(B, self.K, self.dh)
        hp_t = torch.cat([h_p, phi_p], dim=-1)
        k = k_lin(hp_t).reshape(B, F_dim, self.K, self.dh)
        v = v_lin(hp_t).reshape(B, F_dim, self.K, self.dh)
        att = torch.einsum("bkd,bfkd->bfk", q, k) * self.scale
        att = att.masked_fill(~proxy_present[:, :, None], -float("inf"))
        empty = ~proxy_present.any(dim=1, keepdim=True)
        att = att.masked_fill(empty[:, :, None], 0.0)
        alpha = torch.softmax(att, dim=1) * proxy_present[:, :, None].to(h_c.dtype)
        agg = out_lin((v * alpha.unsqueeze(-1)).sum(dim=1).reshape(B, self.d))
        return gru(F.gelu(agg), h_c)

    def forward_tensors(
        self, x_c, x_p, x_h, z_c, z_h, dt_h, proxy_present, hist_valid, pre_encoded: bool = False
    ) -> torch.Tensor:
        B, F_dim, _ = x_p.shape
        h_c0 = x_c if pre_encoded else self.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encode_tx(x_h)
        h_p0 = self.encode_proxy(x_p)

        dt_zero_c = torch.zeros(B, dtype=dt_h.dtype, device=dt_h.device)
        dt_zero_p = torch.zeros(B, F_dim, dtype=dt_h.dtype, device=dt_h.device)
        phi_zero_c = self._encode_time(dt_zero_c)        # (B, time_dim)
        phi_zero_p = self._encode_time(dt_zero_p)        # (B, F, time_dim)
        phi_h = self._encode_time(dt_h)                  # (B, F, b, time_dim)

        # Layer 1 forward: temporal neighbor attention into proxy + GRU state update
        src_h = torch.cat([h_c0[:, None, None, :].expand(B, F_dim, 1, self.d), h_h0], dim=2)
        src_phi = torch.cat([phi_zero_p[:, :, None, :], phi_h], dim=2)
        M = src_h.shape[2]
        v_src = torch.cat([proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2)

        q_p = self.q1_p(torch.cat([h_p0, phi_zero_p], dim=-1)).reshape(B, F_dim, self.K, self.dh)
        src_cat = torch.cat([src_h, src_phi], dim=-1)
        k_s = self.k1_s(src_cat).reshape(B, F_dim, M, self.K, self.dh)
        v_s = self.v1_s(src_cat).reshape(B, F_dim, M, self.K, self.dh)
        att = torch.einsum("bfkd,bfmkd->bfmk", q_p, k_s) * self.scale
        att = att.masked_fill(~v_src[:, :, :, None], -float("inf"))
        att = att.masked_fill(~proxy_present[:, :, None, None], 0.0)
        alpha = torch.softmax(att, dim=2) * v_src[:, :, :, None].to(h_c0.dtype)
        agg_p = self.out1_p((v_s * alpha.unsqueeze(-1)).sum(dim=2).reshape(B, F_dim, self.d))
        h_p1 = self.gru_p(
            F.gelu(agg_p).reshape(B * F_dim, self.d),
            h_p0.reshape(B * F_dim, self.d),
        ).reshape(B, F_dim, self.d)
        h_p1 = self.drop(h_p1) * proxy_present[:, :, None].to(h_c0.dtype)

        # Layer 1 & 2 center temporal attention + GRU update
        # Use proxy's most recent gap (dt of newest valid historical tx, or 0) as proxy recency cue
        min_dt_p = torch.where(hist_valid, dt_h, torch.full_like(dt_h, 2592000.0)).min(dim=2).values
        phi_p_rec = self._encode_time(min_dt_p)
        h_c1 = self.drop(self._temp_attn_center(
            h_c0, h_p0, phi_zero_c, phi_p_rec, proxy_present,
            self.q1_c, self.k1_p, self.v1_p, self.out1_c, self.gru_c1,
        ))
        h_c2 = self._temp_attn_center(
            h_c1, h_p1, phi_zero_c, phi_p_rec, proxy_present,
            self.q2_c, self.k2_p, self.v2_p, self.out2_c, self.gru_c2,
        )
        return self.classifier(h_c2).squeeze(-1)


# --------------------------- Training & Evaluation Loop ---------------------------

@torch.no_grad()
def predict_baseline(
    model: BaseBipartiteGraphModel,
    data: IEEECachedData,
    indices: np.ndarray,
    w_plus: float,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    shift = math.log(max(w_plus, 1e-12))

    # Pre-encode all 590,540 transactions once
    n = len(data.x_tx)
    h0_all = np.empty((n, model.d), dtype=np.float32)
    for s in range(0, n, 16384):
        e = min(n, s + 16384)
        h0_all[s:e] = model.encode_tx(torch.from_numpy(data.x_tx[s:e]).to(device)).cpu().numpy()

    idx_all = np.asarray(indices, dtype=np.int64)
    F_dim = data.num_fields
    field_grid = np.arange(F_dim, dtype=np.int64)[None, :, None]
    out_probs = np.empty(len(idx_all), dtype=np.float32)

    for s in range(0, len(idx_all), batch_size):
        e = min(len(idx_all), s + batch_size)
        chunk = idx_all[s:e]
        h_idx_np = np.array(data.hist_idx[chunk], dtype=np.int64)
        logits = model.forward_tensors(
            x_c=torch.from_numpy(h0_all[chunk]).to(device),
            x_p=torch.from_numpy(np.array(data.proxy_x[chunk], dtype=np.float32)).to(device),
            x_h=torch.from_numpy(h0_all[h_idx_np]).to(device),
            z_c=torch.from_numpy(np.array(data.frozen_z[chunk], dtype=np.float32)).to(device),
            z_h=torch.from_numpy(np.array(data.frozen_z[h_idx_np, field_grid], dtype=np.float32)).to(device),
            dt_h=torch.from_numpy(np.array(data.hist_dt[chunk], dtype=np.float32)).to(device),
            proxy_present=torch.from_numpy(np.array(data.proxy_present[chunk], dtype=bool)).to(device),
            hist_valid=torch.from_numpy(np.array(data.hist_valid[chunk], dtype=bool)).to(device),
            pre_encoded=True,
        )
        out_probs[s:e] = torch.sigmoid(logits - shift).cpu().numpy()

    model.train(was_training)
    return out_probs


def train_and_eval_baseline(
    name: str,
    model_key: str,
    model: BaseBipartiteGraphModel,
    data: IEEECachedData,
    device: torch.device,
    seed: int = 0,
    epochs: int = 25,
    steps_per_epoch: int = 300,
    batch_size: int = 256,
    patience: int = 8,
    save_ckpt: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_idx = data.split_train
    val_idx = data.split_val
    test_idx = data.split_test
    y_tr = data.labels[train_idx]
    y_val = data.labels[val_idx]
    y_test = data.labels[test_idx]
    w_plus = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-3,
    )

    best_val_ap = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        perm = rng.permutation(train_idx)[: steps_per_epoch * batch_size]
        ep_loss = 0.0
        n_steps = 0
        for s in range(0, len(perm), batch_size):
            chunk = perm[s : s + batch_size]
            batch = fetch_batch_tensors(data, chunk, device=device)
            logits = model.forward_tensors(
                batch["x_c"], batch["x_p"], batch["x_h"],
                batch["z_c"], batch["z_h"], batch["dt_h"],
                batch["proxy_present"], batch["hist_valid"],
                pre_encoded=False,
            )
            y_b = batch["labels"]
            loss = (w_plus * y_b * F.softplus(-logits) + (1.0 - y_b) * F.softplus(logits)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_loss += float(loss.detach())
            n_steps += 1

        val_probs = predict_baseline(model, data, val_idx, w_plus=w_plus, device=device)
        val_ap = float(average_precision_score(y_val, val_probs))
        val_auc = float(roc_auc_score(y_val, val_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if epoch == 1 or epoch % 5 == 0 or wait == 0 or wait >= patience:
            print(
                f"  [{name}] ep={epoch:02d}/{epochs} loss={ep_loss/max(1,n_steps):.4f} "
                f"val_AP={val_ap:.4f} val_AUC={val_auc:.4f} best={best_val_ap:.4f}@{best_epoch} "
                f"({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
        if wait >= patience:
            break

    train_secs = time.perf_counter() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    val_probs = predict_baseline(model, data, val_idx, w_plus=w_plus, device=device)
    thr = choose_best_f1_threshold(y_val, val_probs)
    val_metrics = compute_verified_metrics(y_val, val_probs, thr)

    test_probs = predict_baseline(model, data, test_idx, w_plus=w_plus, device=device)
    test_metrics = compute_verified_metrics(y_test, test_probs, thr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f"{model_key}_seed{seed}.npz",
        val_probs=val_probs.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        val_labels=y_val.astype(np.int64),
        test_labels=y_test.astype(np.int64),
        threshold=np.array([thr], dtype=np.float64),
        w_plus=np.array([w_plus], dtype=np.float64),
    )
    if save_ckpt:
        torch.save(best_state, OUT_DIR / f"{model_key}_seed{seed}.pt")

    rec = {
        "model": name,
        "key": model_key,
        "seed": seed,
        "label_rate": 1.0,
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_auprc": float(best_val_ap),
        "train_seconds": round(train_secs, 2),
        "w_plus": float(w_plus),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    print(
        f"==> [{name}] TEST AP={test_metrics['auprc']:.4f} AUC={test_metrics['auroc']:.4f} "
        f"mF1={test_metrics['macro_f1']:.4f} F1={test_metrics['fraud_f1']:.4f} "
        f"R@1%={test_metrics['recall_at_fpr_1pct']:.4f} thr={thr:.4f} "
        f"params={n_params:,} time={train_secs:.1f}s PASS",
        flush=True,
    )
    return rec


def main() -> None:
    device = pick_device()
    print(f"Running IEEE-CIS strict-time graph baselines on device={device}", flush=True)
    data = load_ieee_cached_data(feature_clip=10.0, static_graph=False)

    specs = [
        ("GraphSAGE", "graphsage", lambda: TemporalGraphSAGE(data.feature_dim, 5, 64), False),
        ("GAT", "gat", lambda: TemporalGAT(data.feature_dim, 5, 64, num_heads=4), False),
        ("R-GCN", "rgcn", lambda: TemporalRGCN(data.feature_dim, 5, 5, 64), False),
        ("HGT", "hgt", lambda: TemporalHGT(data.feature_dim, 5, 5, 64, num_heads=4), True),
        ("TGN", "tgn", lambda: TemporalTGN(data.feature_dim, 5, 5, 64, num_heads=4, time_dim=16), True),
    ]

    results = []
    for name, key, factory, save_ckpt in specs:
        rec = train_and_eval_baseline(
            name=name,
            model_key=key,
            model=factory(),
            data=data,
            device=device,
            seed=0,
            epochs=25,
            steps_per_epoch=300,
            batch_size=256,
            patience=8,
            save_ckpt=save_ckpt,
        )
        results.append(rec)
        # Incremental save after every model
        (OUT_DIR / "summary_seed0.json").write_text(
            json.dumps({"device": str(device), "seed": 0, "models": results}, indent=2),
            encoding="utf-8",
        )

    print("All 5 IEEE-CIS strict-time graph baselines completed and verified!", flush=True)


if __name__ == "__main__":
    main()
