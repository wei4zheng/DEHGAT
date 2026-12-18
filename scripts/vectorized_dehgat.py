#!/usr/bin/env python3
"""Mathematically equivalent, fully vectorized batched DEHGAT for IEEE-CIS (L=2, F=5, b=12).

Matches `src/static_dehgat/model_v42.py` (`DEHGATV42`) parameter-for-parameter (`state_dict` compatible),
while operating directly on dense padded `(B, F, b)` candidate tensors on MPS/CUDA/CPU for a
30x-50x speedup without Python per-node graph construction.

Supports exact component ablations required by Table 7:
- `ablate_relations`: tie parameters across all F fields (w/o Relation Types)
- `ablate_edge_attr`: zero out frozen edge attributes z_{jf} (w/o Edge Attributes)
- `ablate_time`: zero out time intervals delta_t (w/o Temporal Encoding)
- `ablate_proxy_summary`: zero out 5-dim proxy summary x_p (w/o Full-Window Summary)
- `static_graph`: load frozen-train static neighborhood cache with delta_t=0
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import CACHE_DIR, IEEE_PROCESSED_DIR as RAW_DIR, REPO_ROOT as ROOT, setup_sys_path, pick_device

setup_sys_path()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class IEEECachedData:
    x_tx: np.ndarray          # (N, 431) float32, already clipped to +-feature_clip
    labels: np.ndarray        # (N,) int64
    times: np.ndarray         # (N,) float64
    proxy_present: np.ndarray # (N, F) bool  (~proxy_missing)
    hist_idx: np.ndarray      # (N, F, b) int32
    hist_valid: np.ndarray    # (N, F, b) bool
    hist_dt: np.ndarray       # (N, F, b) float32
    proxy_x: np.ndarray       # (N, F, 5) float32
    frozen_z: np.ndarray      # (N, F, 3) float32
    split_train: np.ndarray
    split_val: np.ndarray
    split_test: np.ndarray

    @property
    def num_fields(self) -> int:
        return int(self.proxy_present.shape[1])

    @property
    def b(self) -> int:
        return int(self.hist_idx.shape[2])

    @property
    def feature_dim(self) -> int:
        return int(self.x_tx.shape[1])


def load_ieee_cached_data(
    feature_clip: float | None = 10.0,
    static_graph: bool = False,
    in_memory: bool = True,
    shared_x_tx: np.ndarray | None = None,
    cache_dir: Path | None = None,
) -> IEEECachedData:
    """Load processed IEEE-CIS arrays plus the candidate cache.

    ``cache_dir`` defaults to ``CACHE_DIR`` (b=12); pass the folder written by
    ``precompute_ieee_candidate_cache.py --b 50 --out-dir ...`` for the b=50 check.
    """
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    if shared_x_tx is not None:
        x_tx = shared_x_tx
    else:
        x_raw = np.load(RAW_DIR / "transaction_features.npy")
        x_tx = np.asarray(x_raw, dtype=np.float32)
        if feature_clip is not None:
            np.clip(x_tx, -float(feature_clip), float(feature_clip), out=x_tx)
    labels = np.load(RAW_DIR / "labels.npy").astype(np.int64)
    times = np.load(RAW_DIR / "times.npy").astype(np.float64)
    proxy_missing = np.load(RAW_DIR / "proxy_missing.npy").astype(bool)
    proxy_present = ~proxy_missing

    split_train = np.load(RAW_DIR / "split_train.npy").astype(np.int64)
    split_val = np.load(RAW_DIR / "split_validation.npy").astype(np.int64)
    split_test = np.load(RAW_DIR / "split_test.npy").astype(np.int64)

    mm = None if in_memory else "r"
    if static_graph:
        hist_idx = np.load(cache / "static_hist_idx.npy", mmap_mode=mm)
        hist_valid = np.load(cache / "static_hist_valid.npy", mmap_mode=mm)
        hist_dt = np.zeros(hist_idx.shape, dtype=np.float32)
        proxy_x = np.load(cache / "static_proxy_x.npy", mmap_mode=mm)
        frozen_z = np.load(cache / "static_frozen_z.npy", mmap_mode=mm)
    else:
        hist_idx = np.load(cache / "hist_idx.npy", mmap_mode=mm)
        hist_valid = np.load(cache / "hist_valid.npy", mmap_mode=mm)
        hist_dt = np.load(cache / "hist_dt.npy", mmap_mode=mm)
        proxy_x = np.load(cache / "proxy_x.npy", mmap_mode=mm)
        frozen_z = np.load(cache / "frozen_z.npy", mmap_mode=mm)

    return IEEECachedData(
        x_tx=x_tx,
        labels=labels,
        times=times,
        proxy_present=proxy_present,
        hist_idx=hist_idx,
        hist_valid=hist_valid,
        hist_dt=hist_dt,
        proxy_x=proxy_x,
        frozen_z=frozen_z,
        split_train=split_train,
        split_val=split_val,
        split_test=split_test,
    )


def make_nested_stratified_mask(
    split_train: np.ndarray,
    labels: np.ndarray,
    label_rate: float,
    seed: int = 0,
) -> np.ndarray:
    """Strictly nested stratified visible-label mask on train split (Section 3.6.3 / Table 5).

    Permutes class-0 and class-1 train indices once with `seed`, then selects the prefix of size
    `max(1, int(round(len(candidates) * label_rate)))`, guaranteeing:
        L_1% subset L_5% subset L_10% subset L_20% subset L_100%.
    """
    mask = np.zeros(len(labels), dtype=bool)
    if label_rate >= 1.0:
        mask[split_train] = True
        return mask
    rng = np.random.default_rng(seed)
    for cls in (0, 1):
        candidates = split_train[labels[split_train] == cls]
        perm = rng.permutation(candidates)
        count = max(1, int(round(len(candidates) * label_rate)))
        mask[perm[: min(count, len(candidates))]] = True
    return mask


class FixedTimeEncoderVec(nn.Module):
    """Exact mirror of model_v42.FixedTimeEncoder (same frequencies, see time_frequencies)."""

    def __init__(self, num_frequencies: int = 16, window: float = 1.0, mode: str | None = None) -> None:
        super().__init__()
        from static_dehgat.model_v42 import time_frequencies

        self.num_frequencies = int(num_frequencies)
        self.window = float(window)
        omega = time_frequencies(self.num_frequencies, self.window, mode)
        self.register_buffer("omega", omega.float())

    @property
    def output_dim(self) -> int:
        return 2 * self.num_frequencies

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        orig_shape = delta_t.shape
        flat = delta_t.reshape(-1)
        if flat.device.type == "mps":
            delta = flat.clamp_min(0.0).unsqueeze(-1)
            omega = self.omega
        else:
            delta = flat.to(torch.float64).clamp_min(0.0).unsqueeze(-1)
            omega = self.omega.to(torch.float64)
        phase = delta * omega.unsqueeze(0)
        out = torch.stack([torch.cos(phase), torch.sin(phase)], dim=-1).reshape(
            *orig_shape, 2 * self.num_frequencies
        )
        return out.to(delta_t.dtype)


class VectorizedV42Layer(nn.Module):
    """Exact state_dict mirror of model_v42.V42Layer with dense batched forward."""

    def __init__(
        self,
        hidden_dim: int,
        num_fields: int,
        num_heads: int,
        edge_attr_dim: int,
        time_dim: int,
        score_dim: int,
        relation_dim: int,
        negative_slope: float = 0.2,
        share_relations: bool = False,
    ) -> None:
        super().__init__()
        self.d = hidden_dim
        self.F = num_fields
        self.K = num_heads
        self.dh = hidden_dim // num_heads
        self.de = score_dim
        self.dt = score_dim
        self.da = relation_dim
        self.slope = negative_slope
        self.share_relations = bool(share_relations)
        concat_dim = 2 * self.dh + self.de + self.dt

        f_param = 1 if self.share_relations else self.F
        self.W_tr = nn.Parameter(torch.empty(self.K, self.dh, hidden_dim))
        self.W_p = nn.Parameter(torch.empty(f_param, self.K, self.dh, hidden_dim))
        self.P = nn.Parameter(torch.empty(f_param, self.K, self.de, edge_attr_dim))
        self.T = nn.Parameter(torch.empty(self.K, self.dt, time_dim))
        self.a = nn.Parameter(torch.empty(f_param, self.K, concat_dim))

        self.M_fwd = nn.Parameter(torch.empty(f_param, self.K, self.dh, hidden_dim))
        self.B_fwd = nn.Parameter(torch.empty(f_param, self.K, self.dh, edge_attr_dim))
        self.W_O = nn.Parameter(torch.empty(f_param, self.d, self.d))

        self.M_rev = nn.Parameter(torch.empty(f_param, self.d, self.d))
        self.B_rev = nn.Parameter(torch.empty(f_param, self.d, edge_attr_dim))

        self.U = nn.Parameter(torch.empty(f_param, self.da, self.d))
        self.V = nn.Parameter(torch.empty(self.da, self.d))
        self.q_rel = nn.Parameter(torch.empty(self.da))

        self.norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.gamma = nn.Parameter(torch.full((hidden_dim,), 0.01))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for tensor in (
            self.W_tr, self.W_p, self.P, self.T, self.M_fwd, self.B_fwd,
            self.W_O, self.M_rev, self.B_rev, self.U, self.V,
        ):
            nn.init.xavier_uniform_(tensor)
        bound = 1.0 / math.sqrt(self.a.shape[-1])
        nn.init.uniform_(self.a, -bound, bound)
        bound_q = 1.0 / math.sqrt(self.da)
        nn.init.uniform_(self.q_rel, -bound_q, bound_q)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)
        nn.init.constant_(self.gamma, 0.01)

    def _expand_f(self, p: torch.Tensor) -> torch.Tensor:
        if not self.share_relations:
            return p
        return p.expand(self.F, *p.shape[1:])

    def forward_proxy_and_center(
        self,
        h_c: torch.Tensor,          # (B, d)
        h_p: torch.Tensor,          # (B, F, d)
        h_h: torch.Tensor | None,   # (B, F, b, d) or None if skip_proxy_update
        z_c: torch.Tensor,          # (B, F, 3)
        z_h: torch.Tensor | None,   # (B, F, b, 3)
        psi_c: torch.Tensor | None, # (B, F, time_dim)
        psi_h: torch.Tensor | None, # (B, F, b, time_dim)
        proxy_present: torch.Tensor,# (B, F) bool
        hist_valid: torch.Tensor | None, # (B, F, b) bool
        update_proxy: bool = True,
        replicate_v42_reverse_mask: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, F_dim, _ = h_p.shape
        ht_c = self.norm(h_c)
        ht_p = self.norm(h_p)

        W_p = self._expand_f(self.W_p)
        P = self._expand_f(self.P)
        a = self._expand_f(self.a)
        M_fwd = self._expand_f(self.M_fwd)
        B_fwd = self._expand_f(self.B_fwd)
        W_O = self._expand_f(self.W_O)
        M_rev = self._expand_f(self.M_rev)
        B_rev = self._expand_f(self.B_rev)
        U = self._expand_f(self.U)

        # ---- 1. Forward Attention: Transaction -> Proxy (Eqs. 16-19) ----
        if update_proxy:
            assert h_h is not None and z_h is not None and psi_c is not None and psi_h is not None and hist_valid is not None
            ht_h = self.norm(h_h)
            # Concatenate center slot 0 + b historical slots -> M = 1 + b
            ht_src = torch.cat([ht_c[:, None, None, :].expand(B, F_dim, 1, self.d), ht_h], dim=2)
            z_src = torch.cat([z_c[:, :, None, :], z_h], dim=2)
            psi_src = torch.cat([psi_c[:, :, None, :], psi_h], dim=2)
            valid_src = torch.cat(
                [proxy_present[:, :, None], hist_valid & proxy_present[:, :, None]], dim=2
            )

            # Split attention vector a along concat [w_src, w_dst, pz, tpsi]
            d1 = self.dh
            d2 = 2 * self.dh
            d3 = d2 + self.de
            a_src = a[:, :, :d1]        # (F, K, dh)
            a_dst = a[:, :, d1:d2]      # (F, K, dh)
            a_z = a[:, :, d2:d3]        # (F, K, de)
            a_t = a[:, :, d3:]          # (F, K, dt)

            w_src = torch.einsum("bfmd,kod->bfmko", ht_src, self.W_tr)
            w_dst = torch.einsum("bfd,fkod->bfko", ht_p, W_p)
            pz = torch.einsum("bfme,fkoe->bfmko", z_src, P)
            tpsi = torch.einsum("bfmt,kot->bfmko", psi_src, self.T)

            score = (
                torch.einsum("bfmko,fko->bfmk", w_src, a_src)
                + torch.einsum("bfko,fko->bfk", w_dst, a_dst)[:, :, None, :]
                + torch.einsum("bfmko,fko->bfmk", pz, a_z)
                + torch.einsum("bfmko,fko->bfmk", tpsi, a_t)
            )
            score = F.leaky_relu(score, negative_slope=self.slope)
            score = score.masked_fill(~valid_src[:, :, :, None], -float("inf"))
            # Avoid NaN for absent proxies where all slots are -inf
            score = score.masked_fill(~proxy_present[:, :, None, None], 0.0)
            alpha = torch.softmax(score, dim=2)
            alpha = alpha * valid_src[:, :, :, None].to(h_c.dtype)

            node_msg = torch.einsum("bfmd,fkod->bfmko", ht_src, M_fwd)
            edge_msg = torch.einsum("bfme,fkoe->bfmko", z_src, B_fwd)
            agg = ((node_msg + edge_msg) * alpha.unsqueeze(-1)).sum(dim=2).reshape(B, F_dim, self.d)
            proxy_msg = torch.einsum("bfd,fod->bfo", agg, W_O)
            gate_p = proxy_present.to(h_c.dtype).unsqueeze(-1)
            h_p_out = h_p + gate_p * self.gamma * F.gelu(proxy_msg)
        else:
            h_p_out = h_p

        # ---- 2. Reverse Direct Message: Proxy -> Center (Eqs. 20-22) ----
        rev = (
            torch.einsum("bfd,fod->bfo", ht_p, M_rev)
            + torch.einsum("bfe,foe->bfo", z_c, B_rev)
        )
        rev = rev * proxy_present.to(h_c.dtype).unsqueeze(-1)

        if replicate_v42_reverse_mask:
            # Replicate model_v42.py line 213 batch-level field flag for bit-exact v42 verification
            has_rev = proxy_present.any(dim=0, keepdim=True).expand_as(proxy_present)
        else:
            has_rev = proxy_present

        context = torch.tanh(
            torch.einsum("bfd,fad->bfa", rev, U)
            + torch.einsum("bd,ad->ba", ht_c, self.V)[:, None, :]
        )
        rel_score = torch.einsum("bfa,a->bf", context, self.q_rel)
        rel_score = rel_score.masked_fill(~has_rev, -float("inf"))
        empty = ~has_rev.any(dim=1)
        rel_score = rel_score.masked_fill(empty[:, None], 0.0)
        beta = torch.softmax(rel_score, dim=1)
        beta = beta.masked_fill(~has_rev, 0.0)
        tx_msg = (beta.unsqueeze(-1) * rev).sum(dim=1)
        gate_c = proxy_present.any(dim=1).to(h_c.dtype).unsqueeze(-1)
        h_c_out = h_c + gate_c * self.gamma * F.gelu(tx_msg)
        return h_c_out, h_p_out


class VectorizedV42Encoder(nn.Module):
    """Exact state_dict mirror of model_v42.V42Encoder."""

    def __init__(self, input_dims: dict[int, int], hidden_dim: int) -> None:
        super().__init__()
        self.input_dims = dict(input_dims)
        self.projections = nn.ModuleDict(
            {str(k): nn.Linear(v, hidden_dim) for k, v in input_dims.items()}
        )
        for module in self.projections.values():
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def encode_tx(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.projections["0"](x))

    def encode_proxy(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.projections["1"](x))


class VectorizedDEHGAT(nn.Module):
    """Fast vectorized 2-layer DEHGAT (exact state_dict match with DEHGATV42)."""

    def __init__(
        self,
        tx_dim: int = 431,
        proxy_dim: int = 5,
        num_fields: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        edge_attr_dim: int = 3,
        time_frequencies: int = 16,
        relation_dim: int = 32,
        subgraph_dim: int = 32,
        subgraph_hidden: int = 128,
        negative_slope: float = 0.2,
        window: float = 1.0,
        share_relations: bool = False,
        ablate_edge_attr: bool = False,
        ablate_time: bool = False,
        ablate_proxy_summary: bool = False,
        replicate_v42_reverse_mask: bool = False,
    ) -> None:
        super().__init__()
        assert num_layers == 2, "VectorizedDEHGAT is specialized for L=2."
        self.d = hidden_dim
        self.num_fields = num_fields
        self.num_layers = num_layers
        self.ablate_edge_attr = bool(ablate_edge_attr)
        self.ablate_time = bool(ablate_time)
        self.ablate_proxy_summary = bool(ablate_proxy_summary)
        self.replicate_v42_reverse_mask = bool(replicate_v42_reverse_mask)

        self.time_encoder = FixedTimeEncoderVec(time_frequencies, window=window)
        self.encoder = VectorizedV42Encoder({0: tx_dim, 1: proxy_dim}, hidden_dim)
        self.layers = nn.ModuleList(
            [
                VectorizedV42Layer(
                    hidden_dim=hidden_dim,
                    num_fields=num_fields,
                    num_heads=num_heads,
                    edge_attr_dim=edge_attr_dim,
                    time_dim=self.time_encoder.output_dim,
                    score_dim=hidden_dim // num_heads,
                    relation_dim=relation_dim,
                    negative_slope=negative_slope,
                    share_relations=share_relations,
                )
                for _ in range(num_layers)
            ]
        )
        self.subgraph_projector = nn.Sequential(
            nn.Linear(2 * hidden_dim, subgraph_hidden),
            nn.GELU(),
            nn.Linear(subgraph_hidden, subgraph_dim),
        )
        nn.init.xavier_uniform_(self.subgraph_projector[0].weight)
        nn.init.zeros_(self.subgraph_projector[0].bias)
        nn.init.xavier_uniform_(self.subgraph_projector[2].weight)
        nn.init.zeros_(self.subgraph_projector[2].bias)
        self.classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward_tensors(
        self,
        x_c: torch.Tensor,           # (B, tx_dim) or pre-encoded h_c0 (B, d) if pre_encoded=True
        x_p: torch.Tensor,           # (B, F, 5)
        x_h: torch.Tensor,           # (B, F, b, tx_dim) or pre-encoded h_h0 (B, F, b, d)
        z_c: torch.Tensor,           # (B, F, 3)
        z_h: torch.Tensor,           # (B, F, b, 3)
        dt_h: torch.Tensor,          # (B, F, b)
        proxy_present: torch.Tensor, # (B, F) bool
        hist_valid: torch.Tensor,    # (B, F, b) bool
        pre_encoded: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self.ablate_proxy_summary:
            x_p = torch.zeros_like(x_p)
        if self.ablate_edge_attr:
            z_c = torch.zeros_like(z_c)
            z_h = torch.zeros_like(z_h)
        if self.ablate_time:
            dt_h = torch.zeros_like(dt_h)

        h_c0 = x_c if pre_encoded else self.encoder.encode_tx(x_c)
        h_h0 = x_h if pre_encoded else self.encoder.encode_tx(x_h)
        h_p0 = self.encoder.encode_proxy(x_p)

        dt_c = torch.zeros(h_p0.shape[:2], dtype=dt_h.dtype, device=dt_h.device)
        psi_c = self.time_encoder(dt_c)
        psi_h = self.time_encoder(dt_h)

        # Layer 1: update both proxy (needed for Layer 2 & context readout) and center
        h_c1, h_p1 = self.layers[0].forward_proxy_and_center(
            h_c=h_c0,
            h_p=h_p0,
            h_h=h_h0,
            z_c=z_c,
            z_h=z_h,
            psi_c=psi_c,
            psi_h=psi_h,
            proxy_present=proxy_present,
            hist_valid=hist_valid,
            update_proxy=True,
            replicate_v42_reverse_mask=self.replicate_v42_reverse_mask,
        )

        # Layer 2: only center update enters readout (h_p^(2) is dead branch per Section 3.3.3)
        h_c2, _ = self.layers[1].forward_proxy_and_center(
            h_c=h_c1,
            h_p=h_p1,
            h_h=None,
            z_c=z_c,
            z_h=None,
            psi_c=None,
            psi_h=None,
            proxy_present=proxy_present,
            hist_valid=None,
            update_proxy=False,
            replicate_v42_reverse_mask=self.replicate_v42_reverse_mask,
        )

        logits = self.classifier(h_c2).squeeze(-1)
        p_flag = proxy_present.to(h_c2.dtype)
        context = (h_p1 * p_flag.unsqueeze(-1)).sum(dim=1) / p_flag.sum(dim=1, keepdim=True).clamp_min(1.0)
        raw_proj = self.subgraph_projector(torch.cat([h_c2, context], dim=-1))
        unit_proj = raw_proj / raw_proj.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return {
            "logits": logits,
            "raw_projection": raw_proj,
            "unit_projection": unit_proj,
            "center_emb": h_c2,
            "context_emb": context,
        }


def fetch_batch_tensors(
    data: IEEECachedData,
    indices: np.ndarray,
    device: torch.device,
    edge_drop: float = 0.0,
    feature_mask: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    idx = np.asarray(indices, dtype=np.int64)
    B = len(idx)
    F_dim = data.num_fields

    x_c_np = data.x_tx[idx]  # (B, 431)
    x_p_np = np.array(data.proxy_x[idx], dtype=np.float32)  # (B, F, 5)
    z_c_np = np.array(data.frozen_z[idx], dtype=np.float32)  # (B, F, 3)
    p_pres_np = np.array(data.proxy_present[idx], dtype=bool)  # (B, F)

    h_idx_np = np.array(data.hist_idx[idx], dtype=np.int64)  # (B, F, b)
    h_val_np = np.array(data.hist_valid[idx], dtype=bool)    # (B, F, b)
    h_dt_np = np.array(data.hist_dt[idx], dtype=np.float32)  # (B, F, b)

    # Gather z_h[b_i, f, k] = frozen_z[h_idx[b_i, f, k], f, :]
    field_grid = np.arange(F_dim, dtype=np.int64)[None, :, None]
    z_h_np = np.array(data.frozen_z[h_idx_np, field_grid], dtype=np.float32)  # (B, F, b, 3)
    x_h_np = data.x_tx[h_idx_np]  # (B, F, b, 431)

    x_c = torch.from_numpy(x_c_np).to(device)
    x_p = torch.from_numpy(x_p_np).to(device)
    z_c = torch.from_numpy(z_c_np).to(device)
    p_pres = torch.from_numpy(p_pres_np).to(device)
    h_val = torch.from_numpy(h_val_np).to(device)
    h_dt = torch.from_numpy(h_dt_np).to(device)
    z_h = torch.from_numpy(z_h_np).to(device)
    x_h = torch.from_numpy(x_h_np).to(device)
    y = torch.from_numpy(data.labels[idx].astype(np.float32)).to(device)

    if edge_drop > 0.0:
        keep_edge = torch.rand(h_val.shape, device=device) >= edge_drop
        h_val = h_val & keep_edge
    if feature_mask > 0.0:
        # Mask ONLY non-target historical transaction coordinates (Section 3.2.2)
        keep_feat = (torch.rand(x_h.shape, device=device) >= feature_mask).to(x_h.dtype)
        x_h = x_h * keep_feat

    return {
        "x_c": x_c,
        "x_p": x_p,
        "x_h": x_h,
        "z_c": z_c,
        "z_h": z_h,
        "dt_h": h_dt,
        "proxy_present": p_pres,
        "hist_valid": h_val,
        "labels": y,
    }


@torch.no_grad()
def fast_predict_dehgat(
    model: VectorizedDEHGAT,
    data: IEEECachedData,
    indices: np.ndarray,
    w_plus: float,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Ultra-fast exact inference by pre-encoding h_tx^(0) once for all transactions."""
    was_training = model.training
    model.eval()
    shift = math.log(max(w_plus, 1e-12))

    # Pre-encode all 590,540 transactions once on device in chunks -> (N, d) on CPU
    n = len(data.x_tx)
    d = model.d
    h0_all = np.empty((n, d), dtype=np.float32)
    enc_chunk = 16384
    for s in range(0, n, enc_chunk):
        e = min(n, s + enc_chunk)
        xt = torch.from_numpy(data.x_tx[s:e]).to(device)
        h0_all[s:e] = model.encoder.encode_tx(xt).cpu().numpy()

    idx_all = np.asarray(indices, dtype=np.int64)
    F_dim = data.num_fields
    field_grid = np.arange(F_dim, dtype=np.int64)[None, :, None]
    out_probs = np.empty(len(idx_all), dtype=np.float32)

    for s in range(0, len(idx_all), batch_size):
        e = min(len(idx_all), s + batch_size)
        chunk = idx_all[s:e]
        h_idx_np = np.array(data.hist_idx[chunk], dtype=np.int64)

        h_c0 = torch.from_numpy(h0_all[chunk]).to(device)
        h_h0 = torch.from_numpy(h0_all[h_idx_np]).to(device)
        x_p = torch.from_numpy(np.array(data.proxy_x[chunk], dtype=np.float32)).to(device)
        z_c = torch.from_numpy(np.array(data.frozen_z[chunk], dtype=np.float32)).to(device)
        z_h = torch.from_numpy(np.array(data.frozen_z[h_idx_np, field_grid], dtype=np.float32)).to(device)
        dt_h = torch.from_numpy(np.array(data.hist_dt[chunk], dtype=np.float32)).to(device)
        p_pres = torch.from_numpy(np.array(data.proxy_present[chunk], dtype=bool)).to(device)
        h_val = torch.from_numpy(np.array(data.hist_valid[chunk], dtype=bool)).to(device)

        out = model.forward_tensors(
            x_c=h_c0,
            x_p=x_p,
            x_h=h_h0,
            z_c=z_c,
            z_h=z_h,
            dt_h=dt_h,
            proxy_present=p_pres,
            hist_valid=h_val,
            pre_encoded=True,
        )
        probs = torch.sigmoid(out["logits"] - shift).cpu().numpy()
        out_probs[s:e] = probs

    model.train(was_training)
    return out_probs


def verify_equivalence() -> None:
    """Check that VectorizedDEHGAT reproduces the exported test scores of the main checkpoint.

    Run ``train_v42.py --config configs/ieee_cis.yaml --label-rate 1.0`` and
    ``export_ieee_dehgat_scores.py --check-builder`` first.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    from paths import IEEE_CKPT_DIR, ieee_score_file

    ckpt_path = IEEE_CKPT_DIR / "full" / "seed_0" / "best_teacher_v42.pt"
    ref_scores_path = ieee_score_file("b12c10", "test_scores_builder")

    device = pick_device()
    data = load_ieee_cached_data(feature_clip=10.0, static_graph=False)
    ref_scores = np.load(ref_scores_path)
    y_test = data.labels[data.split_test]

    # Exact w_plus on 100% train split
    y_tr = data.labels[data.split_train]
    w_plus = float((y_tr == 0).sum() / (y_tr == 1).sum())

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for mode_name, rep_mask in [("v42_compat_mask", True), ("strict_per_node_mask", False)]:
        model = VectorizedDEHGAT(
            tx_dim=data.feature_dim,
            proxy_dim=5,
            num_fields=5,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            edge_attr_dim=3,
            time_frequencies=16,
            relation_dim=32,
            subgraph_dim=32,
            subgraph_hidden=128,
            window=1.0,
            replicate_v42_reverse_mask=rep_mask,
        ).to(device)
        model.load_state_dict(sd, strict=True)
        t0 = time.perf_counter()
        probs = fast_predict_dehgat(model, data, data.split_test, w_plus=w_plus, device=device, batch_size=1024)
        elapsed = time.perf_counter() - t0
        ap = float(average_precision_score(y_test, probs))
        auc = float(roc_auc_score(y_test, probs))
        ref_ap = float(average_precision_score(y_test, ref_scores))
        ref_auc = float(roc_auc_score(y_test, ref_scores))
        max_diff = float(np.max(np.abs(probs - ref_scores)))
        mean_diff = float(np.mean(np.abs(probs - ref_scores)))
        print(
            f"[{mode_name}] time={elapsed:.2f}s | AP={ap:.6f} (ref={ref_ap:.6f}, d={ap-ref_ap:+.2e}) | "
            f"AUC={auc:.6f} (ref={ref_auc:.6f}, d={auc-ref_auc:+.2e}) | "
            f"max_abs_diff={max_diff:.2e} | mean_abs_diff={mean_diff:.2e}"
        )
        if rep_mask:
            assert abs(ap - ref_ap) < 1e-4, f"AP mismatch: {ap} vs {ref_ap}"
            assert max_diff < 1e-3, f"Score mismatch: {max_diff}"


if __name__ == "__main__":
    verify_equivalence()
