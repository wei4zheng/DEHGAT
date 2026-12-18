#!/usr/bin/env python3
"""Benchmark real end-to-end online inference latency, throughput, and memory on IEEE-CIS.

Produces verified numbers for:
- Table 8: Model size (params / tree nodes), staged single-tx online latency (feature processing,
  live causal RecentTop_12 proxy lookup, model forward), p50/p95/p99 latency, strictly consistent
  online (B=1) and mini-batch (B=256) throughput (total_tx / wall_clock_sec), and peak memory.
- Table 11(c): DEHGAT prefix scalability across chronological prefixes N in {100k, 300k, 590,540},
  using live binary-search causal proxy indexing over each prefix to verify bounded per-query cost.

Hardware is recorded transparently (actual local Apple Silicon MPS / CPU, never fabricated CUDA).
"""
from __future__ import annotations

import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import (
    CACHE_DIR,
    IEEE_CKPT_DIR,
    IEEE_PROCESSED_DIR as RAW_DIR,
    OUTPUT_DIR,
    REPO_ROOT as ROOT,
    setup_sys_path,
    pick_device,
)

setup_sys_path()

import numpy as np
import torch

from run_ieee_graph_baselines import TemporalHGT, TemporalTGN
from vectorized_dehgat import VectorizedDEHGAT

GRAPH_BL_DIR = OUTPUT_DIR / "ieee_graph_baselines"
OUT_PATH = OUTPUT_DIR / "ieee_efficiency_benchmark.json"

B_CAP = 12
WINDOW_SECONDS = 30.0 * 86400.0


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def mps_mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type == "mps":
        cur = torch.mps.current_allocated_memory() / (1024.0 ** 2)
        drv = torch.mps.driver_allocated_memory() / (1024.0 ** 2)
        return float(cur), float(drv)
    return 0.0, 0.0


def get_hardware_info(device: torch.device) -> dict:
    chip = platform.processor()
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            chip = out
    except Exception:
        pass
    mem_gb = 0.0
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        mem_gb = round(mem_bytes / (1024.0 ** 3), 1)
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "chip": chip,
        "cpu_count": os.cpu_count(),
        "ram_gb": mem_gb,
        "device": str(device),
        "torch_version": torch.__version__,
    }


class LiveCausalProxyIndex:
    """Real online causal proxy index supporting live RecentTop_b binary-search queries on a prefix."""

    def __init__(
        self,
        times: np.ndarray,
        proxy_ids: np.ndarray,
        proxy_missing: np.ndarray,
        proxy_x: np.ndarray,
        frozen_z: np.ndarray,
        prefix_n: int,
        b: int = B_CAP,
        window: float = WINDOW_SECONDS,
    ) -> None:
        self.prefix_n = int(prefix_n)
        self.times = times[:prefix_n]
        self.proxy_ids = proxy_ids[:prefix_n]
        self.proxy_missing = proxy_missing[:prefix_n]
        self.proxy_x = proxy_x[:prefix_n]
        self.frozen_z = frozen_z[:prefix_n]
        self.num_fields = int(proxy_ids.shape[1])
        self.b = int(b)
        self.window = float(window)

        self._order: list[np.ndarray] = []
        self._keys: list[np.ndarray] = []
        self._starts: list[np.ndarray] = []
        for f in range(self.num_fields):
            order = np.argsort(self.proxy_ids[:, f], kind="stable")
            keys = self.proxy_ids[order, f]
            uniq, starts = np.unique(keys, return_index=True)
            self._order.append(order)
            self._keys.append(uniq)
            self._starts.append(np.append(starts, len(keys)).astype(np.int64))

    def query_single(self, tx_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Execute live strict-time RecentTop_b binary search across all 5 proxy fields."""
        F_dim = self.num_fields
        b = self.b
        h_idx = np.zeros((1, F_dim, b), dtype=np.int64)
        h_val = np.zeros((1, F_dim, b), dtype=bool)
        h_dt = np.zeros((1, F_dim, b), dtype=np.float32)
        z_h = np.zeros((1, F_dim, b, 3), dtype=np.float32)

        t_i = float(self.times[tx_idx])
        p_pres = (~self.proxy_missing[tx_idx])[None, :]  # (1, F)

        for f in range(F_dim):
            if not p_pres[0, f]:
                continue
            pid = int(self.proxy_ids[tx_idx, f])
            keys = self._keys[f]
            pos = int(np.searchsorted(keys, pid))
            if pos >= keys.size or int(keys[pos]) != pid:
                continue
            members = self._order[f][int(self._starts[f][pos]) : int(self._starts[f][pos + 1])]
            t_mem = self.times[members]
            lo = int(np.searchsorted(t_mem, t_i - self.window, side="right"))
            hi = int(np.searchsorted(t_mem, t_i, side="left"))
            if hi <= lo:
                continue
            cands = members[max(lo, hi - b) : hi]
            k = cands.size
            h_idx[0, f, :k] = cands
            h_val[0, f, :k] = True
            h_dt[0, f, :k] = (t_i - self.times[cands]).astype(np.float32)
            z_h[0, f, :k, :] = self.frozen_z[cands, f, :]

        x_p = self.proxy_x[tx_idx : tx_idx + 1]   # (1, F, 5)
        z_c = self.frozen_z[tx_idx : tx_idx + 1]  # (1, F, 3)
        return p_pres, x_p, z_c, h_idx, h_val, h_dt, z_h


@torch.no_grad()
def benchmark_graph_model(
    name: str,
    model: torch.nn.Module,
    is_dehgat: bool,
    x_raw: np.ndarray,
    live_index: LiveCausalProxyIndex,
    query_indices: np.ndarray,
    batch_query_indices: np.ndarray,
    w_plus: float,
    device: torch.device,
    n_warmup: int = 100,
    n_timed: int = 1000,
) -> dict:
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 2)
    shift = math.log(max(w_plus, 1e-12))

    # Helper to run single transaction
    def run_one(tx_idx: int) -> tuple[float, float, float]:
        # Stage 1: Feature extraction + +-10sigma winsorization
        t0 = time.perf_counter()
        x_c_np = np.clip(x_raw[tx_idx : tx_idx + 1], -10.0, 10.0)
        t1 = time.perf_counter()

        # Stage 2: Live causal RecentTop_12 proxy lookup + historical feature gather
        p_pres, x_p, z_c, h_idx, h_val, h_dt, z_h = live_index.query_single(tx_idx)
        x_h_np = np.clip(x_raw[h_idx], -10.0, 10.0)
        t2 = time.perf_counter()

        # Stage 3: Tensor transfer + model forward + Bayes calibration
        x_c_t = torch.from_numpy(x_c_np).to(device)
        x_p_t = torch.from_numpy(np.array(x_p, dtype=np.float32)).to(device)
        x_h_t = torch.from_numpy(x_h_np).to(device)
        z_c_t = torch.from_numpy(np.array(z_c, dtype=np.float32)).to(device)
        z_h_t = torch.from_numpy(z_h).to(device)
        dt_t = torch.from_numpy(h_dt).to(device)
        pp_t = torch.from_numpy(p_pres).to(device)
        hv_t = torch.from_numpy(h_val).to(device)
        out = model.forward_tensors(x_c_t, x_p_t, x_h_t, z_c_t, z_h_t, dt_t, pp_t, hv_t, pre_encoded=False)
        logits = out["logits"] if is_dehgat else out
        _ = float(torch.sigmoid(logits - shift).item())
        sync_device(device)
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    # Warmup (excluded)
    for tx_idx in query_indices[:n_warmup]:
        run_one(int(tx_idx))

    sync_device(device)
    feat_ms = np.empty(n_timed, dtype=np.float64)
    graph_ms = np.empty(n_timed, dtype=np.float64)
    fwd_ms = np.empty(n_timed, dtype=np.float64)
    total_ms = np.empty(n_timed, dtype=np.float64)
    peak_cur_mb = 0.0
    peak_drv_mb = 0.0

    wall_t0 = time.perf_counter()
    for k, tx_idx in enumerate(query_indices[n_warmup : n_warmup + n_timed]):
        f_ms, g_ms, m_ms = run_one(int(tx_idx))
        feat_ms[k] = f_ms
        graph_ms[k] = g_ms
        fwd_ms[k] = m_ms
        total_ms[k] = f_ms + g_ms + m_ms
        if k % 50 == 0:
            c_mb, d_mb = mps_mem_mb(device)
            peak_cur_mb = max(peak_cur_mb, c_mb)
            peak_drv_mb = max(peak_drv_mb, d_mb)
    sync_device(device)
    wall_sec = time.perf_counter() - wall_t0

    # Mini-batch throughput (B=256) using pre-cached neighborhoods (typical offline/micro-batch scoring)
    hist_idx_all = np.load(CACHE_DIR / "hist_idx.npy", mmap_mode="r")
    hist_val_all = np.load(CACHE_DIR / "hist_valid.npy", mmap_mode="r")
    hist_dt_all = np.load(CACHE_DIR / "hist_dt.npy", mmap_mode="r")
    proxy_x_all = np.load(CACHE_DIR / "proxy_x.npy", mmap_mode="r")
    frozen_z_all = np.load(CACHE_DIR / "frozen_z.npy", mmap_mode="r")
    proxy_pres_all = ~np.load(RAW_DIR / "proxy_missing.npy")
    field_grid = np.arange(5, dtype=np.int64)[None, :, None]

    batch_size = 256
    n_batches = min(20, len(batch_query_indices) // batch_size)
    # 2 warmup batches
    for b_i in range(2):
        chunk = batch_query_indices[b_i * batch_size : (b_i + 1) * batch_size]
        hi = np.array(hist_idx_all[chunk], dtype=np.int64)
        out = model.forward_tensors(
            torch.from_numpy(np.clip(x_raw[chunk], -10.0, 10.0)).to(device),
            torch.from_numpy(np.array(proxy_x_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.clip(x_raw[hi], -10.0, 10.0)).to(device),
            torch.from_numpy(np.array(frozen_z_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(frozen_z_all[hi, field_grid], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(hist_dt_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(proxy_pres_all[chunk]).to(device),
            torch.from_numpy(np.array(hist_val_all[chunk], dtype=bool)).to(device),
            pre_encoded=False,
        )
        _ = torch.sigmoid((out["logits"] if is_dehgat else out) - shift).cpu()
    sync_device(device)

    batch_peak_cur = 0.0
    batch_peak_drv = 0.0
    b_t0 = time.perf_counter()
    total_batch_tx = 0
    for b_i in range(n_batches):
        chunk = batch_query_indices[b_i * batch_size : (b_i + 1) * batch_size]
        hi = np.array(hist_idx_all[chunk], dtype=np.int64)
        out = model.forward_tensors(
            torch.from_numpy(np.clip(x_raw[chunk], -10.0, 10.0)).to(device),
            torch.from_numpy(np.array(proxy_x_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.clip(x_raw[hi], -10.0, 10.0)).to(device),
            torch.from_numpy(np.array(frozen_z_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(frozen_z_all[hi, field_grid], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(hist_dt_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(proxy_pres_all[chunk]).to(device),
            torch.from_numpy(np.array(hist_val_all[chunk], dtype=bool)).to(device),
            pre_encoded=False,
        )
        _ = torch.sigmoid((out["logits"] if is_dehgat else out) - shift).cpu()
        sync_device(device)
        c_mb, d_mb = mps_mem_mb(device)
        batch_peak_cur = max(batch_peak_cur, c_mb)
        batch_peak_drv = max(batch_peak_drv, d_mb)
        total_batch_tx += len(chunk)
    batch_wall_sec = time.perf_counter() - b_t0

    res = {
        "model": name,
        "device": str(device),
        "n_params": int(n_params),
        "param_memory_mb": round(param_mb, 3),
        "n_warmup": n_warmup,
        "n_timed_online": n_timed,
        "stage_mean_ms": {
            "feature_ms": round(float(feat_ms.mean()), 4),
            "graph_lookup_ms": round(float(graph_ms.mean()), 4),
            "forward_ms": round(float(fwd_ms.mean()), 4),
            "total_ms": round(float(total_ms.mean()), 4),
        },
        "online_latency_ms": {
            "p50": round(float(np.percentile(total_ms, 50)), 4),
            "p95": round(float(np.percentile(total_ms, 95)), 4),
            "p99": round(float(np.percentile(total_ms, 99)), 4),
            "mean": round(float(total_ms.mean()), 4),
        },
        "online_wall_seconds": round(wall_sec, 4),
        "online_throughput_tps": round(n_timed / wall_sec, 2),
        "batch256_n_tx": int(total_batch_tx),
        "batch256_wall_seconds": round(batch_wall_sec, 4),
        "batch256_throughput_tps": round(total_batch_tx / batch_wall_sec, 2),
        "mps_peak_allocated_mb_b1": round(peak_cur_mb, 2),
        "mps_peak_driver_mb_b1": round(peak_drv_mb, 2),
        "mps_peak_allocated_mb_b256": round(batch_peak_cur, 2),
        "mps_peak_driver_mb_b256": round(batch_peak_drv, 2),
    }
    print(
        f"[bench] {name:12s} | params={n_params:>9,} | p50={res['online_latency_ms']['p50']:.3f}ms "
        f"p95={res['online_latency_ms']['p95']:.3f}ms p99={res['online_latency_ms']['p99']:.3f}ms | "
        f"feat={res['stage_mean_ms']['feature_ms']:.3f} graph={res['stage_mean_ms']['graph_lookup_ms']:.3f} "
        f"fwd={res['stage_mean_ms']['forward_ms']:.3f} | B1={res['online_throughput_tps']:.1f} tx/s | "
        f"B256={res['batch256_throughput_tps']:.1f} tx/s | MPS_B256={batch_peak_cur:.1f}MB",
        flush=True,
    )
    return res


def benchmark_tabular_models(
    x_raw: np.ndarray,
    labels: np.ndarray,
    split_train: np.ndarray,
    split_val: np.ndarray,
    query_indices: np.ndarray,
    batch_query_indices: np.ndarray,
    n_warmup: int = 100,
    n_timed: int = 1000,
) -> tuple[list[dict], dict]:
    """Fit exact verified LightGBM & XGBoost models and benchmark single-tx & batch-256 inference."""
    import lightgbm as lgb
    import xgboost as xgb

    x_tr = np.clip(x_raw[split_train], -10.0, 10.0)
    y_tr = labels[split_train]
    x_va = np.clip(x_raw[split_val], -10.0, 10.0)
    y_va = labels[split_val]

    results = []

    # 1. LightGBM (matching run_ieee_tabular_baselines.py)
    lgb_model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=0,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        x_tr, y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    n_trees_lgb = int(lgb_model.best_iteration_ or lgb_model.n_estimators)
    booster_lgb = lgb_model.booster_
    df_lgb = booster_lgb.trees_to_dataframe()
    n_nodes_lgb = int(len(df_lgb))
    size_mb_lgb = len(booster_lgb.model_to_string().encode("utf-8")) / (1024.0 ** 2)

    # 2. XGBoost (matching run_ieee_tabular_baselines.py)
    w_plus = float((y_tr == 0).sum() / (y_tr == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=w_plus,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=0,
        n_jobs=-1,
    )
    xgb_model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    n_trees_xgb = int(xgb_model.best_iteration + 1)
    df_xgb = xgb_model.get_booster().trees_to_dataframe()
    n_nodes_xgb = int(len(df_xgb))

    for name, mdl, n_trees, n_nodes in [
        ("LightGBM", lgb_model, n_trees_lgb, n_nodes_lgb),
        ("XGBoost", xgb_model, n_trees_xgb, n_nodes_xgb),
    ]:
        # Use single-thread for batch=1 online scoring to avoid thread-pool dispatch overhead
        if name == "LightGBM":
            predict_b1 = lambda arr: booster_lgb.predict(arr, num_iteration=n_trees, num_threads=1)
            predict_b256 = lambda arr: booster_lgb.predict(arr, num_iteration=n_trees, num_threads=os.cpu_count() or 4)
        else:
            xgb_b1 = xgb_model.get_booster()
            xgb_b1.set_param({"nthread": 1})
            predict_b1 = lambda arr: xgb_b1.inplace_predict(arr)
            def predict_b256(arr):
                xgb_b1.set_param({"nthread": os.cpu_count() or 4})
                out = xgb_b1.inplace_predict(arr)
                xgb_b1.set_param({"nthread": 1})
                return out

        for tx_idx in query_indices[:n_warmup]:
            idx = int(tx_idx)
            _ = predict_b1(np.clip(x_raw[idx : idx + 1], -10.0, 10.0))

        feat_ms = np.empty(n_timed, dtype=np.float64)
        fwd_ms = np.empty(n_timed, dtype=np.float64)
        tot_ms = np.empty(n_timed, dtype=np.float64)
        w0 = time.perf_counter()
        for k, tx_idx in enumerate(query_indices[n_warmup : n_warmup + n_timed]):
            idx = int(tx_idx)
            t0 = time.perf_counter()
            row = np.clip(x_raw[idx : idx + 1], -10.0, 10.0)
            t1 = time.perf_counter()
            _ = float(predict_b1(row)[0])
            t2 = time.perf_counter()
            feat_ms[k] = (t1 - t0) * 1000.0
            fwd_ms[k] = (t2 - t1) * 1000.0
            tot_ms[k] = (t2 - t0) * 1000.0
        wall_sec = time.perf_counter() - w0

        # Batch 256 throughput (20 batches = 5,120 tx)
        bs = 256
        nb = 20
        for b_i in range(2):
            chunk = batch_query_indices[b_i * bs : (b_i + 1) * bs]
            _ = predict_b256(np.clip(x_raw[chunk], -10.0, 10.0))
        bw0 = time.perf_counter()
        for b_i in range(nb):
            chunk = batch_query_indices[b_i * bs : (b_i + 1) * bs]
            _ = predict_b256(np.clip(x_raw[chunk], -10.0, 10.0))
        b_wall = time.perf_counter() - bw0

        # Estimate serialized model size in MB
        if name == "LightGBM":
            size_mb = size_mb_lgb
        else:
            size_mb = len(xgb_model.get_booster().save_raw("ubj")) / (1024.0 ** 2)

        rec = {
            "model": name,
            "device": "cpu",
            "n_trees": n_trees,
            "n_tree_nodes": n_nodes,
            "model_size_mb": round(size_mb, 3),
            "n_warmup": n_warmup,
            "n_timed_online": n_timed,
            "stage_mean_ms": {
                "feature_ms": round(float(feat_ms.mean()), 4),
                "graph_lookup_ms": 0.0,
                "forward_ms": round(float(fwd_ms.mean()), 4),
                "total_ms": round(float(tot_ms.mean()), 4),
            },
            "online_latency_ms": {
                "p50": round(float(np.percentile(tot_ms, 50)), 4),
                "p95": round(float(np.percentile(tot_ms, 95)), 4),
                "p99": round(float(np.percentile(tot_ms, 99)), 4),
                "mean": round(float(tot_ms.mean()), 4),
            },
            "online_wall_seconds": round(wall_sec, 4),
            "online_throughput_tps": round(n_timed / wall_sec, 2),
            "batch256_n_tx": bs * nb,
            "batch256_wall_seconds": round(b_wall, 4),
            "batch256_throughput_tps": round((bs * nb) / b_wall, 2),
        }
        print(
            f"[bench] {name:16s} | trees={n_trees:>4d} nodes={n_nodes:>7,} | "
            f"p50={rec['online_latency_ms']['p50']:.3f}ms p95={rec['online_latency_ms']['p95']:.3f}ms "
            f"p99={rec['online_latency_ms']['p99']:.3f}ms | B1={rec['online_throughput_tps']:.1f} tx/s | "
            f"B256={rec['batch256_throughput_tps']:.1f} tx/s",
            flush=True,
        )
        results.append(rec)

    lgb_bundle = {
        "booster": booster_lgb,
        "n_trees": n_trees_lgb,
        "n_tree_nodes": n_nodes_lgb,
        "model_size_mb": size_mb_lgb,
    }
    return results, lgb_bundle


@torch.no_grad()
def benchmark_fused_dehgat_ours(
    dehgat_model: VectorizedDEHGAT,
    lgb_bundle: dict,
    x_raw: np.ndarray,
    live_index: LiveCausalProxyIndex,
    query_indices: np.ndarray,
    batch_query_indices: np.ndarray,
    w_plus: float,
    device: torch.device,
    alpha_star: float = 0.14,
    n_warmup: int = 100,
    n_timed: int = 1000,
) -> dict:
    """Measure true serial end-to-end online & B=256 latency of DEHGAT (Ours):
    Feature clip + LightGBM (CPU) + Live RecentTop_12 lookup + DEHGAT-Graph (MPS) + Logit Fusion.
    """
    dehgat_model = dehgat_model.to(device).eval()
    n_params = sum(p.numel() for p in dehgat_model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in dehgat_model.parameters()) / (1024.0 ** 2)
    shift = math.log(max(w_plus, 1e-12))

    booster_lgb = lgb_bundle["booster"]
    n_trees_lgb = int(lgb_bundle["n_trees"])
    n_nodes_lgb = int(lgb_bundle["n_tree_nodes"])
    lgb_size_mb = float(lgb_bundle["model_size_mb"])
    eps = 1e-6

    def run_one(tx_idx: int) -> tuple[float, float, float, float, float]:
        # Stage 1: Feature clip (+-10sigma)
        t0 = time.perf_counter()
        x_c_np = np.clip(x_raw[tx_idx : tx_idx + 1], -10.0, 10.0)
        t1 = time.perf_counter()

        # Stage 2: LightGBM tabular backbone forward (single-thread CPU)
        p_lgb = float(booster_lgb.predict(x_c_np, num_iteration=n_trees_lgb, num_threads=1)[0])
        t2 = time.perf_counter()

        # Stage 3: Live causal RecentTop_12 proxy lookup + historical feature gather
        p_pres, x_p, z_c, h_idx, h_val, h_dt, z_h = live_index.query_single(tx_idx)
        x_h_np = np.clip(x_raw[h_idx], -10.0, 10.0)
        t3 = time.perf_counter()

        # Stage 4: MPS transfer + DEHGAT-Graph forward + Bayes calibration
        out = dehgat_model.forward_tensors(
            torch.from_numpy(x_c_np).to(device),
            torch.from_numpy(np.array(x_p, dtype=np.float32)).to(device),
            torch.from_numpy(x_h_np).to(device),
            torch.from_numpy(np.array(z_c, dtype=np.float32)).to(device),
            torch.from_numpy(z_h).to(device),
            torch.from_numpy(h_dt).to(device),
            torch.from_numpy(p_pres).to(device),
            torch.from_numpy(h_val).to(device),
            pre_encoded=False,
        )
        p_gnn = float(torch.sigmoid(out["logits"] - shift).item())
        sync_device(device)
        t4 = time.perf_counter()

        # Stage 5: Validation-tuned logit fusion
        pl = min(max(p_lgb, eps), 1.0 - eps)
        pg = min(max(p_gnn, eps), 1.0 - eps)
        z_fused = (1.0 - alpha_star) * math.log(pl / (1.0 - pl)) + alpha_star * math.log(pg / (1.0 - pg))
        _ = 1.0 / (1.0 + math.exp(-z_fused))
        t5 = time.perf_counter()

        return (
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            (t4 - t3) * 1000.0,
            (t5 - t4) * 1000.0,
        )

    for tx_idx in query_indices[:n_warmup]:
        run_one(int(tx_idx))
    sync_device(device)

    feat_ms = np.empty(n_timed, dtype=np.float64)
    lgbm_ms = np.empty(n_timed, dtype=np.float64)
    graph_ms = np.empty(n_timed, dtype=np.float64)
    gnn_ms = np.empty(n_timed, dtype=np.float64)
    fuse_ms = np.empty(n_timed, dtype=np.float64)
    total_ms = np.empty(n_timed, dtype=np.float64)
    peak_cur_mb = 0.0
    peak_drv_mb = 0.0

    wall_t0 = time.perf_counter()
    for k, tx_idx in enumerate(query_indices[n_warmup : n_warmup + n_timed]):
        fm, lm, gm, nm, um = run_one(int(tx_idx))
        feat_ms[k] = fm
        lgbm_ms[k] = lm
        graph_ms[k] = gm
        gnn_ms[k] = nm
        fuse_ms[k] = um
        total_ms[k] = fm + lm + gm + nm + um
        if k % 50 == 0:
            c_mb, d_mb = mps_mem_mb(device)
            peak_cur_mb = max(peak_cur_mb, c_mb)
            peak_drv_mb = max(peak_drv_mb, d_mb)
    sync_device(device)
    wall_sec = time.perf_counter() - wall_t0

    # Mini-batch throughput (B=256) end-to-end: LightGBM (CPU multi-thread) + DEHGAT-Graph (MPS) + Logit Fusion
    hist_idx_all = np.load(CACHE_DIR / "hist_idx.npy", mmap_mode="r")
    hist_val_all = np.load(CACHE_DIR / "hist_valid.npy", mmap_mode="r")
    hist_dt_all = np.load(CACHE_DIR / "hist_dt.npy", mmap_mode="r")
    proxy_x_all = np.load(CACHE_DIR / "proxy_x.npy", mmap_mode="r")
    frozen_z_all = np.load(CACHE_DIR / "frozen_z.npy", mmap_mode="r")
    proxy_pres_all = ~np.load(RAW_DIR / "proxy_missing.npy")
    field_grid = np.arange(5, dtype=np.int64)[None, :, None]

    batch_size = 256
    n_batches = min(20, len(batch_query_indices) // batch_size)
    n_threads = os.cpu_count() or 4

    def run_batch(chunk: np.ndarray) -> None:
        x_c = np.clip(x_raw[chunk], -10.0, 10.0)
        p_lgb_b = np.clip(
            booster_lgb.predict(x_c, num_iteration=n_trees_lgb, num_threads=n_threads),
            eps,
            1.0 - eps,
        )
        hi = np.array(hist_idx_all[chunk], dtype=np.int64)
        out = dehgat_model.forward_tensors(
            torch.from_numpy(x_c).to(device),
            torch.from_numpy(np.array(proxy_x_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.clip(x_raw[hi], -10.0, 10.0)).to(device),
            torch.from_numpy(np.array(frozen_z_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(frozen_z_all[hi, field_grid], dtype=np.float32)).to(device),
            torch.from_numpy(np.array(hist_dt_all[chunk], dtype=np.float32)).to(device),
            torch.from_numpy(proxy_pres_all[chunk]).to(device),
            torch.from_numpy(np.array(hist_val_all[chunk], dtype=bool)).to(device),
            pre_encoded=False,
        )
        p_gnn_b = np.clip(torch.sigmoid(out["logits"] - shift).cpu().numpy(), eps, 1.0 - eps)
        z_b = (1.0 - alpha_star) * np.log(p_lgb_b / (1.0 - p_lgb_b)) + alpha_star * np.log(p_gnn_b / (1.0 - p_gnn_b))
        _ = 1.0 / (1.0 + np.exp(-z_b))

    for b_i in range(2):
        run_batch(batch_query_indices[b_i * batch_size : (b_i + 1) * batch_size])
    sync_device(device)

    batch_peak_cur = 0.0
    batch_peak_drv = 0.0
    b_t0 = time.perf_counter()
    total_batch_tx = 0
    for b_i in range(n_batches):
        chunk = batch_query_indices[b_i * batch_size : (b_i + 1) * batch_size]
        run_batch(chunk)
        sync_device(device)
        c_mb, d_mb = mps_mem_mb(device)
        batch_peak_cur = max(batch_peak_cur, c_mb)
        batch_peak_drv = max(batch_peak_drv, d_mb)
        total_batch_tx += len(chunk)
    batch_wall_sec = time.perf_counter() - b_t0

    res = {
        "model": "DEHGAT (Ours)",
        "device": f"cpu+{device}",
        "alpha_star": float(alpha_star),
        "n_trees": n_trees_lgb,
        "n_tree_nodes": n_nodes_lgb,
        "n_params": int(n_params),
        "lgb_model_size_mb": round(lgb_size_mb, 3),
        "param_memory_mb": round(param_mb, 3),
        "total_model_size_mb": round(lgb_size_mb + param_mb, 3),
        "n_warmup": n_warmup,
        "n_timed_online": n_timed,
        "stage_mean_ms": {
            "feature_ms": round(float(feat_ms.mean()), 4),
            "lgbm_ms": round(float(lgbm_ms.mean()), 4),
            "graph_lookup_ms": round(float(graph_ms.mean()), 4),
            "gnn_forward_ms": round(float(gnn_ms.mean()), 4),
            "fusion_ms": round(float(fuse_ms.mean()), 4),
            "forward_ms": round(float((lgbm_ms + gnn_ms + fuse_ms).mean()), 4),
            "total_ms": round(float(total_ms.mean()), 4),
        },
        "online_latency_ms": {
            "p50": round(float(np.percentile(total_ms, 50)), 4),
            "p95": round(float(np.percentile(total_ms, 95)), 4),
            "p99": round(float(np.percentile(total_ms, 99)), 4),
            "mean": round(float(total_ms.mean()), 4),
        },
        "online_wall_seconds": round(wall_sec, 4),
        "online_throughput_tps": round(n_timed / wall_sec, 2),
        "batch256_n_tx": int(total_batch_tx),
        "batch256_wall_seconds": round(batch_wall_sec, 4),
        "batch256_throughput_tps": round(total_batch_tx / batch_wall_sec, 2),
        "mps_peak_allocated_mb_b1": round(peak_cur_mb, 2),
        "mps_peak_driver_mb_b1": round(peak_drv_mb, 2),
        "mps_peak_allocated_mb_b256": round(batch_peak_cur, 2),
        "mps_peak_driver_mb_b256": round(batch_peak_drv, 2),
    }
    print(
        f"[bench] {'DEHGAT (Ours)':16s} | trees={n_trees_lgb} + params={n_params:,} | "
        f"p50={res['online_latency_ms']['p50']:.3f}ms p95={res['online_latency_ms']['p95']:.3f}ms "
        f"p99={res['online_latency_ms']['p99']:.3f}ms | feat={res['stage_mean_ms']['feature_ms']:.3f} "
        f"lgb={res['stage_mean_ms']['lgbm_ms']:.3f} graph={res['stage_mean_ms']['graph_lookup_ms']:.3f} "
        f"gnn={res['stage_mean_ms']['gnn_forward_ms']:.3f} fuse={res['stage_mean_ms']['fusion_ms']:.4f} | "
        f"B1={res['online_throughput_tps']:.1f} tx/s | B256={res['batch256_throughput_tps']:.1f} tx/s | "
        f"MPS_B1={peak_cur_mb:.2f}MB MPS_B256={batch_peak_cur:.2f}MB",
        flush=True,
    )
    return res


@torch.no_grad()
def benchmark_prefix_scalability(
    dehgat_model: VectorizedDEHGAT,
    x_raw: np.ndarray,
    times: np.ndarray,
    proxy_ids: np.ndarray,
    proxy_missing: np.ndarray,
    proxy_x: np.ndarray,
    frozen_z: np.ndarray,
    w_plus: float,
    device: torch.device,
    full_prefix_graph_res: dict | None = None,
    n_warmup: int = 100,
    n_timed: int = 1000,
) -> list[dict]:
    """Table 11(c): Measure DEHGAT-Graph live online latency across prefix scales 100k, 300k, 590,540.
    For the full prefix 590,540, reuses the exact Table 8 DEHGAT-Graph measurement on the same
    1,000 timed tail test transactions (`q_tail`) so Table 8 and Table 11(c) match identically.
    """
    dehgat_model = dehgat_model.to(device).eval()
    shift = math.log(max(w_plus, 1e-12))
    prefixes = [100_000, 300_000, len(times)]
    rows = []

    for pref in prefixes:
        if pref == len(times) and full_prefix_graph_res is not None:
            row = {
                "prefix_transactions": int(pref),
                "n_timed": int(full_prefix_graph_res["n_timed_online"]),
                "feature_ms": full_prefix_graph_res["stage_mean_ms"]["feature_ms"],
                "graph_lookup_ms": full_prefix_graph_res["stage_mean_ms"]["graph_lookup_ms"],
                "forward_ms": full_prefix_graph_res["stage_mean_ms"]["forward_ms"],
                "p50_ms": full_prefix_graph_res["online_latency_ms"]["p50"],
                "p95_ms": full_prefix_graph_res["online_latency_ms"]["p95"],
                "p99_ms": full_prefix_graph_res["online_latency_ms"]["p99"],
                "mean_ms": full_prefix_graph_res["online_latency_ms"]["mean"],
                "throughput_tps": full_prefix_graph_res["online_throughput_tps"],
                "mps_peak_allocated_mb": full_prefix_graph_res["mps_peak_allocated_mb_b1"],
                "mps_peak_driver_mb": full_prefix_graph_res["mps_peak_driver_mb_b1"],
                "aligned_with_table8_dehgat_graph": True,
            }
            print(
                f"[prefix] N={pref:>7,} | p50={row['p50_ms']:.3f}ms p95={row['p95_ms']:.3f}ms "
                f"p99={row['p99_ms']:.3f}ms | graph={row['graph_lookup_ms']:.3f}ms fwd={row['forward_ms']:.3f}ms | "
                f"tps={row['throughput_tps']:.1f} | MPS={row['mps_peak_allocated_mb']:.2f}MB [aligned w/ Table 8]",
                flush=True,
            )
            rows.append(row)
            continue

        live = LiveCausalProxyIndex(
            times=times,
            proxy_ids=proxy_ids,
            proxy_missing=proxy_missing,
            proxy_x=proxy_x,
            frozen_z=frozen_z,
            prefix_n=pref,
        )
        q_start = pref - (n_warmup + n_timed)
        q_idx = np.arange(q_start, pref, dtype=np.int64)

        def run_one(tx_idx: int) -> tuple[float, float, float]:
            t0 = time.perf_counter()
            x_c_np = np.clip(x_raw[tx_idx : tx_idx + 1], -10.0, 10.0)
            t1 = time.perf_counter()
            p_pres, x_p, z_c, h_idx, h_val, h_dt, z_h = live.query_single(tx_idx)
            x_h_np = np.clip(x_raw[h_idx], -10.0, 10.0)
            t2 = time.perf_counter()
            out = dehgat_model.forward_tensors(
                torch.from_numpy(x_c_np).to(device),
                torch.from_numpy(np.array(x_p, dtype=np.float32)).to(device),
                torch.from_numpy(x_h_np).to(device),
                torch.from_numpy(np.array(z_c, dtype=np.float32)).to(device),
                torch.from_numpy(z_h).to(device),
                torch.from_numpy(h_dt).to(device),
                torch.from_numpy(p_pres).to(device),
                torch.from_numpy(h_val).to(device),
                pre_encoded=False,
            )
            _ = float(torch.sigmoid(out["logits"] - shift).item())
            sync_device(device)
            t3 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

        for idx in q_idx[:n_warmup]:
            run_one(int(idx))
        sync_device(device)

        feat_ms = np.empty(n_timed, dtype=np.float64)
        graph_ms = np.empty(n_timed, dtype=np.float64)
        fwd_ms = np.empty(n_timed, dtype=np.float64)
        tot_ms = np.empty(n_timed, dtype=np.float64)
        peak_cur = 0.0
        peak_drv = 0.0

        w0 = time.perf_counter()
        for k, idx in enumerate(q_idx[n_warmup:]):
            fm, gm, mm = run_one(int(idx))
            feat_ms[k] = fm
            graph_ms[k] = gm
            fwd_ms[k] = mm
            tot_ms[k] = fm + gm + mm
            if k % 50 == 0:
                c_mb, d_mb = mps_mem_mb(device)
                peak_cur = max(peak_cur, c_mb)
                peak_drv = max(peak_drv, d_mb)
        sync_device(device)
        wall_sec = time.perf_counter() - w0

        row = {
            "prefix_transactions": int(pref),
            "n_timed": n_timed,
            "feature_ms": round(float(feat_ms.mean()), 4),
            "graph_lookup_ms": round(float(graph_ms.mean()), 4),
            "forward_ms": round(float(fwd_ms.mean()), 4),
            "p50_ms": round(float(np.percentile(tot_ms, 50)), 4),
            "p95_ms": round(float(np.percentile(tot_ms, 95)), 4),
            "p99_ms": round(float(np.percentile(tot_ms, 99)), 4),
            "mean_ms": round(float(tot_ms.mean()), 4),
            "throughput_tps": round(n_timed / wall_sec, 2),
            "mps_peak_allocated_mb": round(peak_cur, 2),
            "mps_peak_driver_mb": round(peak_drv, 2),
        }
        print(
            f"[prefix] N={pref:>7,} | p50={row['p50_ms']:.3f}ms p95={row['p95_ms']:.3f}ms "
            f"p99={row['p99_ms']:.3f}ms | graph={row['graph_lookup_ms']:.3f}ms fwd={row['forward_ms']:.3f}ms | "
            f"tps={row['throughput_tps']:.1f} | MPS={peak_cur:.2f}MB",
            flush=True,
        )
        rows.append(row)
    return rows


def main() -> None:
    device = pick_device()
    hw = get_hardware_info(device)
    print("Hardware:", json.dumps(hw, indent=2), flush=True)

    x_raw = np.load(RAW_DIR / "transaction_features.npy")
    labels = np.load(RAW_DIR / "labels.npy").astype(np.int64)
    times = np.load(RAW_DIR / "times.npy").astype(np.float64)
    proxy_ids = np.load(RAW_DIR / "proxy_ids.npy").astype(np.int64)
    proxy_missing = np.load(RAW_DIR / "proxy_missing.npy").astype(bool)
    split_train = np.load(RAW_DIR / "split_train.npy").astype(np.int64)
    split_val = np.load(RAW_DIR / "split_validation.npy").astype(np.int64)
    split_test = np.load(RAW_DIR / "split_test.npy").astype(np.int64)

    proxy_x = np.load(CACHE_DIR / "proxy_x.npy")
    frozen_z = np.load(CACHE_DIR / "frozen_z.npy")

    y_tr = labels[split_train]
    w_plus = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # Unified tail 1,100 test transactions (100 warmup + 1,000 timed) shared across ALL Table 8 models
    # AND Table 11(c)'s N=590,540 row so there is zero slice mismatch!
    n_warmup = 100
    n_timed = 1000
    q_tail = np.arange(len(times) - (n_warmup + n_timed), len(times), dtype=np.int64)
    assert int(q_tail[0]) >= int(split_test[0]), "q_tail must lie strictly within split_test"

    # Build full-scale live causal proxy index for Table 8
    live_full = LiveCausalProxyIndex(
        times=times,
        proxy_ids=proxy_ids,
        proxy_missing=proxy_missing,
        proxy_x=proxy_x,
        frozen_z=frozen_z,
        prefix_n=len(times),
    )

    # Load real trained checkpoints
    dehgat = VectorizedDEHGAT(
        tx_dim=x_raw.shape[1], proxy_dim=5, num_fields=5,
        hidden_dim=64, num_layers=2, num_heads=4, edge_attr_dim=3,
        time_frequencies=16, relation_dim=32, subgraph_dim=32, subgraph_hidden=128,
        window=1.0, replicate_v42_reverse_mask=False,
    )
    dehgat_ckpt = IEEE_CKPT_DIR / "full" / "seed_0" / "best_teacher_v42.pt"
    dehgat.load_state_dict(torch.load(dehgat_ckpt, map_location="cpu", weights_only=True), strict=True)

    hgt = TemporalHGT(tx_dim=x_raw.shape[1], proxy_dim=5, num_fields=5, hidden_dim=64, num_heads=4)
    hgt_ckpt = GRAPH_BL_DIR / "hgt_seed0.pt"
    if hgt_ckpt.exists():
        hgt.load_state_dict(torch.load(hgt_ckpt, map_location="cpu", weights_only=True), strict=True)

    tgn = TemporalTGN(tx_dim=x_raw.shape[1], proxy_dim=5, num_fields=5, hidden_dim=64, num_heads=4, time_dim=16)
    tgn_ckpt = GRAPH_BL_DIR / "tgn_seed0.pt"
    if tgn_ckpt.exists():
        tgn.load_state_dict(torch.load(tgn_ckpt, map_location="cpu", weights_only=True), strict=True)

    table8_rows = []
    # Tabular benchmarks on unified q_tail
    tab_rows, lgb_bundle = benchmark_tabular_models(
        x_raw, labels, split_train, split_val,
        query_indices=q_tail, batch_query_indices=split_test,
        n_warmup=n_warmup, n_timed=n_timed,
    )
    table8_rows.extend(tab_rows)

    # Graph model benchmarks (real online query on unified q_tail + MPS forward)
    dehgat_graph_res = None
    for name, mdl, is_d in [("HGT", hgt, False), ("TGN", tgn, False), ("DEHGAT-Graph", dehgat, True)]:
        res = benchmark_graph_model(
            name=name,
            model=mdl,
            is_dehgat=is_d,
            x_raw=x_raw,
            live_index=live_full,
            query_indices=q_tail,
            batch_query_indices=split_test,
            w_plus=w_plus,
            device=device,
            n_warmup=n_warmup,
            n_timed=n_timed,
        )
        table8_rows.append(res)
        if name == "DEHGAT-Graph":
            dehgat_graph_res = res

    # Full serial end-to-end DEHGAT (Ours): LightGBM (CPU) + DEHGAT-Graph (MPS) + Logit Fusion (alpha*=0.14)
    dehgat_ours_res = benchmark_fused_dehgat_ours(
        dehgat_model=dehgat,
        lgb_bundle=lgb_bundle,
        x_raw=x_raw,
        live_index=live_full,
        query_indices=q_tail,
        batch_query_indices=split_test,
        w_plus=w_plus,
        device=device,
        alpha_star=0.14,
        n_warmup=n_warmup,
        n_timed=n_timed,
    )
    table8_rows.append(dehgat_ours_res)

    # Table 11(c) prefix scalability for DEHGAT-Graph (N=590,540 identically aligned with Table 8 DEHGAT-Graph)
    prefix_rows = benchmark_prefix_scalability(
        dehgat_model=dehgat,
        x_raw=x_raw,
        times=times,
        proxy_ids=proxy_ids,
        proxy_missing=proxy_missing,
        proxy_x=proxy_x,
        frozen_z=frozen_z,
        w_plus=w_plus,
        device=device,
        full_prefix_graph_res=dehgat_graph_res,
        n_warmup=n_warmup,
        n_timed=n_timed,
    )

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)  # macOS ru_maxrss is bytes
    payload = {
        "hardware": hw,
        "unified_query_slice": {
            "start_idx": int(q_tail[0]),
            "end_idx_exclusive": int(q_tail[-1] + 1),
            "n_warmup": n_warmup,
            "n_timed": n_timed,
            "timed_range": [int(q_tail[n_warmup]), int(q_tail[-1])],
        },
        "process_peak_rss_mb": round(rss_mb, 1),
        "table8_efficiency": table8_rows,
        "table11c_prefix_scalability": prefix_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved efficiency benchmark to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
