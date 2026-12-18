#!/usr/bin/env python3
"""Precompute exact strict-time (b=12, T_w=30d) and frozen-train static candidate caches for IEEE-CIS.

Matches `src/static_dehgat/graph_v42_ieee.py` (V42TemporalGraphBuilder) bit-for-bit on:
- Window (t_i - T_w, t_i): strict lower bound, strict upper bound (same-timestamp invisible, Eq. 7)
- RecentTop_b: most recent b strictly earlier events ordered by (time, id) ascending, taking tail(b)
- Missing proxy group: if proxy_missing[i, f] is True, no proxy node and no historical edges (Eq. 3)
- Proxy features (Eq. 6): [log1p(c_sel), log1p(c_omit), mean_amount, log1p(gap/1.0), absent]
- Frozen edge attributes (Eq. 5): [log1p(c_total), log1p(gap/1.0), absent]

Also builds a strictly leakage-free Static Graph cache (for the Static Graph ablation):
- Only training-split transactions (index < train_end) populate the proxy index.
- Proxy statistics are frozen at training end (no val/test events enter proxy history or stats).
- For any node i (train, val, or test), historical edges are taken from the static training proxy
  neighborhood (strictly excluding self, up to b=12 most recent training transactions of that proxy),
  with delta_t = 0.0 (no temporal encoding or online graph updates).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import CACHE_DIR as OUT_DIR, IEEE_PROCESSED_DIR as RAW_DIR, REPO_ROOT as ROOT, setup_sys_path

setup_sys_path()

import numpy as np

B_CAP = 12
WINDOW_SECONDS = 30.0 * 86400.0  # 2,592,000.0
DELTA0 = 1.0


def build_dynamic_cache(
    times: np.ndarray,
    amount_log: np.ndarray,
    proxy_ids: np.ndarray,
    proxy_missing: np.ndarray,
    b: int = B_CAP,
    window: float = WINDOW_SECONDS,
) -> dict[str, np.ndarray]:
    n, num_fields = proxy_ids.shape
    hist_idx = np.zeros((n, num_fields, b), dtype=np.int32)
    hist_valid = np.zeros((n, num_fields, b), dtype=bool)
    hist_dt = np.zeros((n, num_fields, b), dtype=np.float32)
    count = np.zeros((n, num_fields), dtype=np.int32)
    proxy_x = np.zeros((n, num_fields, 5), dtype=np.float32)
    frozen_z = np.zeros((n, num_fields, 3), dtype=np.float32)

    for field in range(num_fields):
        t0 = time.perf_counter()
        order = np.argsort(proxy_ids[:, field], kind="stable")
        keys = proxy_ids[order, field]
        _, starts = np.unique(keys, return_index=True)
        bounds = np.append(starts, len(keys)).astype(np.int64)

        for g in range(len(bounds) - 1):
            members = order[bounds[g] : bounds[g + 1]]
            m = members.size
            if m == 0:
                continue
            t_mem = times[members]
            amt_mem = amount_log[members].astype(np.float64)
            cumsum = np.empty(m + 1, dtype=np.float64)
            cumsum[0] = 0.0
            np.cumsum(amt_mem, out=cumsum[1:])

            # Strictly within (t - window, t): side="right" for t-window, side="left" for t
            lo = np.searchsorted(t_mem, t_mem - window, side="right")
            hi = np.searchsorted(t_mem, t_mem, side="left")
            cnt = np.maximum(hi - lo, 0)
            c_sel = np.minimum(cnt, b)
            c_omit = cnt - c_sel

            gap = np.where(cnt > 0, t_mem - t_mem[np.maximum(hi - 1, 0)], window)
            mean_amt = np.where(cnt > 0, (cumsum[hi] - cumsum[lo]) / np.maximum(cnt, 1), 0.0)
            absent = proxy_missing[members, field].astype(np.float32)

            count[members, field] = cnt.astype(np.int32)
            frozen_z[members, field, 0] = np.log1p(cnt)
            frozen_z[members, field, 1] = np.log1p(gap / DELTA0)
            frozen_z[members, field, 2] = absent

            proxy_x[members, field, 0] = np.log1p(c_sel)
            proxy_x[members, field, 1] = np.log1p(c_omit)
            proxy_x[members, field, 2] = mean_amt.astype(np.float32)
            proxy_x[members, field, 3] = np.log1p(gap / DELTA0)
            proxy_x[members, field, 4] = absent

            # Fill recent top-b historical indices for non-missing entries with cnt > 0
            # Vectorized across all members in this group!
            active = (cnt > 0) & (~proxy_missing[members, field])
            if not np.any(active):
                continue
            act_pos = np.nonzero(active)[0]
            act_members = members[act_pos]
            act_hi = hi[act_pos]
            act_csel = c_sel[act_pos]
            act_t = t_mem[act_pos]

            # Build (num_active, b) local offsets: tail(b) -> [hi - c_sel, ..., hi - 1]
            # Left-aligned slots 0..c_sel-1 hold oldest..newest (exact order of candidates[-b:])
            offsets = np.arange(b, dtype=np.int64)[None, :]  # (1, b)
            valid_mask = offsets < act_csel[:, None]  # (num_active, b)
            start_pos = act_hi - act_csel  # (num_active,)
            gather_pos = np.where(valid_mask, start_pos[:, None] + offsets, 0)
            chosen_nodes = members[gather_pos]
            chosen_dt = act_t[:, None] - t_mem[gather_pos]

            hist_idx[act_members, field, :] = np.where(valid_mask, chosen_nodes, 0).astype(np.int32)
            hist_valid[act_members, field, :] = valid_mask
            hist_dt[act_members, field, :] = np.where(valid_mask, chosen_dt, 0.0).astype(np.float32)

        print(
            f"[dynamic] field={field} groups={len(bounds)-1:,} "
            f"avg_sel={hist_valid[:, field].sum(axis=1).mean():.3f} "
            f"time={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    return {
        "hist_idx": hist_idx,
        "hist_valid": hist_valid,
        "hist_dt": hist_dt,
        "count": count,
        "proxy_x": proxy_x,
        "frozen_z": frozen_z,
    }


def build_static_cache(
    times: np.ndarray,
    amount_log: np.ndarray,
    proxy_ids: np.ndarray,
    proxy_missing: np.ndarray,
    train_end: int,
    b: int = B_CAP,
    window: float = WINDOW_SECONDS,
) -> dict[str, np.ndarray]:
    """Frozen training-only static graph cache (no dynamic val/test updates, dt=0)."""
    n, num_fields = proxy_ids.shape
    static_hist_idx = np.zeros((n, num_fields, b), dtype=np.int32)
    static_hist_valid = np.zeros((n, num_fields, b), dtype=bool)
    static_proxy_x = np.zeros((n, num_fields, 5), dtype=np.float32)
    static_frozen_z = np.zeros((n, num_fields, 3), dtype=np.float32)

    train_proxy = proxy_ids[:train_end]
    train_missing = proxy_missing[:train_end]
    train_amt = amount_log[:train_end].astype(np.float64)

    for field in range(num_fields):
        t0 = time.perf_counter()
        # Group training transactions only
        tr_order = np.argsort(train_proxy[:, field], kind="stable")
        tr_keys = train_proxy[tr_order, field]
        uniq_keys, tr_starts = np.unique(tr_keys, return_index=True)
        tr_bounds = np.append(tr_starts, len(tr_keys)).astype(np.int64)

        # Precompute per-proxy static training summary and last (b+1) train members
        # (b+1 so if center itself is among the last b train members, we still exclude self)
        num_uniq = len(uniq_keys)
        p_cnt = np.zeros(num_uniq, dtype=np.int32)
        p_mean_amt = np.zeros(num_uniq, dtype=np.float32)
        p_tail = np.full((num_uniq, b + 1), -1, dtype=np.int32)
        p_tail_len = np.zeros(num_uniq, dtype=np.int32)

        for g in range(num_uniq):
            mem = tr_order[tr_bounds[g] : tr_bounds[g + 1]]
            # Exclude rows where this field is missing
            mem = mem[~train_missing[mem, field]]
            cnt = mem.size
            if cnt == 0:
                continue
            p_cnt[g] = cnt
            p_mean_amt[g] = float(train_amt[mem].mean())
            tail = mem[-(b + 1) :]
            p_tail_len[g] = tail.size
            p_tail[g, : tail.size] = tail.astype(np.int32)

        # Map every transaction i in [0, n) to its training proxy index
        all_keys = proxy_ids[:, field]
        pos = np.searchsorted(uniq_keys, all_keys)
        found = (pos < num_uniq) & (uniq_keys[np.minimum(pos, num_uniq - 1)] == all_keys)
        found = found & (~proxy_missing[:, field])

        # Default absent/unseen values
        absent_all = proxy_missing[:, field].astype(np.float32)
        static_proxy_x[:, field, 3] = np.log1p(window / DELTA0)
        static_proxy_x[:, field, 4] = absent_all
        static_frozen_z[:, field, 1] = np.log1p(window / DELTA0)
        static_frozen_z[:, field, 2] = absent_all

        act_nodes = np.nonzero(found)[0]
        act_g = pos[act_nodes]
        # Exclude self if i is in train (cnt - 1 for train nodes belonging to this proxy)
        is_tr = act_nodes < train_end
        cnt_eff = np.maximum(p_cnt[act_g] - is_tr.astype(np.int32), 0)
        c_sel = np.minimum(cnt_eff, b)
        c_omit = cnt_eff - c_sel

        static_frozen_z[act_nodes, field, 0] = np.log1p(cnt_eff)
        static_frozen_z[act_nodes, field, 1] = 0.0  # static: no temporal gap
        static_proxy_x[act_nodes, field, 0] = np.log1p(c_sel)
        static_proxy_x[act_nodes, field, 1] = np.log1p(c_omit)
        static_proxy_x[act_nodes, field, 2] = np.where(cnt_eff > 0, p_mean_amt[act_g], 0.0)
        static_proxy_x[act_nodes, field, 3] = 0.0  # static: no temporal gap

        # Gather up to b neighbors excluding self from p_tail[act_g] (shape M x (b+1))
        tails = p_tail[act_g]  # (M, b+1), -1 padded on right
        # Valid entries: >= 0 and != act_nodes[:, None]
        keep = (tails >= 0) & (tails != act_nodes[:, None])
        # Keep the last b valid entries per row (compact left-aligned)
        # Since b=12 is small, vectorized compaction via stable argsort of (~keep)
        # First reverse so newest is at index 0, take top b valid, then reverse back or keep order
        # (Order does not matter for attention since dt=0!)
        rev_tails = tails[:, ::-1]
        rev_keep = keep[:, ::-1]
        # Sort by ~rev_keep so valid come first
        sort_idx = np.argsort(~rev_keep, axis=1, kind="stable")[:, :b]
        row_arange = np.arange(act_nodes.size)[:, None]
        sel_nodes = rev_tails[row_arange, sort_idx]
        sel_valid = rev_keep[row_arange, sort_idx]

        static_hist_idx[act_nodes, field, :] = np.where(sel_valid, sel_nodes, 0).astype(np.int32)
        static_hist_valid[act_nodes, field, :] = sel_valid

        print(
            f"[static]  field={field} train_proxies={num_uniq:,} "
            f"avg_sel_tr={static_hist_valid[:train_end, field].sum(axis=1).mean():.3f} "
            f"avg_sel_te={static_hist_valid[train_end:, field].sum(axis=1).mean():.3f} "
            f"time={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    return {
        "static_hist_idx": static_hist_idx,
        "static_hist_valid": static_hist_valid,
        "static_proxy_x": static_proxy_x,
        "static_frozen_z": static_frozen_z,
    }


def verify_against_v42_stats(dyn: dict[str, np.ndarray]) -> dict[str, float]:
    stats_dir = RAW_DIR / "stats"
    # Match exact hash for b=12
    import hashlib

    times = np.load(RAW_DIR / "times.npy")
    key = hashlib.sha1(
        f"{len(times)}|5|{B_CAP}|{WINDOW_SECONDS:.3f}|"
        f"{float(times.min()):.3f}|{float(times.max()):.3f}".encode()
    ).hexdigest()[:12]
    ref_path = stats_dir / f"v42_stats_{key}.npz"
    if not ref_path.exists():
        print(f"[verify] No existing stats cache at {ref_path}, skipping ref check.")
        return {}
    ref = np.load(ref_path)
    diff_count = int(np.max(np.abs(dyn["count"] - ref["count"])))
    diff_z = float(np.max(np.abs(dyn["frozen_z"] - ref["frozen_z"])))
    # agent_stats is [log1p(c), mean_amt, log1p(gap), absent]
    diff_amt = float(np.max(np.abs(dyn["proxy_x"][:, :, 2] - ref["agent_stats"][:, :, 1])))
    diff_gap = float(np.max(np.abs(dyn["proxy_x"][:, :, 3] - ref["agent_stats"][:, :, 2])))
    diff_abs = float(np.max(np.abs(dyn["proxy_x"][:, :, 4] - ref["agent_stats"][:, :, 3])))
    print(
        f"[verify] vs {ref_path.name}: max_diff count={diff_count}, "
        f"frozen_z={diff_z:.2e}, mean_amt={diff_amt:.2e}, gap={diff_gap:.2e}, absent={diff_abs:.2e}"
    )
    assert diff_count == 0, f"count mismatch: {diff_count}"
    assert diff_z < 1e-5, f"frozen_z mismatch: {diff_z}"
    assert diff_amt < 1e-5, f"mean_amt mismatch: {diff_amt}"
    assert diff_gap < 1e-5, f"gap mismatch: {diff_gap}"
    assert diff_abs == 0.0, f"absent mismatch: {diff_abs}"
    return {
        "ref_file": ref_path.name,
        "max_diff_count": diff_count,
        "max_diff_frozen_z": diff_z,
        "max_diff_mean_amt": diff_amt,
        "max_diff_gap": diff_gap,
    }


def main() -> None:
    import argparse

    global B_CAP, OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=B_CAP, help="recent-history budget per proxy (paper: 12)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="cache folder (default: DEHGAT_CACHE_DIR for b=12, <DEHGAT_CACHE_DIR>_b<b> otherwise)",
    )
    args = parser.parse_args()
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    elif args.b != B_CAP:
        OUT_DIR = OUT_DIR.parent / f"{OUT_DIR.name}_b{args.b}"
    B_CAP = int(args.b)

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    times = np.load(RAW_DIR / "times.npy")
    amount_log = np.load(RAW_DIR / "amount_log.npy")
    proxy_ids = np.load(RAW_DIR / "proxy_ids.npy")
    proxy_missing = np.load(RAW_DIR / "proxy_missing.npy")
    split_train = np.load(RAW_DIR / "split_train.npy")
    train_end = int(split_train[-1]) + 1

    print(
        f"Loaded IEEE-CIS: N={len(times):,}, F={proxy_ids.shape[1]}, "
        f"train_end={train_end:,}, b={B_CAP}, T_w={WINDOW_SECONDS:.0f}s",
        flush=True,
    )

    # Pass b explicitly: the default arguments were bound to 12 when the functions were defined.
    dyn = build_dynamic_cache(times, amount_log, proxy_ids, proxy_missing, b=B_CAP)
    verify_info = verify_against_v42_stats(dyn)

    stat = build_static_cache(times, amount_log, proxy_ids, proxy_missing, b=B_CAP, train_end=train_end)

    for name, arr in {**dyn, **stat}.items():
        np.save(OUT_DIR / f"{name}.npy", arr)

    meta = {
        "n_transactions": int(len(times)),
        "num_fields": int(proxy_ids.shape[1]),
        "b": B_CAP,
        "window_seconds": WINDOW_SECONDS,
        "train_end": train_end,
        "verify_against_v42": verify_info,
        "avg_dynamic_hist_per_tx": float(dyn["hist_valid"].sum(axis=(1, 2)).mean()),
        "avg_static_hist_per_tx_train": float(stat["static_hist_valid"][:train_end].sum(axis=(1, 2)).mean()),
        "avg_static_hist_per_tx_test": float(stat["static_hist_valid"][train_end:].sum(axis=(1, 2)).mean()),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
