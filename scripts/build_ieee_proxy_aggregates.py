#!/usr/bin/env python3
"""Label-free, time-respecting proxy aggregates for the LightGBM baseline.

For every transaction i and each proxy field f (card, address, email, device, product), only
transactions j with the same proxy key and t_i - 30 d < t_j < t_i are used (strictly earlier,
so transactions sharing a timestamp never see each other; the same rule as the graph). Per field:

  log1p(count in 30 days), log1p(count in 1 day), log1p(seconds since the previous transaction),
  mean and standard deviation of log amount over 30 days, log amount minus that mean,
  mean log amount over the most recent b = 12 transactions, and the mean of eight key
  features (C1, C2, C5, C13, C14, D1, D4, D15) over the same b = 12 transactions.

Missing proxies and empty histories give NaN, which LightGBM handles natively. No labels are
used, so the features exist for every transaction, including those whose labels are hidden.

Output: <OUTPUT_DIR>/ieee_proxy_aggregates/proxy_aggregates.npy (N, 75) float32 and names.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IEEE_PROCESSED_DIR, OUTPUT_DIR

import numpy as np

OUT_DIR = OUTPUT_DIR / "ieee_proxy_aggregates"
WINDOW = 30 * 86400.0
SHORT = 86400.0
B = 12
FIELDS = ["card", "address", "email", "device", "product"]
KEY_FEATURES = ["C1", "C2", "C5", "C13", "C14", "D1", "D4", "D15"]
BIG = 2.0e7  # > max(t) + window, so (key, time) packs into one float64 without overlap


def field_aggregates(keys, valid, times, vals):
    """vals[:, 0] is log amount, vals[:, 1:] are the key features."""
    n = len(times)
    k = 7 + vals.shape[1] - 1
    out = np.full((n, k), np.nan, dtype=np.float64)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return out
    order = idx[np.lexsort((times[idx], keys[idx]))]
    comp = keys[order].astype(np.float64) * BIG + times[order]
    assert np.all(np.diff(comp) >= 0)
    q_key = keys[order].astype(np.float64) * BIG
    t = times[order]
    hi = np.searchsorted(comp, q_key + t, side="left")              # t_j < t_i
    lo30 = np.searchsorted(comp, q_key + (t - WINDOW), side="right")  # t_j > t_i - 30 d
    lo1 = np.searchsorted(comp, q_key + (t - SHORT), side="right")
    cnt30 = hi - lo30
    cnt1 = np.maximum(hi - lo1, 0)
    lo12 = np.maximum(lo30, hi - B)
    cnt12 = hi - lo12

    v = vals[order]
    c1 = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0)])
    c2 = np.concatenate([[0.0], np.cumsum(v[:, 0] ** 2)])
    with np.errstate(invalid="ignore", divide="ignore"):
        s30 = c1[hi, 0] - c1[lo30, 0]
        m30 = np.where(cnt30 > 0, s30 / np.maximum(cnt30, 1), np.nan)
        sq30 = c2[hi] - c2[lo30]
        var30 = np.where(cnt30 > 1, sq30 / np.maximum(cnt30, 1) - m30**2, np.nan)
        sd30 = np.sqrt(np.clip(var30, 0.0, None))
        gap = np.where(cnt30 > 0, t - t[np.maximum(hi - 1, 0)], np.nan)
        m12 = np.where(cnt12[:, None] > 0, (c1[hi] - c1[lo12]) / np.maximum(cnt12, 1)[:, None], np.nan)

    res = np.column_stack(
        [np.log1p(cnt30), np.log1p(cnt1), np.log1p(gap), m30, sd30, v[:, 0] - m30, m12]
    )
    out[order] = res
    return out


def main() -> None:
    t0 = time.perf_counter()
    meta = json.loads((IEEE_PROCESSED_DIR / "metadata.json").read_text(encoding="utf-8"))
    cols = meta["feature_columns"]
    key_idx = [cols.index(c) for c in KEY_FEATURES]
    times = np.load(IEEE_PROCESSED_DIR / "times.npy").astype(np.float64)
    amount = np.load(IEEE_PROCESSED_DIR / "amount_log.npy").astype(np.float64)
    proxy_ids = np.load(IEEE_PROCESSED_DIR / "proxy_ids.npy")
    proxy_missing = np.load(IEEE_PROCESSED_DIR / "proxy_missing.npy").astype(bool)
    x = np.load(IEEE_PROCESSED_DIR / "transaction_features.npy", mmap_mode="r")
    vals = np.column_stack([amount, np.asarray(x[:, key_idx], dtype=np.float64)])
    assert proxy_ids.shape == proxy_missing.shape == (len(times), len(FIELDS))
    assert float(proxy_ids.max()) * BIG + times.max() < 2**53

    blocks, names = [], []
    base = ["log_cnt_30d", "log_cnt_1d", "log_gap_s", "mean_logamt_30d", "std_logamt_30d",
            "logamt_minus_mean", "mean_logamt_last12"] + [f"mean_{c}_last12" for c in KEY_FEATURES]
    for f, field in enumerate(FIELDS):
        blk = field_aggregates(proxy_ids[:, f], ~proxy_missing[:, f], times, vals)
        assert blk.shape[1] == len(base)
        blocks.append(blk.astype(np.float32))
        names += [f"{field}_{b}" for b in base]
        cov = float(np.isfinite(blk[:, 0]).mean())
        print(f"  {field:8s} rows with a proxy: {cov:.3f}  median 30-day count: "
              f"{np.nanmedian(np.expm1(blk[:, 0])):.0f}", flush=True)
    feats = np.hstack(blocks)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "proxy_aggregates.npy", feats)
    (OUT_DIR / "names.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    print(f"Saved {feats.shape} to {OUT_DIR} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
