"""按完整时间戳组划分（v4.1 spec §3.1.1）。

官方 ``prepare_ieee_cis`` 用 ``train_end = int(n * 0.6)`` 按**位置**切，边界落在某个
时间戳组中间时会把同一时刻的交易拆到两个集合，违反 spec「不拆分同一时刻的记录」。
本模块在 ``processed_dir`` 上重算 ``split_*.npy``，不改动官方实现。

划分规则（与 spec 一致）：

* 设 M 个时间戳组，``A_k`` 为前 k 组累计交易数；
* 在 ``1 <= k1 < k2 < M`` 中选使 ``|A_k1 - 0.6N| + |A_k2 - 0.8N|`` 最小的一对；
* 并列按 ``(k1, k2)`` 字典序取较早者；
* 少于三个时间戳组时报错。

用两次前缀/后缀最值在 O(M) 内完成，不枚举边界对。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MARKER = "split_v42_time_groups.json"


def time_group_boundaries(times: np.ndarray, train_ratio=0.6, validation_ratio=0.2):
    """返回 (k1, k2, cumulative)；交易 i 属于组 k，当 ``cum[k-1] <= i < cum[k]``。"""
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    _, counts = np.unique(times, return_counts=True)  # np.unique 返回升序唯一值
    cumulative = np.cumsum(counts).astype(np.int64)
    groups = cumulative.size
    if groups < 3:
        raise ValueError(f"只有 {groups} 个时间戳组，无法按组划分三集合")
    total = int(cumulative[-1])
    target_train = train_ratio * total
    target_second = (train_ratio + validation_ratio) * total

    # g(j) = |A_j - (0.6+r_v)N|，j 取 1..M-1（组编号从 1 开始，对应 cumulative[j-1]）
    sizes = cumulative[: groups - 1]  # A_1 .. A_{M-1}
    f = np.abs(sizes - target_train)
    g = np.abs(sizes - target_second)

    # 后缀最优：suffix[j] = argmin_{i >= j} g[i]，并列取更小的 i
    suffix = np.empty(g.size, dtype=np.int64)
    best = g.size - 1
    for index in range(g.size - 1, -1, -1):
        if g[index] <= g[best]:
            best = index
        suffix[index] = best

    best_cost = np.inf
    best_k1 = best_k2 = None
    for k1 in range(0, g.size - 1):  # k1 从 0 开始索引，代表组号 k1+1
        k2 = int(suffix[k1 + 1])
        cost = float(f[k1] + g[k2])
        if cost < best_cost - 1e-12:  # 严格更小才替换 → 并列保留较早的 k1
            best_cost, best_k1, best_k2 = cost, k1, k2
    if best_k1 is None:
        raise ValueError("找不到合法的 (k1, k2) 边界对")
    return int(best_k1) + 1, int(best_k2) + 1, cumulative


def ensure_time_group_split(config: dict, force: bool = False) -> dict:
    """在 ``processed_dir`` 上按时间戳组重写 split；返回划分摘要。"""
    dataset_cfg = config["dataset"]
    processed = Path(dataset_cfg["processed_dir"])
    times = np.load(processed / "times.npy")
    marker = processed / MARKER

    signature = {
        "train_ratio": float(dataset_cfg.get("train_ratio", 0.6)),
        "validation_ratio": float(dataset_cfg.get("validation_ratio", 0.2)),
        "transactions": int(len(times)),
        "time_min": float(np.min(times)),
        "time_max": float(np.max(times)),
    }
    if marker.exists() and not force:
        cached = json.loads(marker.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in signature.items()):
            return cached

    k1, k2, cumulative = time_group_boundaries(
        times,
        train_ratio=signature["train_ratio"],
        validation_ratio=signature["validation_ratio"],
    )
    cut1 = int(cumulative[k1 - 1])
    cut2 = int(cumulative[k2 - 1])
    n = len(times)
    split = {
        "train": np.arange(0, cut1, dtype=np.int64),
        "validation": np.arange(cut1, cut2, dtype=np.int64),
        "test": np.arange(cut2, n, dtype=np.int64),
    }
    for name, indices in split.items():
        np.save(processed / f"split_{name}.npy", indices)

    labels = np.load(processed / "labels.npy")
    summary = {
        **signature,
        "k1": int(k1),
        "k2": int(k2),
        "time_groups": int(cumulative.size),
        "boundaries": [cut1, cut2],
        "sizes": {name: int(len(indices)) for name, indices in split.items()},
        "fraud": {name: int(labels[indices].sum()) for name, indices in split.items()},
        "time_range": {
            name: [float(times[indices].min()), float(times[indices].max())]
            for name, indices in split.items()
        },
    }
    marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
