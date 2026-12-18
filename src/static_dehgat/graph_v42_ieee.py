"""v4.2 规范的候选图构造（时序数据集适配版：IEEE-CIS / 合成交易流）。

对应 ``DEHGAT_v4_2_method_EN_revised.md``：

* §3.1.2 字段组 → ``proxy_ids[:, f]`` 逐列即五个联合字段组的代理键；
* §3.1.3 历史统计 → 窗口 ``t - T_w < t_j < t`` 内的计数/均值/最近间隔，逐查询边界；
* §3.1.3 冻结边属性 → ``z_{jf} = [log(1+c), log(1+Δ/Δ0), δ]`` 在 ``t_j`` 时刻**预计算并冻结**，
  与采样、增广无关；
* §3.1.4 双向查询边 → 关系编号沿用 ``field*2``（交易→代理）与 ``field*2+1``（代理→交易），
  关系数 ``2F``；
* §3.2.1 候选图 → ``V = {中心} ∪ {代理} ∪ RecentTop_b(H_if)``，``|V| ≤ 1 + F(1+b)``；
* §3.2.2 弱/强视图 → 先对 ``H_if`` 均匀无放回子采样到 ``min(b_m, |H_if|)``，再对每条历史边对
  抽一次保留变量（两个方向一起保留或删除），最后只遮蔽非目标节点输入。

与静态版 ``graph_v42.py`` 的关系
--------------------------------
两者输出同一个 ``V42Batch``，因此 ``model_v42.py`` 与 ``train_v42.py`` 的损失、EMA、评估、
诊断**完全不用改**。差别只在这里把静态数据上被迫关闭的机制打开：

======================  ===========================  ==========================
项                      Amazon / YelpChi（静态）      本文件（时序）
======================  ===========================  ==========================
字段组数 F              3（三条关系）                  5（card/address/email/device/product）
时间间隔 Δt             ≡ 0，时间编码退化为常数        真实 Δt，式 (14) 生效
代理特征 x_p            [log(1+c), 0, 0, 0]            四维全用（式 5）
冻结边属性 z_jf         [log(1+c), 0, 0]               三维全用（式 5）
历史集合               完整邻居                        RecentTop_b A_{a,f}(t_i)，窗口 T_w
同时间戳               不适用                          t_j < t_i 严格排除（式 7）
======================  ===========================  ==========================

数据适配
--------
本类只依赖下列 duck-typing 属性，因此 ``TemporalIEEECISDataset``、``SyntheticTemporalDataset``
以及任何满足该协议的数据集都能直接用（1 维 ``proxy_ids`` 自动视作单字段）：

``data.transaction_features`` 或 ``data.transaction_x``   (N, d)  交易特征
``data.labels``                                          (N,)
``data.times``                                           (N,)    秒级，升序
``data.proxy_ids``                                       (N, F) 或 (N,)
``data.proxy_missing``                                   (N, F) 可选，全组缺失标志
``data.amount_log``                                      (N,)    可选，log(1+Amt/A0)
``indices(split)`` / ``labels(indices)`` / ``data.split`` / ``data.labeled_mask``
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from graph_v42 import V42Batch


# 时间参考量：Δ0 = 1 秒（spec §3.1.3）
DELTA0 = 1.0


def _first_attr(obj, names: tuple[str, ...], default=None):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


class V42TemporalGraphBuilder:
    """在时序交易流上按 v4.1 §3.1–3.2 前向构造候选图与两种视图。"""

    def __init__(
        self,
        dataset,
        num_fields: int | None = None,
        b: int = 50,
        window: float | None = None,
        standardize: bool = False,
        add_missing_indicator: bool = True,
        cache_dir: str | Path | None = None,
        feature_clip: float | None = None,
    ) -> None:
        self.dataset = dataset
        data = dataset.data

        self.labels = np.asarray(data.labels).reshape(-1).astype(np.int64)
        self.labeled_mask = np.asarray(data.labeled_mask, dtype=bool)
        self.times = np.asarray(data.times, dtype=np.float64).reshape(-1)

        features = _first_attr(data, ("transaction_features", "transaction_x"))
        if features is None:
            raise AttributeError(
                "数据集缺少 transaction_features / transaction_x，无法构造 v4.1 候选图"
            )
        # 时序数据可达数十万行 × 数百维，全程 float32，避免 float64 拷贝撑爆内存
        raw = np.asarray(features, dtype=np.float32)

        proxy_ids = np.asarray(data.proxy_ids)
        if proxy_ids.ndim == 1:
            proxy_ids = proxy_ids[:, None]
        self.proxy_ids = proxy_ids.astype(np.int64)
        self.num_fields = int(num_fields or self.proxy_ids.shape[1])
        if self.proxy_ids.shape[1] != self.num_fields:
            raise ValueError(
                f"num_fields={self.num_fields} 与 proxy_ids 列数 {self.proxy_ids.shape[1]} 不一致"
            )

        missing = getattr(data, "proxy_missing", None)
        if missing is None:
            self.missing = np.zeros(self.proxy_ids.shape, dtype=bool)
        else:
            self.missing = np.asarray(missing, dtype=bool).reshape(self.proxy_ids.shape)

        amount = getattr(data, "amount_log", None)
        if amount is None:
            self.amount = np.zeros(len(self.labels), dtype=np.float64)
        else:
            self.amount = np.asarray(amount, dtype=np.float64).reshape(-1)

        self.b = int(b)
        self.window = float(
            window if window is not None else getattr(dataset, "history_window", 30 * 86400.0)
        )

        # ---- 交易输入：训练段拟合变换，缺失指示按需拼接（spec 附录 A.2）----
        finite = np.isfinite(raw)
        all_finite = bool(finite.all())
        values = raw if all_finite else np.where(finite, raw, 0.0)
        if standardize:
            train_indices = np.asarray(dataset.indices("train"), dtype=np.int64)
            observed = finite.copy()
            observed[np.setdiff1d(np.arange(len(raw)), train_indices)] = False
            counts = observed.sum(axis=0)
            sums = np.where(observed, values, 0.0).sum(axis=0, dtype=np.float64)
            mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
            centred = np.where(observed, values - mean.astype(np.float32), 0.0)
            var = np.divide(
                (centred**2).sum(axis=0, dtype=np.float64),
                counts,
                out=np.ones_like(sums),
                where=counts > 0,
            )
            std = np.sqrt(var)
            scale = np.where(std >= 1e-6, std, 1.0).astype(np.float32)
            values = np.where(
                finite, (values - mean.astype(np.float32)) / scale, 0.0
            ).astype(np.float32)

        blocks = [np.asarray(values, dtype=np.float32)]
        if add_missing_indicator and not all_finite:
            blocks.append((~finite).astype(np.float32))
        self.x_transaction = (
            blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        )
        self.feature_dim = int(self.x_transaction.shape[1])

        # 输入 winsorisation：标准化后的交易特征按 ±feature_clip 截断（None = 关闭）。
        # 动机见 IEEE 归因：test 期一批交易的 V 列跑到 ~10σ，MLP 头线性外推把分数推到 1，
        # 而树模型在叶节点处自然饱和。截断只作用于交易节点，不碰代理节点的 5 维计数。
        self.feature_clip = None if feature_clip is None else float(feature_clip)

        self.input_dims = {0: self.feature_dim, 1: 5}
        self.max_input_dim = max(self.input_dims.values())

        # ---- 逐字段分组索引：组内按 (time, id) 升序（spec §3.2.1 的稳定顺序）----
        self._order: list[np.ndarray] = []
        self._keys: list[np.ndarray] = []
        self._starts: list[np.ndarray] = []
        for field in range(self.num_fields):
            order = np.argsort(self.proxy_ids[:, field], kind="stable")
            keys = self.proxy_ids[order, field]
            uniq, starts = np.unique(keys, return_index=True)
            self._order.append(order)
            self._keys.append(uniq)
            self._starts.append(np.append(starts, len(keys)).astype(np.int64))

        # ---- 冻结属性与窗口统计（预计算一次，训练时只查表）----
        self.count, self.agent_stats, self.frozen_z = self._precompute(cache_dir)

    def _transaction_row(self, node: int) -> np.ndarray:
        """交易节点的一行输入（copy + 可选截断）。行索引是视图，必须 copy。"""
        row = self.x_transaction[node].copy()
        if self.feature_clip is not None:
            np.clip(row, -self.feature_clip, self.feature_clip, out=row)
        return row

    # ------------------------------------------------------------------ 预计算

    def _cache_path(self, cache_dir: str | Path | None) -> Path | None:
        if cache_dir is None:
            return None
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(
            f"{len(self.labels)}|{self.num_fields}|{self.b}|{self.window:.3f}|"
            f"{float(self.times.min()):.3f}|{float(self.times.max()):.3f}".encode()
        ).hexdigest()[:12]
        return cache_dir / f"v42_stats_{key}.npz"

    def _precompute(self, cache_dir: str | Path | None):
        path = self._cache_path(cache_dir)
        if path is not None and path.exists():
            blob = np.load(path)
            return blob["count"], blob["agent_stats"], blob["frozen_z"]

        n = len(self.labels)
        count = np.zeros((n, self.num_fields), dtype=np.int32)
        agent_stats = np.zeros((n, self.num_fields, 4), dtype=np.float32)
        frozen_z = np.zeros((n, self.num_fields, 3), dtype=np.float32)

        for field in range(self.num_fields):
            order = self._order[field]
            starts = self._starts[field]
            for group in range(len(starts) - 1):
                members = order[starts[group] : starts[group + 1]]
                if members.size == 0:
                    continue
                t_member = self.times[members]
                amount = self.amount[members]
                cumsum = np.concatenate([[0.0], np.cumsum(amount)])

                # 窗口 (t - T_w, t)：左端严格、右端严格（同时间戳互不可见，式 7）
                lo = np.searchsorted(t_member, t_member - self.window, side="right")
                hi = np.searchsorted(t_member, t_member, side="left")
                cnt = np.maximum(hi - lo, 0)
                gap = np.where(
                    cnt > 0, t_member - t_member[np.maximum(hi - 1, 0)], self.window
                )
                gap = np.where(cnt > 0, gap, self.window)
                mean_amount = np.where(
                    cnt > 0,
                    (cumsum[hi] - cumsum[lo]) / np.maximum(cnt, 1),
                    0.0,
                )
                absent = self.missing[members, field].astype(np.float32)

                count[members, field] = cnt
                frozen_z[members, field, 0] = np.log1p(cnt)
                frozen_z[members, field, 1] = np.log1p(gap / DELTA0)
                frozen_z[members, field, 2] = absent
                agent_stats[members, field, 0] = np.log1p(cnt)
                agent_stats[members, field, 1] = mean_amount
                agent_stats[members, field, 2] = np.log1p(gap / DELTA0)
                agent_stats[members, field, 3] = absent

        if path is not None:
            np.savez(path, count=count, agent_stats=agent_stats, frozen_z=frozen_z)
        return count, agent_stats, frozen_z

    # ------------------------------------------------------------------ 历史查询

    def _history(self, center: int, field: int) -> np.ndarray:
        """``RecentTop_b A_{g(i,f),f}(t_i)``：窗口内按事件时间降序取前 b 条（式 9）。

        预算恒为 ``self.b``，与视图无关：v4.2 §3.2.2 要求弱/强视图从**同一** ``H_if`` 出发，
        视图差异只来自历史边对丢弃与输入遮蔽。
        """
        budget = int(self.b)
        proxy_id = int(self.proxy_ids[center, field])
        keys = self._keys[field]
        index = int(np.searchsorted(keys, proxy_id))
        if index >= keys.size or int(keys[index]) != proxy_id:
            return np.empty(0, dtype=np.int64)
        start = int(self._starts[field][index])
        stop = int(self._starts[field][index + 1])
        members = self._order[field][start:stop]
        if members.size == 0:
            return members
        t_member = self.times[members]
        target_time = self.times[center]
        lo = int(np.searchsorted(t_member, target_time - self.window, side="right"))
        hi = int(np.searchsorted(t_member, target_time, side="left"))
        candidates = members[lo:hi]
        if candidates.size == 0 or budget <= 0:
            return np.empty(0, dtype=np.int64)
        # members 已按 (time, id) 升序；tail(b) 即时间降序 + ID 降序
        return np.asarray(candidates[-budget:], dtype=np.int64)

    # ------------------------------------------------------------------ 诊断

    def history_capacity_gap(self) -> list[float]:
        """A1 诊断：E[log(1+c) - log(1+min(c,b))]，统计口径与图内可见历史的差。"""
        gaps: list[float] = []
        for field in range(self.num_fields):
            c = self.count[:, field].astype(np.float64)
            gaps.append(float(np.mean(np.log1p(c) - np.log1p(np.minimum(c, self.b)))))
        return gaps

    # ------------------------------------------------------------------ 批构造

    def sample_batch(
        self,
        targets: np.ndarray,
        edge_drop: float = 0.0,
        feature_mask: float = 0.0,
        seed: int | None = None,
    ) -> V42Batch:
        rng = np.random.default_rng(seed)
        targets = np.asarray(targets, dtype=np.int64)

        x_rows: list[np.ndarray] = []
        node_types: list[int] = []
        graph_ids: list[int] = []
        proxy_global: list[int] = []
        edge_src: list[int] = []
        edge_dst: list[int] = []
        edge_type: list[int] = []
        edge_attr: list[np.ndarray] = []
        edge_time: list[float] = []
        target_local: list[int] = []
        labels: list[int] = []
        labeled_flags: list[bool] = []

        for graph_id, center in enumerate(targets.tolist()):
            center_local = len(node_types)
            target_local.append(center_local)
            # 必须 copy：行索引是视图，遮蔽增广会原地改写训练特征矩阵
            x_rows.append(self._transaction_row(center))
            node_types.append(0)
            graph_ids.append(graph_id)
            center_time = self.times[center]

            pending: list[tuple[int, int, int]] = []  # (global_j, field, proxy_local)

            for field in range(self.num_fields):
                if bool(self.missing[center, field]):
                    continue  # 全组缺失：不建代理、不建边（式 3）

                # 先定 H_if：式 (6) 的代理特征需要 c^sel / c^omit 的拆分
                history = self._history(center, field)
                c_total = float(self.count[center, field])
                c_sel = float(history.size)
                c_omit = max(c_total - c_sel, 0.0)
                stats = self.agent_stats[center, field]  # [log1p(c), ā, log1p(Δ/Δ0), δ]

                proxy_local = len(node_types)
                row = np.zeros(self.max_input_dim, dtype=np.float32)
                row[:5] = np.array(
                    [
                        np.log1p(c_sel),
                        np.log1p(c_omit),
                        stats[1],
                        stats[2],
                        stats[3],
                    ],
                    dtype=np.float32,
                )
                x_rows.append(row)
                node_types.append(1)
                graph_ids.append(graph_id)
                proxy_global.append(proxy_local)

                zi = self.frozen_z[center, field]
                edge_src.append(center_local)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(zi)
                edge_time.append(0.0)
                edge_src.append(proxy_local)
                edge_dst.append(center_local)
                edge_type.append(field * 2 + 1)
                edge_attr.append(zi)
                edge_time.append(0.0)

                for node in history.tolist():
                    pending.append((node, field, proxy_local))

            # 历史交易节点去重：同一交易被多个字段选中时复用节点、保留各组边对
            local_of: dict[int, int] = {}
            for node, field, proxy_local in pending:
                if node not in local_of:
                    local_of[node] = len(node_types)
                    x_rows.append(self._transaction_row(node))
                    node_types.append(0)
                    graph_ids.append(graph_id)
                local_j = local_of[node]
                # 两条方向一起保留或删除（式 11 的 ξ_{ijf}）
                if edge_drop > 0 and rng.random() < edge_drop:
                    continue
                zj = self.frozen_z[node, field]
                delta_t = float(center_time - self.times[node])
                edge_src.append(local_j)
                edge_dst.append(proxy_local)
                edge_type.append(field * 2)
                edge_attr.append(zj)
                edge_time.append(delta_t)
                edge_src.append(proxy_local)
                edge_dst.append(local_j)
                edge_type.append(field * 2 + 1)
                edge_attr.append(zj)
                edge_time.append(delta_t)

            # 仅遮蔽非目标节点的输入坐标（proxy 的 4 维与交易特征都已就位）
            if feature_mask > 0:
                for local_j in local_of.values():
                    width = self.input_dims[0]
                    mask = rng.random(width) < feature_mask
                    if mask.any():
                        x_rows[local_j][mask] = 0.0

            labels.append(int(self.labels[center]))
            labeled_flags.append(bool(self.labeled_mask[center]))

        x = torch.from_numpy(np.stack(x_rows)).float()
        return V42Batch(
            x=x,
            node_type=torch.tensor(node_types, dtype=torch.long),
            edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long).reshape(2, -1),
            edge_type=torch.tensor(edge_type, dtype=torch.long),
            edge_attr=torch.from_numpy(
                np.stack(edge_attr) if edge_attr else np.zeros((0, 3), dtype=np.float32)
            ).float(),
            edge_time=torch.tensor(edge_time, dtype=torch.float32),
            target_index=torch.tensor(target_local, dtype=torch.long),
            target_label=torch.tensor(labels, dtype=torch.float32),
            target_is_labeled=torch.tensor(labeled_flags, dtype=torch.bool),
            graph_id=torch.tensor(graph_ids, dtype=torch.long),
            proxy_index=torch.tensor(proxy_global, dtype=torch.long),
            num_fields=self.num_fields,
        )

    # ------------------------------------------------------------------ 视图

    def sample_view(
        self,
        targets: np.ndarray,
        edge_drop: float,
        feature_mask: float,
        seed: int | None = None,
    ) -> V42Batch:
        """弱/强视图：共用同一 ``H_if``，逐边对丢弃 + 遮蔽非目标输入（式 11）。"""
        return self.sample_batch(
            targets,
            edge_drop=edge_drop,
            feature_mask=feature_mask,
            seed=seed,
        )
